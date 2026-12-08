"""v4b (Adendo 6 do PLANO): fontes de estado para as MESMAS sondas lineares da v4 (sonda_v4.Sonda, sem alteração).

Duas famílias de fontes, todas com a mesma posição de fronteira de bloco da v4 (CALM: índice de bloco j; Pythia: 4j+3):
  - CAMADAS intermediárias ("cN" = saída do N-ésimo bloco do transformer, N contado de 1):
      CALM-M (LlamaModel, 16 camadas): c4, c8, c12  (25/50/75%);  Pythia-410m (GPTNeoX, 24 camadas): c6, c12, c18.
      Antes da sonda aplica-se a NORMA FINAL do próprio modelo (CALM: transformer.norm, RMSNorm; Pythia:
      gpt_neox.final_layer_norm, LayerNorm), como na Tuned Lens / logit lens. A última camada (c16 / c24) é a v4:
      hidden_states[-1] do HF já sai normalizado e é igual a comum.Base*.h (conferido em `paridade_ultima_camada`).
  - LINHA DE BASE ("embW"): média dos embeddings de ENTRADA dos últimos W tokens até o fim do bloco j (tokens
      max(0, 4j+4−W) .. 4j+3; no 1º bloco com W=8 a média usa só os tokens que existem), com a E de entrada do
      próprio modelo (CALM: transformer.embed_tokens; Pythia: gpt_neox.embed_in), SEM passar pelo transformer e sem
      norma. A saída da sonda usa a mesma E de saída da v4 (CALM: embed_tokens; Pythia: embed_out).
A sonda (logits_k = E (A_k f + b_k), init A=I, b=0, pré-condicionamento diagonal) é a da v4: sonda_v4.criar.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

import comum as C
import sonda_v4 as S4

N_CAMADAS = {"calm": 16, "pythia": 24}
CAMADAS = {"calm": (4, 8, 12), "pythia": (6, 12, 18)}     # ≈25/50/75% da profundidade
JANELAS = (4, 8)
NORMA = {"calm": "transformer.norm (LlamaRMSNorm, a norma final do CALM)",
         "pythia": "gpt_neox.final_layer_norm (LayerNorm final da Pythia)"}


def norma_final(base):
    return base.modelo.transformer.norm if base.nome == "calm" else base.modelo.gpt_neox.final_layer_norm


def n_camadas(base) -> int:
    n = int(base.modelo.config.num_hidden_layers)
    assert n == N_CAMADAS[base.nome], (base.nome, n)
    return n


@torch.no_grad()
def h_camadas(base, ids, camadas) -> dict:
    """ids (B, L) -> {c: (B, L/4 − 1, d)} em fp32, num ÚNICO forward. c < n: norma_final(hidden_states[c]);
    c == n: hidden_states[n] (o HF já aplica a norma final) = o h da v4."""
    n = n_camadas(base)
    nf = norma_final(base)
    if base.nome == "calm":
        m = base.modelo
        b, L = ids.shape
        emb = m.embed_proj(m.transformer.embed_tokens(ids).reshape(b, L // C.K, -1)[:, :-1, :])
        hs = m.transformer(inputs_embeds=emb, output_hidden_states=True).hidden_states
        assert len(hs) == n + 1
        return {c: (hs[c] if c == n else nf(hs[c])).float() for c in camadas}
    with C.fp32(base.dev):
        hs = base.modelo.gpt_neox(input_ids=ids, output_hidden_states=True).hidden_states
        assert len(hs) == n + 1
        return {c: (hs[c] if c == n else nf(hs[c]))[:, C.K - 1:-1:C.K].float() for c in camadas}


def matriz_entrada(base) -> torch.Tensor:
    return base.modelo.transformer.embed_tokens.weight if base.nome == "calm" else base.modelo.gpt_neox.embed_in.weight


@torch.no_grad()
def emb_media(base, ids, janela: int) -> torch.Tensor:
    """ids (B, L) -> (B, L/4 − 1, d) fp32: média de E_in nos tokens max(0, 4j+4−janela) .. 4j+3, j = 0..L/4−2."""
    e = F.embedding(ids, matriz_entrada(base)).float()                 # (B, L, d)
    cs = torch.cat([torch.zeros_like(e[:, :1]), e.cumsum(1)], 1)        # cs[:, t] = Σ e[:, :t]
    nb = ids.shape[1] // C.K - 1
    fim = torch.arange(1, nb + 1, device=ids.device) * C.K              # 4(j+1), exclusivo
    ini = (fim - janela).clamp_min(0)
    return (cs[:, fim] - cs[:, ini]) / (fim - ini).to(e.dtype).view(1, -1, 1)


def nome_fonte_camada(c: int) -> str:
    return f"c{c}"


def nome_fonte_emb(w: int) -> str:
    return f"emb{w}"


@torch.no_grad()
def feats(base, ids, fontes: list[str]) -> dict:
    """{fonte: (n_blocos_total, d)} fp32 para as fontes pedidas (camadas num único forward)."""
    out = {}
    cams = [int(f[1:]) for f in fontes if f.startswith("c")]
    if cams:
        with C.autocast(base.dev):        # CALM em bf16 como na v2/v3/v4; a Pythia força fp32 por dentro
            hs = h_camadas(base, ids, cams)
        out.update({f"c{c}": v.reshape(-1, v.shape[-1]) for c, v in hs.items()})
    for f in fontes:
        if f.startswith("emb"):
            v = emb_media(base, ids, int(f[3:]))
            out[f] = v.reshape(-1, v.shape[-1])
    return out


def salvar_pequeno(caminho, base_nome: str, modo: str, sondas: dict, melhor: dict, extra: dict | None = None):
    """Só o MELHOR ponto de validação por k de cada fonte (A, b efetivos, fp32); E não é salva."""
    d = {"versao": "v4b", "base": base_nome, "modo": modo, "fontes": {}, **(extra or {})}
    for f, s in sondas.items():
        ms = melhor[f]
        d["fontes"][f] = {"config": s.config,
                          "melhor": {"A": torch.stack([m["estado"]["A"] for m in ms]),
                                     "b": torch.stack([m["estado"]["b"] for m in ms]),
                                     "passo_por_k": [m["passo"] for m in ms], "bits_val_por_k": [m["bits"] for m in ms]}}
    torch.save(d, caminho)


def carregar_pequeno(caminho, dev, base) -> tuple[dict, dict]:
    """-> ({fonte: Sonda (eval, A/b do melhor ponto)}, dict salvo)."""
    d = torch.load(caminho, map_location="cpu", weights_only=False)
    assert d.get("versao") == "v4b" and d["base"] == base.nome, (caminho, d.get("versao"), d.get("base"))
    e, info = S4.matriz_vocab(base)
    out = {}
    for f, st in d["fontes"].items():
        cfg = st["config"]
        assert cfg.get("tipo") == "sonda_linear_por_posicao_v4" and abs(cfg["s"] - S4.S_FIXO) < 1e-12
        m = S4.Sonda(cfg["d_h"], cfg["vocab"], E=e, info_vocab=info)      # μ=0, σ=1: W = A, c = b
        with torch.no_grad():
            m.W.copy_(st["melhor"]["A"])
            m.c.copy_(st["melhor"]["b"])
        out[f] = m.to(dev).eval()
    return out, d
