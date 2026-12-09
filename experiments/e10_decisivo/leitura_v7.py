"""v7 (Adendo 9 do PLANO): leitura com decoder PRÉ-TREINADO no mesmo tokenizer do CALM.

Leitura = Llama-3.2-1B CONGELADO (espelho aberto unsloth/Llama-3.2-1B, revisão fixa) + LoRA r=16, α=32 em q_proj/v_proj
das 16 camadas + projeção treinável do h: LayerNorm(h) [fp32] -> Linear(d_h -> 4×2048) = 4 vetores de prefixo.
Sequência por bloco: [p1, p2, p3, p4, e(x1), e(x2), e(x3)] (7 posições, sem BOS), e() = embeddings de entrada do próprio
Llama (congelados). Cada bloco é uma sequência independente: atenção causal só DENTRO do bloco (a leitura não vê nenhum
token anterior ao bloco, só h). As saídas (depois da norma final do Llama) em p4, x1, x2, x3 passam pelo unembedding do
Llama (congelado, atado aos embeddings) e preveem x1..x4. CE com teacher forcing.

Braços (treinar_v7.py): `calm` (h do CALM-M, d_h 1024), `semh` (piso: vetor constante aprendido de dimensão d_h que passa
pela MESMA LN + projeção), `llama` (h = último estado oculto de OUTRA cópia do Llama, congelada, na posição 4j+3; d_h 2048).

Precisão: na GPU o decoder roda no dtype nativo do checkpoint (bf16); a LN de h roda em fp32; na validação/avaliação a
projeção final (saída × Eᵀ) e a CE são fp32 (`exato=True`); no treino a projeção final é bf16 e a CE fp32.
O .pt guarda SÓ os pesos treináveis (LoRA, LN, projeção, h_const), em fp32 (~40 MB); o decoder vem do cache HF na carga.
`--rapido` (testes na CPU): decoder minúsculo ALEATÓRIO com o mesmo vocabulário (não mede nada; só exercita o código).
"""
from __future__ import annotations

import contextlib
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from leitura import amostrar_logits  # noqa: F401  (mesmo amostrador da v2/v3)

K = 4
MODELO_CALM = {"calm": "m", "calm_l": "l", "calm_xl": "xl"}     # braço -> checkpoint do CALM (complemento 6)
BRACO_DO_MODELO = {v: k for k, v in MODELO_CALM.items()}
REPO = "unsloth/Llama-3.2-1B"
REV = "9535bd9b1d1dea6acafbdc4813b728796aeb28da"
ID_MAX_DADOS = 128000          # ids dos dados: 0..127999 (texto) e 128000 (BOS); iguais nos dois tokenizers (conferido)
VOCAB_LLAMA = 128256
BOS = 128000


def carregar_llama(dev: str, rapido: bool = False):
    """(modelo congelado em eval, info). GPU: bf16 (dtype do checkpoint); CPU: fp32."""
    from transformers import AutoConfig, LlamaConfig, LlamaForCausalLM
    if rapido:
        cfg = LlamaConfig(vocab_size=VOCAB_LLAMA, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                          num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096,
                          bos_token_id=128000, eos_token_id=128001, tie_word_embeddings=True)
        estado_rng = torch.random.get_rng_state()
        torch.manual_seed(1234)                       # o mesmo decoder aleatório em todos os processos de teste
        m = LlamaForCausalLM(cfg)
        torch.random.set_rng_state(estado_rng)
        if dev == "cuda":
            m = m.to(torch.bfloat16)                  # mesmas combinações de dtype do decoder real na GPU
        info = {"repo": "ALEATORIO_MINUSCULO (--rapido)", "revisao": None, "origem": "aleatorio"}
    else:
        dtype = torch.bfloat16 if dev == "cuda" else torch.float32

        def _carregar(**kw):
            cfg = AutoConfig.from_pretrained(REPO, revision=REV, **kw)
            rs = getattr(cfg, "rope_scaling", None)
            if isinstance(rs, dict) and "type" not in rs and "rope_type" in rs:
                rs["type"] = rs["rope_type"]          # transformers 4.43.0 lê rope_scaling["type"] (como no r5_G)
                cfg.rope_scaling = rs
            return LlamaForCausalLM.from_pretrained(REPO, revision=REV, config=cfg, torch_dtype=dtype, **kw)

        try:
            m, origem = _carregar(local_files_only=True), "cache_hf"
        except Exception as e:  # noqa: BLE001
            print(f"Llama fora do cache HF ({e!r:.200}); baixando {REPO}@{REV}", flush=True)
            m, origem = _carregar(), "baixado"
        info = {"repo": REPO, "revisao": REV, "origem": origem, "dtype": str(dtype)}
    m = m.to(dev).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    c = m.config
    assert c.vocab_size == VOCAB_LLAMA, c.vocab_size
    assert m.get_output_embeddings().weight is m.get_input_embeddings().weight, "embeddings do Llama deviam ser atados"
    info.update(vocab=c.vocab_size, d=c.hidden_size, camadas=c.num_hidden_layers,
                parametros=sum(p.numel() for p in m.parameters()), attn=getattr(c, "_attn_implementation", None))
    return m, info


class LoRALinear(nn.Module):
    """y = base(x) + (α/r)·B(A x); base congelada; A ~ kaiming-uniforme, B = 0 (no passo 0 é exatamente a base)."""

    def __init__(self, base: nn.Linear, r: int, alpha: float):
        super().__init__()
        self.base = base
        self.A = nn.Parameter(torch.empty(r, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.escala = alpha / r

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.A.to(x.dtype)), self.B.to(x.dtype)) * self.escala


def _sem_autocast(t):
    return torch.autocast(device_type="cuda", enabled=False) if t.is_cuda else contextlib.nullcontext()


def _ce_soma(hid, w, y):
    return F.cross_entropy((hid @ w.t()).float(), y, reduction="sum")


class LeituraV7(nn.Module):
    def __init__(self, dec, d_h: int, sem_h: bool = False, n_prefixo: int = 4, r: int = 16, alpha: float = 32.0,
                 alvos_lora: tuple = ("q_proj", "v_proj"), info_dec: dict | None = None):
        super().__init__()
        self.dec = dec
        self.d = int(dec.config.hidden_size)
        self.n_prefixo, self.sem_h, self.d_h = n_prefixo, sem_h, d_h
        for p in dec.parameters():
            p.requires_grad_(False)
        n_lora = 0
        for camada in dec.model.layers:
            for nome in alvos_lora:
                base = getattr(camada.self_attn, nome)
                assert isinstance(base, nn.Linear), f"{nome} já embrulhado? ({type(base)})"
                lora = LoRALinear(base, r, alpha).to(base.weight.device)
                setattr(camada.self_attn, nome, lora)
                n_lora += lora.A.numel() + lora.B.numel()
        E = dec.get_input_embeddings().weight
        with torch.no_grad():                 # em pedaços: não cria cópias fp32 de 1 GB da tabela na GPU
            soma = sum(float(E[i:i + 16384].float().pow(2).sum(dtype=torch.float64)) for i in range(0, E.shape[0], 16384))
        self.rms_E = math.sqrt(soma / E.numel())
        self.ln_h = nn.LayerNorm(d_h)
        self.proj = nn.Linear(d_h, n_prefixo * self.d)
        nn.init.normal_(self.proj.weight, 0.0, self.rms_E / math.sqrt(d_h))   # prefixo nasce na escala de um embedding
        nn.init.zeros_(self.proj.bias)
        self.h_const = nn.Parameter(torch.randn(d_h) * 0.02) if sem_h else None
        object.__setattr__(self, "_e32", None)
        self.config = dict(versao="v7_decoder_pretreinado", d_h=d_h, sem_h=sem_h, n_prefixo=n_prefixo, r=r, alpha=alpha,
                           alvos_lora=list(alvos_lora), d=self.d, vocab=int(dec.config.vocab_size), rms_E=self.rms_E,
                           parametros_lora=n_lora, decoder=info_dec or {})

    # ------------------------------------------------------------------ parâmetros
    def train(self, modo: bool = True):
        super().train(modo)
        self.dec.eval()                       # o decoder nunca sai de eval (não há dropout, mas fica explícito)
        return self

    def treinaveis(self) -> dict:
        return {n: p for n, p in self.named_parameters() if p.requires_grad}

    def estado_treinavel(self) -> dict:
        return {n: p.detach().float().cpu().clone() for n, p in self.treinaveis().items()}

    def carregar_treinavel(self, estado: dict):
        atual = self.treinaveis()
        assert set(estado) == set(atual), (sorted(set(estado) ^ set(atual))[:6])
        with torch.no_grad():
            for n, p in atual.items():
                p.copy_(estado[n].to(p.device, p.dtype))

    def grupos(self):
        """(parâmetros do LoRA, parâmetros da projeção: LN, Linear, h_const)."""
        tr = self.treinaveis()
        lora = [p for n, p in tr.items() if n.startswith("dec.")]
        proj = [p for n, p in tr.items() if not n.startswith("dec.")]
        return lora, proj

    def contar(self) -> dict:
        lora, proj = self.grupos()
        return {"treinaveis": sum(p.numel() for p in lora + proj), "lora": sum(p.numel() for p in lora),
                "projecao": sum(p.numel() for p in proj),
                "decoder_congelado": sum(p.numel() for p in self.parameters() if not p.requires_grad)}

    # ------------------------------------------------------------------ forward
    def _E(self):
        return self.dec.get_output_embeddings().weight

    def _E32(self):
        w = self._E()
        if w.dtype == torch.float32:
            return w
        if self._e32 is None or self._e32.device != w.device:
            object.__setattr__(self, "_e32", w.detach().float())
        return self._e32

    def prefixo(self, h, n: int):
        if self.sem_h:
            h = self.h_const.unsqueeze(0).expand(n, -1)
        with _sem_autocast(h):
            hn = self.ln_h(h.float())
        return self.proj(hn).view(n, self.n_prefixo, self.d)

    def ocultos(self, h, x):
        """h (N, d_h) ou None (sem_h); x (N, m) tokens já conhecidos do bloco (m = 0..3) -> (N, m+1, d): saídas do
        decoder (depois da norma final) nas posições que preveem x_{1..m+1}."""
        n = x.shape[0]
        emb = self.dec.get_input_embeddings()
        seq = self.prefixo(h, n).to(emb.weight.dtype)
        if x.shape[1]:
            seq = torch.cat([seq, emb(x)], dim=1)
        out = self.dec.model(inputs_embeds=seq, use_cache=False)[0]
        return out[:, self.n_prefixo - 1:]

    def perda(self, h, alvos, pedaco: int = 4096):
        """CE média (nats/token), teacher forcing. alvos (N, 4). Logits em pedaços com checkpoint."""
        hid = self.ocultos(h, alvos[:, : K - 1]).reshape(-1, self.d)
        y = alvos.reshape(-1)
        w = self._E()
        tot = 0.0
        for i in range(0, hid.shape[0], pedaco):
            if torch.is_grad_enabled():
                tot = tot + checkpoint(_ce_soma, hid[i:i + pedaco], w, y[i:i + pedaco], use_reentrant=False)
            else:
                tot = tot + _ce_soma(hid[i:i + pedaco], w, y[i:i + pedaco])
        return tot / hid.shape[0]

    def _logits(self, hid, exato: bool = True):
        if exato:
            with _sem_autocast(hid):
                return hid.float() @ self._E32().t()
        return (hid @ self._E().t()).float()

    @torch.no_grad()
    def nats(self, h, alvos, pedaco: int = 1024, exato: bool = True):
        """−log p (nats) por token, (N, 4). exato: projeção final e CE em fp32."""
        hid = self.ocultos(h, alvos[:, : K - 1]).reshape(-1, self.d)
        y = alvos.reshape(-1)
        out = [F.cross_entropy(self._logits(hid[i:i + pedaco], exato), y[i:i + pedaco], reduction="none")
               for i in range(0, hid.shape[0], pedaco)]
        return torch.cat(out).view(-1, K)

    @torch.no_grad()
    def amostrar(self, h, n: int | None = None, temperatura: float = 1.0, top_p: float | None = None,
                 gerador: torch.Generator | None = None):
        """Amostra x1..x4 autorregressivamente. h (N, d_h) (ou None com sem_h e n dado) -> (N, 4) long."""
        n = h.shape[0] if h is not None else n
        x = torch.zeros((n, 0), dtype=torch.long, device=self._E().device)
        for _ in range(K):
            logits = self._logits(self.ocultos(h, x)[:, -1]) / temperatura
            # (revisão do orquestrador) só ids que existem nos dados (texto 0..127999 e BOS 128000): os especiais
            # reservados do Llama (≥ 128001) nunca foram vistos pelo CALM nem pela leitura; massa desprezível, mas um
            # sorteio deles voltaria ao backbone como entrada fora da distribuição. A avaliação (nats) não é afetada.
            logits[:, ID_MAX_DADOS + 1:] = float("-inf")
            x = torch.cat([x, amostrar_logits(logits, top_p, gerador)[:, None]], dim=1)
        return x


def criar(dev: str, d_h: int, sem_h: bool, rapido: bool = False, **kw) -> LeituraV7:
    dec, info = carregar_llama(dev, rapido)
    return LeituraV7(dec, d_h, sem_h, info_dec=info, **kw).to(dev)


def salvar_pequeno(caminho, config: dict, melhor: dict, final: dict, extra: dict | None = None):
    """Só os pesos treináveis, fp32: `melhor` (menor média de bits de validação; é o usado na avaliação) e `final`."""
    torch.save({"versao": "v7_decoder_pretreinado", "config": config, "melhor": melhor, "final": final, **(extra or {})},
               caminho)


def carregar_pequeno(caminho, dev: str, qual: str = "melhor"):
    """Recria a leitura (decoder do cache HF + LoRA + projeção) e carrega os pesos treináveis `qual` do .pt."""
    d = torch.load(caminho, map_location="cpu", weights_only=False)
    cfg = d["config"]
    assert cfg.get("versao") == "v7_decoder_pretreinado", f"{caminho} não é uma leitura v7"
    rapido = cfg["decoder"].get("origem") == "aleatorio"
    m = criar(dev, cfg["d_h"], cfg["sem_h"], rapido, n_prefixo=cfg["n_prefixo"], r=cfg["r"], alpha=cfg["alpha"],
              alvos_lora=tuple(cfg["alvos_lora"]))
    assert abs(m.rms_E - cfg["rms_E"]) <= 1e-4 * cfg["rms_E"], f"decoder difere do usado no treino (rms de E {m.rms_E} vs {cfg['rms_E']})"
    m.carregar_treinavel(d[qual]["estado"])
    return m.eval(), d


# --------------------------------------------------------------------------------------------- fontes de h
class FonteLlama:
    """Braço `llama`: h_j = último estado oculto (depois da norma final) de uma cópia SEPARADA do Llama-3.2-1B, congelada
    e sem LoRA, na posição 4j+3 (último token do bloco j), vendo todo o contexto (sempre iniciado por BOS). d_h = 2048. Mesmo alinhamento do h da
    Pythia na v2–v6: h_j prevê alvos[:, j] = ids[:, 4(j+1):4(j+2)]. `completo` dá também as NLL do LM normal (teto)."""
    nome = "llama"

    def __init__(self, dev: str, rapido: bool = False):
        self.modelo, self.info = carregar_llama(dev, rapido)
        self.dev = dev
        self.d_h = int(self.modelo.config.hidden_size)
        self.revisao = self.info.get("revisao")

    @torch.no_grad()
    def ocultos_todos(self, ids):
        """Estados finais (B, L, d) alinhados com ids. O Llama sempre vê um contexto que começa com BOS: as janelas de
        treino do dec_dados são cortes do fluxo de documentos e quase nunca começam com BOS (os segmentos da avaliação
        sempre começam); nesse caso um BOS é posto na frente e a posição dele é descartada. (Num lote misto, a linha
        que já começa com BOS fica com dois; é raro, ~0,2% das janelas.)"""
        if bool((ids[:, 0] == BOS).all()):
            return self.modelo.model(input_ids=ids, use_cache=False)[0]
        x = torch.cat([torch.full_like(ids[:, :1], BOS), ids], dim=1)
        return self.modelo.model(input_ids=x, use_cache=False)[0][:, 1:]

    @torch.no_grad()
    def h(self, ids):
        return self.ocultos_todos(ids)[:, K - 1:-1:K]

    @torch.no_grad()
    def nats_completo(self, ids, pedaco: int = 1024):
        """Teto: NLL (nats) do Llama normal para ids[:, 4:], com contexto completo; projeção final e CE em fp32.
        Devolve (nats (B, L−4), h (B, L/4−1, d)) do MESMO forward."""
        out = self.ocultos_todos(ids)
        hid = out[:, K - 1:-1].reshape(-1, out.shape[-1])
        y = ids[:, K:].reshape(-1)
        w = self.modelo.get_output_embeddings().weight
        with _sem_autocast(hid):
            w32 = w if w.dtype == torch.float32 else w.float()
            nats = torch.cat([F.cross_entropy(hid[i:i + pedaco].float() @ w32.t(), y[i:i + pedaco], reduction="none")
                              for i in range(0, hid.shape[0], pedaco)])
        return nats.view(ids.shape[0], -1), out[:, K - 1:-1:K]

    def modulos_congelados(self):
        return {"llama_fonte": self.modelo}


def carregar_fonte(braco: str, dev: str, rapido: bool = False):
    """Fonte de h do braço: calm -> comum.BaseCALM (sem cabeça/AE); llama -> FonteLlama; semh -> None."""
    if braco == "semh":
        return None
    if braco in MODELO_CALM:           # calm = CALM-M; calm_l / calm_xl = complemento 6 (mesma leitura sobre o h do L e do XL)
        import comum as C
        base = C.BaseCALM(dev, MODELO_CALM[braco])
        base.descartar_cabeca()
        return base
    if braco == "llama":
        return FonteLlama(dev, rapido)
    raise ValueError(braco)
