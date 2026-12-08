"""v3 (Adendo 4 do PLANO): leitura discreta AR ANCORADA no vocabulário do próprio backbone (congelado).

Única mudança em relação a leitura.Leitura (v2): os embeddings aleatórios atados (vocab x 512, treináveis) saem e entram
  - saída:   logits = s_out · (W_up · h_leitura) · E_outᵀ    W_up: Linear(512 -> 1024, sem bias), treinável
  - entrada: e(x)   = s_in · W_down · E_in[x]                 W_down: Linear(1024 -> 512, sem bias), treinável
com E congelada e emprestada do backbone (não é copiada, não entra no state_dict nem no .pt):
  - Pythia-410m: E_out = embed_out.weight (50304 x 1024, o unembedding), E_in = gpt_neox.embed_in.weight;
  - CALM-M:      E_out = E_in = transformer.embed_tokens.weight (128257 x 1024; o CALM não tem unembedding de tokens).
s_M = 1 / sqrt(média_v ||M[v]||²) é um escalar FIXO por matriz (s_in de E_in, s_out de E_out; mesma regra nos dois
braços; no CALM E_in = E_out, logo s_in = s_out). Ele só põe a escala inicial dos logits e da entrada igual à da v2
(W_up/W_down com init normal 0,02 -> desvio inicial dos logits ~0,45 e da entrada ~0,02 por coordenada, como na v2)
sem mexer na forma de E
(normas relativas das linhas e geometria ficam intactas). Registrado em `config`.

O corpo (prefixo LN+Linear 1024->4x512, 6 camadas pre-LN d=512, posicional, ln_f) é o MESMO da v2 e, com a mesma semente,
recebe a MESMA inicialização da v2: o construtor da v2 é chamado inteiro (inclusive o nn.Embedding, para consumir o RNG
na mesma ordem) e só depois o embedding aleatório é descartado e W_up/W_down são criados.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from leitura import K, Leitura, amostrar_logits  # noqa: F401  (amostrar_logits reexportado)


def matrizes_vocab(base) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """(E_in, E_out, info) congeladas do backbone (referências, sem cópia)."""
    if base.nome == "pythia":
        e_in = base.modelo.gpt_neox.embed_in.weight
        e_out = base.modelo.embed_out.weight
        info = {"E_in": "gpt_neox.embed_in.weight", "E_out": "embed_out.weight"}
    elif base.nome == "calm":
        e_in = e_out = base.modelo.transformer.embed_tokens.weight
        info = {"E_in": "transformer.embed_tokens.weight", "E_out": "transformer.embed_tokens.weight (mesma)"}
    else:
        raise ValueError(base.nome)
    assert not e_in.requires_grad and not e_out.requires_grad, "E precisa estar congelada"
    info.update(forma_E_in=list(e_in.shape), forma_E_out=list(e_out.shape), dtype=str(e_out.dtype))
    return e_in, e_out, info


def escala_de(e: torch.Tensor) -> float:
    with torch.no_grad():
        return float(1.0 / e.float().pow(2).sum(1).mean().sqrt())


def _ce_soma_v3(hid, w, y):
    return F.cross_entropy((hid @ w.t()).float(), y, reduction="sum")


class LeituraAncorada(Leitura):
    def __init__(self, vocab: int, d_h: int = 1024, d: int = 512, camadas: int = 6, cabecas: int = 8,
                 n_prefixo: int = 4, sem_h: bool = False, *, e_in: torch.Tensor, e_out: torch.Tensor,
                 escalas: tuple[float, float] | None = None, info_vocab: dict | None = None):
        assert not sem_h, "v3: piso sem h não implementado (fora do Adendo 4)"
        super().__init__(vocab, d_h, d, camadas, cabecas, n_prefixo, sem_h)   # mesma init do corpo que a v2
        del self.emb                                                       # embedding aleatório da v2 sai
        assert e_out.shape[0] >= vocab and e_in.shape[0] >= vocab, (e_in.shape, e_out.shape, vocab)
        d_e = int(e_out.shape[1])
        assert int(e_in.shape[1]) == d_e
        self.w_up = nn.Linear(d, d_e, bias=False)
        self.w_down = nn.Linear(d_e, d, bias=False)
        nn.init.normal_(self.w_up.weight, 0.0, 0.02)
        nn.init.normal_(self.w_down.weight, 0.0, 0.02)
        # E congelada: atributos comuns (não Parameter, não buffer) -> fora do state_dict, do otimizador e do .pt
        object.__setattr__(self, "E_in", e_in)
        object.__setattr__(self, "E_out", e_out)
        self.s_in, self.s_out = (float(escalas[0]), float(escalas[1])) if escalas else (escala_de(e_in), escala_de(e_out))
        self.config.update(ancora_vocab=True, d_e=d_e, s_in=self.s_in, s_out=self.s_out, info_vocab=info_vocab or {})

    # ------------------------------------------------------------------ peças trocadas
    def _w(self, E, ref):
        return E if E.dtype == ref.dtype or ref.is_cuda else E.to(ref.dtype)   # na GPU o autocast converte

    def entrada(self, x):
        e = F.embedding(x, self._w(self.E_in, self.w_down.weight))
        return self.w_down(e) * self.s_in

    def para_vocab(self, hid):
        """hid (n, d) -> (n, d_e) já com a escala; logits = para_vocab(hid) @ E_outᵀ."""
        return self.w_up(hid) * self.s_out

    def contar(self) -> dict:
        tot = sum(p.numel() for p in self.parameters())
        return {"total": tot, "treinaveis": sum(p.numel() for p in self.parameters() if p.requires_grad),
                "w_up_w_down": self.w_up.weight.numel() + self.w_down.weight.numel(),
                "nao_embedding": tot, "embedding_atado": 0,
                "E_congelada_emprestada": int(self.E_out.numel() + (0 if self.E_in is self.E_out else self.E_in.numel()))}

    def ocultos(self, h, x):
        n = x.shape[0]
        seq = self.prefixo(h, n)
        if x.shape[1]:
            seq = torch.cat([seq, self.entrada(x).to(seq.dtype)], dim=1)
        seq = seq + self.pos[: seq.shape[1]]
        for b in self.blocos:
            seq = b(seq)
        return self.ln_f(seq[:, self.n_prefixo - 1:])

    def perda(self, h, alvos, pedaco: int = 8192):
        hid = self.para_vocab(self.ocultos(h, alvos[:, : K - 1]).reshape(-1, self.d))
        y = alvos.reshape(-1)
        w = self._w(self.E_out, hid)
        tot = 0.0
        for i in range(0, hid.shape[0], pedaco):
            if torch.is_grad_enabled():
                tot = tot + checkpoint(_ce_soma_v3, hid[i:i + pedaco], w, y[i:i + pedaco], use_reentrant=False)
            else:
                tot = tot + _ce_soma_v3(hid[i:i + pedaco], w, y[i:i + pedaco])
        return tot / hid.shape[0]

    @torch.no_grad()
    def nats(self, h, alvos, pedaco: int = 8192):
        hid = self.para_vocab(self.ocultos(h, alvos[:, : K - 1]).reshape(-1, self.d))
        y = alvos.reshape(-1)
        w = self._w(self.E_out, hid)
        out = [F.cross_entropy((hid[i:i + pedaco] @ w.t()).float(), y[i:i + pedaco], reduction="none")
               for i in range(0, hid.shape[0], pedaco)]
        return torch.cat(out).view(-1, K)

    @torch.no_grad()
    def amostrar(self, h, n: int | None = None, temperatura: float = 1.0, top_p: float | None = None,
                 gerador: torch.Generator | None = None):
        n = h.shape[0] if h is not None else n
        dev = self.w_up.weight.device
        x = torch.zeros((n, 0), dtype=torch.long, device=dev)
        for _ in range(K):
            hid = self.para_vocab(self.ocultos(h, x)[:, -1])
            logits = (hid @ self._w(self.E_out, hid).t()).float()[:, : self.config["vocab"]] / temperatura
            x = torch.cat([x, amostrar_logits(logits, top_p, gerador)[:, None]], dim=1)
        return x


def criar(base, vocab: int, d_h: int, cfg: dict) -> LeituraAncorada:
    e_in, e_out, info = matrizes_vocab(base)
    return LeituraAncorada(vocab, d_h, **cfg, e_in=e_in, e_out=e_out, info_vocab=info)


def salvar_pequeno(leitura: LeituraAncorada, caminho, extra: dict | None = None):
    """Só os pesos treináveis (fp32); E NÃO é salva (vem do backbone na carga)."""
    sd = {k: v.detach().float().cpu() for k, v in leitura.state_dict().items()}
    assert not any(k.startswith(("E_in", "E_out", "emb.")) for k in sd), "E vazou para o state_dict"
    torch.save({"config": leitura.config, "estado_fp32": sd, "versao": "v3_ancora_vocab", **(extra or {})}, caminho)


def carregar_pequeno(caminho, dev, base):
    """Recria a leitura v3 com E do backbone já carregado e confere a escala salva (mesma E)."""
    d = torch.load(caminho, map_location="cpu", weights_only=False)
    cfg = dict(d["config"])
    assert cfg.get("ancora_vocab"), f"{caminho} não é uma leitura v3 (ancora_vocab)"
    e_in, e_out, info = matrizes_vocab(base)
    esc = (escala_de(e_in), escala_de(e_out))
    for a, b in zip(esc, (cfg["s_in"], cfg["s_out"])):
        assert abs(a - b) <= 1e-6 * max(1.0, abs(a)), f"E do backbone difere da do treino ({esc} vs {cfg['s_in'], cfg['s_out']})"
    kw = {k: cfg[k] for k in ("vocab", "d_h", "d", "camadas", "cabecas", "n_prefixo", "sem_h")}
    m = LeituraAncorada(**kw, e_in=e_in, e_out=e_out, escalas=(cfg["s_in"], cfg["s_out"]), info_vocab=info)
    m.load_state_dict({k: v.float() for k, v in d["estado_fp32"].items()})
    return m.to(dev).eval(), d
