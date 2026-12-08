"""Leitura discreta autorregressiva (PLANO §2.2): h_j -> 4 tokens do próximo bloco, um a um, com CE.

Sequência por bloco: [p1, p2, p3, p4, e(x1), e(x2), e(x3)] (7 posições, posicional aprendido), atenção causal só
DENTRO do bloco (a leitura só vê o passado por h). As saídas nas posições p4, e(x1), e(x2), e(x3) preveem x1..x4.
Prefixo: LayerNorm(h) -> Linear(d_h -> n_prefixo*d). Corpo: pre-LN, MLP 4x GELU, dropout 0. Embeddings atados.
sem_h=True (piso, §2.4 / adendo 8): h é trocado por um vetor aprendido de dimensão d_h que passa pela MESMA LN+projeção.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

K = 4


class Bloco(nn.Module):
    def __init__(self, d: int, cabecas: int):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.o = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.fc = nn.Linear(d, 4 * d)
        self.pr = nn.Linear(4 * d, d)
        self.cabecas = cabecas

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(d, dim=-1)
        q, k, v = (z.view(b, t, self.cabecas, d // self.cabecas).transpose(1, 2) for z in (q, k, v))
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.o(a.transpose(1, 2).reshape(b, t, d))
        return x + self.pr(F.gelu(self.fc(self.ln2(x))))


def _ce_soma(hid, w, y):
    return F.cross_entropy((hid @ w.t()).float(), y, reduction="sum")


class Leitura(nn.Module):
    def __init__(self, vocab: int, d_h: int = 1024, d: int = 512, camadas: int = 6, cabecas: int = 8,
                 n_prefixo: int = 4, sem_h: bool = False):
        super().__init__()
        self.config = dict(vocab=vocab, d_h=d_h, d=d, camadas=camadas, cabecas=cabecas, n_prefixo=n_prefixo, sem_h=sem_h)
        self.n_prefixo, self.d, self.sem_h = n_prefixo, d, sem_h
        self.ln_h = nn.LayerNorm(d_h)
        self.proj = nn.Linear(d_h, n_prefixo * d)
        self.h_const = nn.Parameter(torch.randn(d_h) * 0.02) if sem_h else None
        self.emb = nn.Embedding(vocab, d)
        self.pos = nn.Parameter(torch.zeros(n_prefixo + K - 1, d))
        self.blocos = nn.ModuleList([Bloco(d, cabecas) for _ in range(camadas)])
        self.ln_f = nn.LayerNorm(d)
        self._iniciar(camadas)

    def _iniciar(self, camadas):
        for nome, p in self.named_parameters():
            if nome == "h_const":
                continue
            if p.dim() >= 2:
                std = 0.02 / math.sqrt(2 * camadas) if nome.endswith(("o.weight", "pr.weight")) else 0.02
                nn.init.normal_(p, 0.0, std)
            elif nome.endswith("bias"):
                nn.init.zeros_(p)

    def contar(self) -> dict:
        tot = sum(p.numel() for p in self.parameters())
        emb = self.emb.weight.numel()
        return {"total": tot, "embedding_atado": emb, "nao_embedding": tot - emb}

    def prefixo(self, h, n: int):
        if self.sem_h:
            h = self.h_const.unsqueeze(0).expand(n, -1)
        return self.proj(self.ln_h(h)).view(n, self.n_prefixo, self.d)

    def ocultos(self, h, x):
        """h (N, d_h) ou None (sem_h); x (N, m) tokens já conhecidos do bloco (m=0..3) -> saídas (N, m+1, d)
        nas posições que preveem x_{1..m+1}."""
        n = x.shape[0]
        seq = self.prefixo(h, n)
        if x.shape[1]:
            seq = torch.cat([seq, self.emb(x)], dim=1)
        seq = seq + self.pos[: seq.shape[1]]
        for b in self.blocos:
            seq = b(seq)
        return self.ln_f(seq[:, self.n_prefixo - 1:])

    def perda(self, h, alvos, pedaco: int = 8192):
        """CE média (nats/token) com teacher forcing. alvos (N, 4). Logits em pedaços com checkpoint (não
        materializa N*4 x vocab)."""
        hid = self.ocultos(h, alvos[:, : K - 1]).reshape(-1, self.d)
        y = alvos.reshape(-1)
        tot = 0.0
        for i in range(0, hid.shape[0], pedaco):
            if torch.is_grad_enabled():
                tot = tot + checkpoint(_ce_soma, hid[i:i + pedaco], self.emb.weight, y[i:i + pedaco], use_reentrant=False)
            else:
                tot = tot + _ce_soma(hid[i:i + pedaco], self.emb.weight, y[i:i + pedaco])
        return tot / hid.shape[0]

    @torch.no_grad()
    def nats(self, h, alvos, pedaco: int = 8192):
        """−log p (nats) por token, (N, 4), sem gradiente."""
        hid = self.ocultos(h, alvos[:, : K - 1]).reshape(-1, self.d)
        y = alvos.reshape(-1)
        out = []
        for i in range(0, hid.shape[0], pedaco):
            out.append(F.cross_entropy((hid[i:i + pedaco] @ self.emb.weight.t()).float(), y[i:i + pedaco], reduction="none"))
        return torch.cat(out).view(-1, K)

    @torch.no_grad()
    def amostrar(self, h, n: int | None = None, temperatura: float = 1.0, top_p: float | None = None,
                 gerador: torch.Generator | None = None):
        """Amostra x1..x4 autorregressivamente. h (N, d_h) (ou None com sem_h e n dado) -> (N, 4) long."""
        n = h.shape[0] if h is not None else n
        dev = self.emb.weight.device
        x = torch.zeros((n, 0), dtype=torch.long, device=dev)
        for _ in range(K):
            logits = (self.ocultos(h, x)[:, -1] @ self.emb.weight.t()).float() / temperatura
            x = torch.cat([x, amostrar_logits(logits, top_p, gerador)[:, None]], dim=1)
        return x


def amostrar_logits(logits, top_p=None, gerador=None):
    p = torch.softmax(logits.float(), dim=-1)
    if top_p is not None and top_p < 1.0:
        ps, idx = p.sort(dim=-1, descending=True)
        cum = ps.cumsum(-1)
        ps = torch.where(cum - ps >= top_p, torch.zeros_like(ps), ps)   # mantém o menor prefixo com massa >= top_p
        escolha = torch.multinomial(ps / ps.sum(-1, keepdim=True), 1, generator=gerador)
        return idx.gather(-1, escolha).squeeze(-1)
    return torch.multinomial(p, 1, generator=gerador).squeeze(-1)


def salvar_pequeno(leitura: Leitura, caminho, extra: dict | None = None):
    # (revisor 07/12) pesos em fp32: arredondar para bf16 mudaria a NLL avaliada em relação à validação do treino
    sd = {k: v.detach().float().cpu() for k, v in leitura.state_dict().items()}
    torch.save({"config": leitura.config, "estado_fp32": sd, **(extra or {})}, caminho)


def carregar_pequeno(caminho, dev):
    d = torch.load(caminho, map_location="cpu", weights_only=False)
    m = Leitura(**d["config"])
    m.load_state_dict({k: v.float() for k, v in (d.get("estado_fp32") or d["estado_bf16"]).items()})
    return m.to(dev).eval(), d
