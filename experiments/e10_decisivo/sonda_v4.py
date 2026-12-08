"""v4 (Adendo 5 do PLANO): SONDAS LINEARES por posição k = 1..4 sobre o h congelado, saída no vocabulário congelado.

    logits_k = s · E · (A_k · h + b_k)        (n, V),  k = 1..4
  - h: o MESMO estado da v2/v3 (CALM-M: calm_t6.brier.estados_ocultos, h_j prevê o bloco j+1;
       Pythia-410m em fp32: last_hidden_state pós final_layer_norm na posição 4j+3).
  - E: matriz de vocabulário CONGELADA do próprio backbone, emprestada (não é parâmetro, buffer, nem vai para o .pt):
       Pythia: embed_out.weight (50304 x 1024, o unembedding real); CALM-M: transformer.embed_tokens.weight (128257 x 1024).
  - A_k ∈ R^{1024x1024} e b_k ∈ R^{1024} treináveis; INIT A_k = I, b_k = 0 em todos os braços e posições.
  - s: escalar FIXO = 1,0 nos dois braços (mesma regra). Com s = 1, A_1 = I, b_1 = 0, a sonda k=1 da Pythia é EXATAMENTE
       embed_out(h) = a previsão de próximo token da própria Pythia (a regra de escala da v3 daria s = 1,26 na Pythia e
       quebraria essa identidade; no CALM a v3 dava 0,927 ≈ 1).
  - Treino com pré-condicionamento diagonal (ver Sonda): A = W·diag(1/σ), b = c − Aμ; a função e a init (A=I, b=0)
    não mudam; o .pt guarda A, b efetivos.
  - Cada k é uma sonda independente (parâmetros disjuntos; a perda é a soma das 4 CE; sem clip global) -> o problema é
    CONVEXO em (A_k, b_k) (logits lineares nos parâmetros + CE): a inicialização só muda a velocidade, não o ótimo.
  - A·h + b é calculado SEMPRE em fp32 (fora do autocast); o produto com E usa bf16 no treino (autocast, GPU) e fp32 na
    validação/avaliação (`exato=True`).
"""
from __future__ import annotations

import contextlib

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

K = 4
S_FIXO = 1.0


def matriz_vocab(base) -> tuple[torch.Tensor, dict]:
    """E congelada do backbone (referência, sem cópia)."""
    if base.nome == "pythia":
        e = base.modelo.embed_out.weight
        info = {"E": "embed_out.weight (unembedding da Pythia)"}
        assert getattr(base.modelo.embed_out, "bias", None) is None, "embed_out com bias: identidade não seria exata"
    elif base.nome == "calm":
        e = base.modelo.transformer.embed_tokens.weight
        info = {"E": "transformer.embed_tokens.weight (o CALM não tem unembedding de tokens)"}
    else:
        raise ValueError(base.nome)
    assert not e.requires_grad, "E precisa estar congelada"
    info.update(forma_E=list(e.shape), dtype_E=str(e.dtype))
    return e, info


def _sem_autocast(t: torch.Tensor):
    if t.is_cuda:
        return torch.autocast(device_type="cuda", enabled=False)
    return contextlib.nullcontext()


def _ce_soma(z, w, y):
    return F.cross_entropy((z @ w.t()).float(), y, reduction="sum")


class Sonda(nn.Module):
    """Parâmetros treináveis W_k, c_k; a função é SEMPRE z_k = A_k h + b_k com
         A_k = W_k · diag(1/σ),   b_k = c_k − A_k μ        (μ, σ: buffers fixos por braço, estatísticas de h no treino)
    É uma reparametrização (pré-condicionamento diagonal do AdamW: cada coluna de A anda em unidades do desvio da
    coordenada de h); a classe de funções e a convexidade não mudam. Init W_k = diag(σ), c_k = μ => A_k = I e b_k = 0
    EXATAMENTE (σ/σ = 1 e I·μ = μ são exatos em ponto flutuante). Sem μ/σ (μ=0, σ=1): W = A e c = b."""

    def __init__(self, d_h: int, vocab: int, *, E: torch.Tensor, s: float = S_FIXO, info_vocab: dict | None = None,
                 mu: torch.Tensor | None = None, sigma: torch.Tensor | None = None):
        super().__init__()
        assert E.shape[0] >= vocab and E.shape[1] == d_h, (E.shape, vocab, d_h)
        mu = torch.zeros(d_h) if mu is None else mu.detach().float().cpu()
        sigma = torch.ones(d_h) if sigma is None else sigma.detach().float().cpu()
        self.register_buffer("mu", mu.clone())
        self.register_buffer("sigma", sigma.clone())
        self.W = nn.Parameter(torch.diag(sigma).repeat(K, 1, 1))   # (K, d_e, d_h)
        self.c = nn.Parameter(mu.clone().repeat(K, 1))              # (K, d_e)
        object.__setattr__(self, "E", E)                             # fora do state_dict/otimizador/.pt
        self.s = float(s)
        self.vocab = int(vocab)
        self.d_h = int(d_h)
        self._E32 = None
        self.config = {"tipo": "sonda_linear_por_posicao_v4", "K": K, "d_h": d_h, "vocab": vocab, "s": self.s,
                       "init": "A_k = I, b_k = 0", "info_vocab": info_vocab or {},
                       "precondicionamento": "A = W·diag(1/σ), b = c − Aμ (μ, σ de h no treino do braço)"}

    def A_b(self):
        with _sem_autocast(self.W):
            A = self.W / self.sigma
            b = self.c - torch.einsum("ked,d->ke", A, self.mu)
        return A, b

    def contar(self) -> dict:
        return {"treinaveis": sum(p.numel() for p in self.parameters()), "A": self.W.numel(), "b": self.c.numel(),
                "E_congelada_emprestada": int(self.E.numel())}

    def z(self, h: torch.Tensor) -> torch.Tensor:
        """h (n, d_h) -> (n, K, d_e) = s·(A_k h + b_k), sempre em fp32."""
        A, b = self.A_b()
        with _sem_autocast(h):
            return (torch.einsum("nd,ked->nke", h.float(), A) + b) * self.s

    def _w(self, exato: bool):
        if not exato:
            return self.E
        if self.E.dtype == torch.float32:
            return self.E
        if self._E32 is None:
            self._E32 = self.E.float()
        return self._E32

    def perda(self, h, alvos, pedaco: int = 8192):
        """CE média por token (média sobre blocos e as 4 posições; soma das 4 sondas / 4). alvos (n, K)."""
        z = self.z(h).reshape(-1, self.d_h)
        y = alvos.reshape(-1)
        w = self.E
        tot = 0.0
        for i in range(0, z.shape[0], pedaco):
            zz = z[i:i + pedaco]
            if zz.is_cuda and torch.is_autocast_enabled():
                zz = zz.to(torch.bfloat16)
            if torch.is_grad_enabled():
                tot = tot + checkpoint(_ce_soma, zz, w, y[i:i + pedaco], use_reentrant=False)
            else:
                tot = tot + _ce_soma(zz, w, y[i:i + pedaco])
        return tot / z.shape[0]

    @torch.no_grad()
    def nats(self, h, alvos, pedaco: int = 8192, exato: bool = True):
        """NLL (n, K) em nats. exato=True: tudo em fp32, sem autocast (validação e avaliação)."""
        z = self.z(h).reshape(-1, self.d_h)
        y = alvos.reshape(-1)
        w = self._w(exato)
        ctx = _sem_autocast(z) if exato else contextlib.nullcontext()
        with ctx:
            out = [F.cross_entropy((z[i:i + pedaco] @ w.t()).float(), y[i:i + pedaco], reduction="none")
                   for i in range(0, z.shape[0], pedaco)]
        return torch.cat(out).view(-1, K)

    @torch.no_grad()
    def estado_k(self, k: int) -> dict:
        A, b = self.A_b()
        return {"A": A[k].detach().float().cpu().clone(), "b": b[k].detach().float().cpu().clone()}


def criar(base, vocab: int, d_h: int, mu=None, sigma=None) -> Sonda:
    e, info = matriz_vocab(base)
    return Sonda(d_h, vocab, E=e, info_vocab=info, mu=mu, sigma=sigma)


def salvar_pequeno(sonda: Sonda, caminho, melhor: list[dict] | None, extra: dict | None = None):
    """Estado final (A, b EFETIVOS em fp32) e, por posição, o melhor ponto de validação. E NÃO é salva."""
    A, b = sonda.A_b()
    final = {"A": A.detach().float().cpu(), "b": b.detach().float().cpu()}
    d = {"config": sonda.config, "final": final, "versao": "v4_sonda_linear", **(extra or {})}
    if melhor:
        d["melhor"] = {"A": torch.stack([m["estado"]["A"] for m in melhor]),
                       "b": torch.stack([m["estado"]["b"] for m in melhor]),
                       "passo_por_k": [m["passo"] for m in melhor], "bits_val_por_k": [m["bits"] for m in melhor]}
    torch.save(d, caminho)


def carregar_pequeno(caminho, dev, base, estado: str = "melhor"):
    """estado: 'melhor' (por posição, melhor ponto de validação), 'final' ou 'identidade' (passo 0, sem treino)."""
    e, info = matriz_vocab(base)
    if estado == "identidade":
        cfg = {"vocab": int(base.vocab), "d_h": int(base.d_h)}
        d = {"config": cfg}
    else:
        d = torch.load(caminho, map_location="cpu", weights_only=False)
        cfg = d["config"]
        assert cfg.get("tipo") == "sonda_linear_por_posicao_v4", f"{caminho} não é uma sonda v4"
        assert abs(cfg["s"] - S_FIXO) < 1e-12
    m = Sonda(cfg["d_h"], cfg["vocab"], E=e, info_vocab=info)      # μ=0, σ=1: W = A, c = b
    if estado != "identidade":
        st = d["melhor"] if (estado == "melhor" and "melhor" in d) else d["final"]
        with torch.no_grad():
            m.W.copy_(st["A"])
            m.c.copy_(st["b"])
    return m.to(dev).eval(), d
