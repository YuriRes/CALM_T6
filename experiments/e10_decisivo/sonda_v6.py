"""v6 (Adendo 8 do PLANO): as sondas lineares da v4/v5 com a matriz de vocabulário E TREINÁVEL ("âncora treinável").

    logits_k = s · E · (A_k · h + b_k)        (n, V),  k = 1..4
Única mudança em relação a sonda_v4: E deixa de ser a matriz congelada emprestada do backbone e passa a ser um
nn.Parameter (fp32), UMA por braço (compartilhada pelas 4 posições, como na v4/v5), inicializada com uma CÓPIA da âncora:
  Pythia: embed_out.weight (50304 x 1024, o unembedding real);  CALM-M: transformer.embed_tokens.weight (128257 x 1024).
A cópia é necessária: no CALM a âncora é a tabela de ENTRADA do próprio backbone (embed_tokens -> embed_proj), que
precisa continuar intacta para que h não mude. A âncora original continua congelada no backbone (hash conferido).
Tudo o mais é sonda_v4: s = 1, init A_k = I, b_k = 0, pré-condicionamento diagonal A = W·diag(1/σ), b = c − Aμ,
A·h + b em fp32, produto com E em bf16 no treino (autocast) e fp32 na validação/avaliação.
Consequências (registradas no Adendo 8):
  - com E compartilhada, as 4 sondas deixam de ser independentes e o problema deixa de ser convexo (E·A é bilinear);
  - a regra "melhor ponto de validação por k" passa a guardar (A_k, b_k) E a E daquele passo. Por isso uma sonda
    carregada para avaliação pode ter uma E por posição (`E_por_k`); passo 0 = a própria âncora (nada é copiado).
  - Pythia, passo 0: A_1 = I, b_1 = 0 e E = cópia exata de embed_out => k = 1 é exatamente a Pythia completa (controle).
"""
from __future__ import annotations

import contextlib

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

import sonda_v4 as S4

K = S4.K
S_FIXO = S4.S_FIXO
TIPO = "sonda_linear_por_posicao_v6_E_treinavel"
matriz_vocab = S4.matriz_vocab          # âncora congelada do backbone (referência)
_sem_autocast = S4._sem_autocast


def _ce_soma(z, w, y):
    return F.cross_entropy((z @ w.t()).float(), y, reduction="sum")


class SondaV6(nn.Module):
    """Parâmetros treináveis W_k, c_k (como na v4) e E (V, d_h) em fp32, init = cópia da âncora."""

    def __init__(self, d_h: int, vocab: int, *, E0: torch.Tensor, s: float = S_FIXO, info_vocab: dict | None = None,
                 mu: torch.Tensor | None = None, sigma: torch.Tensor | None = None):
        super().__init__()
        assert E0.shape[0] >= vocab and E0.shape[1] == d_h, (E0.shape, vocab, d_h)
        mu = torch.zeros(d_h) if mu is None else mu.detach().float().cpu()
        sigma = torch.ones(d_h) if sigma is None else sigma.detach().float().cpu()
        self.register_buffer("mu", mu.clone())
        self.register_buffer("sigma", sigma.clone())
        self.W = nn.Parameter(torch.diag(sigma).repeat(K, 1, 1))   # (K, d_e, d_h)
        self.c = nn.Parameter(mu.clone().repeat(K, 1))              # (K, d_e)
        self.E = nn.Parameter(E0.detach().to(dtype=torch.float32, copy=True))   # CÓPIA treinável da âncora
        self.E_por_k = None        # avaliação: lista de K tensores (V, d_h) (melhor ponto por k); None -> self.E
        self.s = float(s)
        self.vocab = int(vocab)
        self.d_h = int(d_h)
        self.config = {"tipo": TIPO, "K": K, "d_h": d_h, "vocab": vocab, "s": self.s,
                       "init": "A_k = I, b_k = 0, E = cópia da âncora", "info_vocab": info_vocab or {},
                       "E": "treinável (nn.Parameter fp32), uma por braço, compartilhada pelas 4 posições",
                       "precondicionamento": "A = W·diag(1/σ), b = c − Aμ (μ, σ de h no treino do braço)"}

    def A_b(self):
        with _sem_autocast(self.W):
            A = self.W / self.sigma
            b = self.c - torch.einsum("ked,d->ke", A, self.mu)
        return A, b

    def grupos(self):
        """(parâmetros da sonda A/b, parâmetro E) para grupos de lr separados no AdamW."""
        return [self.W, self.c], [self.E]

    def contar(self) -> dict:
        return {"treinaveis": sum(p.numel() for p in self.parameters()), "A": self.W.numel(), "b": self.c.numel(),
                "E_treinavel": int(self.E.numel())}

    def z(self, h: torch.Tensor) -> torch.Tensor:
        A, b = self.A_b()
        with _sem_autocast(h):
            return (torch.einsum("nd,ked->nke", h.float(), A) + b) * self.s

    def perda(self, h, alvos, pedaco: int = 8192):
        """CE média por token (soma das 4 sondas / 4). No autocast (GPU) E entra em bf16 (cópia diferenciável)."""
        z = self.z(h).reshape(-1, self.d_h)
        y = alvos.reshape(-1)
        bf = z.is_cuda and torch.is_autocast_enabled()
        w = self.E.to(torch.bfloat16) if bf else self.E
        tot = 0.0
        for i in range(0, z.shape[0], pedaco):
            zz = z[i:i + pedaco]
            if bf:
                zz = zz.to(torch.bfloat16)
            if torch.is_grad_enabled():
                tot = tot + checkpoint(_ce_soma, zz, w, y[i:i + pedaco], use_reentrant=False)
            else:
                tot = tot + _ce_soma(zz, w, y[i:i + pedaco])
        return tot / z.shape[0]

    @torch.no_grad()
    def nats(self, h, alvos, pedaco: int = 8192, exato: bool = True):
        """NLL (n, K) em nats; fp32 sem autocast quando exato=True. Usa E_por_k[k] se definido (avaliação)."""
        z = self.z(h)                                   # (n, K, d)
        n = z.shape[0]
        ctx = _sem_autocast(z) if exato else contextlib.nullcontext()
        out = torch.empty(n, K, device=z.device, dtype=torch.float32)
        with ctx:
            for k in range(K):
                w = self.E if self.E_por_k is None else self.E_por_k[k]
                w = w.float() if exato else w
                zk = z[:, k]
                yk = alvos[:, k]
                out[:, k] = torch.cat([F.cross_entropy((zk[i:i + pedaco] @ w.t()).float(), yk[i:i + pedaco], reduction="none")
                                       for i in range(0, n, pedaco)])
        return out

    @torch.no_grad()
    def estado_k(self, k: int) -> dict:
        A, b = self.A_b()
        return {"A": A[k].detach().float().cpu().clone(), "b": b[k].detach().float().cpu().clone()}

    @torch.no_grad()
    def deriva_E(self, E0: torch.Tensor) -> dict:
        """Quanto E se afastou da âncora (diagnóstico)."""
        d = self.E.float() - E0.float()
        nr = d.norm(dim=1)
        n0 = E0.float().norm(dim=1)
        ok = n0 > 1e-6                     # o embed_tokens do CALM tem linhas nulas (tokens especiais não usados)
        rel = nr[ok] / n0[ok]
        return {"rel_frobenius": float(d.norm() / E0.float().norm()), "rel_linha_mediana": float(rel.median()),
                "rel_linha_max": float(rel.max()), "linhas_ancora_nulas": int((~ok).sum()),
                "norma_max_linhas_nulas": float(nr[~ok].max()) if (~ok).any() else 0.0, "abs_max": float(d.abs().max())}


def criar(base, vocab: int, d_h: int, mu=None, sigma=None) -> SondaV6:
    e, info = matriz_vocab(base)
    info = {**info, "E_v6": "cópia treinável da âncora acima"}
    return SondaV6(d_h, vocab, E0=e, info_vocab=info, mu=mu, sigma=sigma)


def salvar_pequeno(sonda: SondaV6, caminho, melhor: list[dict] | None, E_snap: dict, passo_final: int,
                   extra: dict | None = None):
    """A, b EFETIVOS (fp32) final e melhor por k, e as E necessárias, por passo: E_por_passo[p] (fp32, CPU).
    Passo 0 nunca é salvo (é a âncora do backbone). 'final' usa E_por_passo[passo_final]."""
    A, b = sonda.A_b()
    E_por_passo = {int(p): t for p, t in E_snap.items() if int(p) != 0}
    E_por_passo[int(passo_final)] = sonda.E.detach().float().cpu().clone()
    final = {"A": A.detach().float().cpu(), "b": b.detach().float().cpu(), "E_passo": int(passo_final)}
    d = {"config": sonda.config, "final": final, "versao": "v6_sonda_linear_E_treinavel", "E_por_passo": E_por_passo,
         **(extra or {})}
    if melhor:
        d["melhor"] = {"A": torch.stack([m["estado"]["A"] for m in melhor]),
                       "b": torch.stack([m["estado"]["b"] for m in melhor]),
                       "passo_por_k": [m["passo"] for m in melhor], "bits_val_por_k": [m["bits"] for m in melhor],
                       "E_passo_por_k": [int(m["passo"]) for m in melhor]}
        for p in d["melhor"]["E_passo_por_k"]:
            assert p == 0 or p in E_por_passo, f"E do passo {p} ausente"
    torch.save(d, caminho)


def carregar_pequeno(caminho, dev, base, estado: str = "melhor"):
    """estado: 'melhor' (A_k, b_k e E do melhor ponto de validação de cada k), 'final' ou 'identidade' (passo 0)."""
    e, info = matriz_vocab(base)
    if estado == "identidade":
        cfg = {"vocab": int(base.vocab), "d_h": int(base.d_h)}
        d = {"config": cfg}
    else:
        d = torch.load(caminho, map_location="cpu", weights_only=False)
        cfg = d["config"]
        assert cfg.get("tipo") == TIPO, f"{caminho} não é uma sonda v6"
        assert abs(cfg["s"] - S_FIXO) < 1e-12
    m = SondaV6(cfg["d_h"], cfg["vocab"], E0=e, info_vocab=info)      # μ=0, σ=1: W = A, c = b; E = âncora
    if estado != "identidade":
        usar_melhor = estado == "melhor" and "melhor" in d
        st = d["melhor"] if usar_melhor else d["final"]
        with torch.no_grad():
            m.W.copy_(st["A"])
            m.c.copy_(st["b"])
        passos = st["E_passo_por_k"] if usar_melhor else [st["E_passo"]] * K
        cache = {}
        for p in passos:
            if p not in cache:
                cache[p] = e.detach().float() if p == 0 else d["E_por_passo"][p].to(e.device)
        m.E_por_k = [cache[p] for p in passos]
    m = m.to(dev).eval()
    if m.E_por_k is not None:
        m.E_por_k = [t.to(dev) for t in m.E_por_k]
    return m, d
