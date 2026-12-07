"""Estimador Rao-Blackwell (RB) da verossimilhança por token do CALM (rodada 2 do laço).

Cópia idêntica em rodada2/G-busca-x-modelo-v2/ e rodada2/A-fase-grade/ (cada pasta autocontida).
Derivado de rodada1/G-busca-x-modelo/rodar.py (amostrar_cabeca, ruído comum, bootstrap).

Para um bloco-alvo (t_1..t_4) com estado h do backbone:
    p̂_RB(t_k) = (1/N) Σ_i softmax(decoder(z_i))[k, t_k],  z_i = cabeça(h, u_i),  u_i ~ U(−½, ½)^64
ATENÇÃO (revisor, rodada 2): apesar do nome, NÃO é a Rao-Blackwellização do estimador de frequência da rodada 1.
A geração do CALM decodifica z por ARGMAX, então a probabilidade real do token sob o modelo é E_z[1(argmax = t_k)]
(o que o estimador de frequência estima). Aqui se estima E_z[softmax(decoder(z))[t_k]], uma versão suavizada
(seria exata se o decoder amostrasse do softmax). As duas coincidem quando o decoder é quase determinístico
(reconstrução 99,99%) e a suavizada não tem o piso 1/(2N). Comparações pareadas (humano − T=1, fase k − fase 0)
usam a mesma grandeza nos dois lados; o valor absoluto não é a verossimilhança do gerador.
log p̂_RB = logsumexp_i log softmax_i − log N (calculado em fp32, acumulado em pedaços de amostras).
Também devolve o estimador de frequência (argmax, piso 1/(2N)) nas MESMAS amostras, para comparar com a
rodada 1, e a probabilidade média de tokens extras (ex.: ' the') por posição do bloco.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from calm_t6.brier import estados_ocultos


@torch.no_grad()
def amostrar_cabeca(cabeca, h, ruido):
    """Igual a MLPGenerator.sample, mas com o ruído dado. h (P, H), ruido (P, n, 64) -> z (P, n, latente)."""
    ne = cabeca.norm_noise(cabeca.noise_embd(ruido))
    hs = cabeca.norm_hidden(cabeca.hidden_embd(h)).unsqueeze(1).expand(-1, ruido.shape[1], -1)
    for bloco in cabeca.mlp_blocks:
        ne = bloco(ne, hs)
    return cabeca.final_layer(ne)


def ruido_comum(n_blocos: int, n: int, noise_size: int, semente: int, device: str, base: int = 1000):
    """Um tensor de ruído por passo (bloco), compartilhado entre prompts e candidatas (números aleatórios comuns)."""
    g = torch.Generator(device=device).manual_seed(base + semente)
    return torch.rand((n_blocos, n, noise_size), generator=g, device=device) - 0.5


@torch.no_grad()
def pontuar_blocos(modelo, seq: torch.Tensor, blocos: list[int], ruido: torch.Tensor, autocast,
                   pedaco_dec: int = 1024, pedaco_n: int = 2000, extras: list[int] | None = None) -> dict:
    """Pontua os blocos `blocos` (índices de bloco na sequência) de `seq` (L,) em teacher forcing.

    ruido: (len(blocos), N, 64). h[b − 1] prevê o bloco b. Devolve arrays numpy (nb, K):
      logp_rb   log p̂_RB(token alvo)
      logp_freq log da fração de amostras cujo argmax acerta o token (piso 1/(2N))
      p_extra   (nb, K, E) probabilidade média (RB) de cada token em `extras`
      freq_extra (nb, K, E) fração de amostras cujo argmax é o token extra
    """
    cab, ae = modelo.generative_head, modelo.ae_model
    K = modelo.patch_size
    nb, N = len(blocos), ruido.shape[1]
    idx = torch.tensor(blocos, device=seq.device)
    alvo = seq.reshape(-1, K)[idx]                                              # (nb, K)
    with autocast:
        h = estados_ocultos(modelo, seq[None])[0][idx - 1]                      # (nb, H)
    ext = torch.tensor(extras or [], device=seq.device, dtype=torch.long)
    E = len(ext)
    lse = torch.full((nb, K), -float("inf"), device=seq.device)
    acertos = torch.zeros((nb, K), device=seq.device)
    soma_ext = torch.zeros((nb, K, E), device=seq.device)
    freq_ext = torch.zeros((nb, K, E), device=seq.device)
    for a in range(0, N, pedaco_n):
        b = min(N, a + pedaco_n)
        with autocast:
            z = amostrar_cabeca(cab, h, ruido[:, a:b])                          # (nb, n, D)
        n = b - a
        zf = z.reshape(nb * n, -1)
        alvo_rep = alvo[:, None, :].expand(nb, n, K).reshape(-1, K)            # (nb*n, K)
        lp_partes, am_partes, ex_partes = [], [], []
        for i in range(0, zf.shape[0], pedaco_dec):
            with autocast:
                logits = ae.decoder(latent_states=zf[i:i + pedaco_dec].unsqueeze(0))[0]   # (m*K, V)
            lf = logits.float()
            norm = torch.logsumexp(lf, dim=-1)                                  # (m*K,)
            t = alvo_rep[i:i + pedaco_dec].reshape(-1)
            lp_partes.append((lf.gather(1, t[:, None])[:, 0] - norm).reshape(-1, K))
            am_partes.append(lf.argmax(-1).reshape(-1, K))
            if E:
                ex_partes.append((lf[:, ext] - norm[:, None]).exp().reshape(-1, K, E))
            del logits, lf, norm
        lp = torch.cat(lp_partes).reshape(nb, n, K)
        am = torch.cat(am_partes).reshape(nb, n, K)
        lse = torch.logaddexp(lse, torch.logsumexp(lp, dim=1))
        acertos += (am == alvo[:, None, :]).float().sum(1)
        if E:
            soma_ext += torch.cat(ex_partes).reshape(nb, n, K, E).sum(1)
            freq_ext += (am[..., None] == ext).float().sum(1)
    logp_rb = lse - math.log(N)
    logp_freq = (acertos / N).clamp(min=1 / (2 * N)).log()
    return {"logp_rb": logp_rb.cpu().numpy(), "logp_freq": logp_freq.cpu().numpy(),
            "p_extra": (soma_ext / N).cpu().numpy(), "freq_extra": (freq_ext / N).cpu().numpy()}


# ----------------------------------------------------------------------------------------- estatística
def bootstrap_media(x, n: int = 10000, semente: int = 0) -> list:
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return [None, None]
    rng = np.random.default_rng(semente)
    m = x[rng.integers(0, len(x), size=(n, len(x)))].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def resumo_dif(d, n: int = 10000) -> dict:
    d = np.asarray(d, dtype=float)
    return {"media": float(d.mean()), "ic95": bootstrap_media(d, n), "frac_positivo": float((d > 0).mean()),
            "n": int(len(d))}


def exclui0(ic) -> bool:
    return ic[0] is not None and (ic[0] > 0 or ic[1] < 0)


def spearman(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])
