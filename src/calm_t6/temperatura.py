"""Temperatura do CALM com N grande: a regra oficial, em pedaços e com diagnóstico por passo.

A regra é a de `CALM.temperature_sampling` (external/calm/models/modeling_calm.py; algoritmo 2 do
paper): sorteia N vetores da cabeça geradora para o mesmo estado oculto, decodifica cada um num
bloco de K = 4 tokens e, para T = 1/n, escolhe entre os blocos que aparecem >= m vezes
(m = n, n−1, …, 1), com peso C(contagem, m). Se nenhum bloco chega a n, a regra cai para n menor;
com m = 1, é escolher uma amostra ao acaso, isto é, T = 1 (o "fallback").

Duas diferenças em relação ao código oficial, nenhuma muda a regra:
* as N amostras são sorteadas e decodificadas em pedaços (o oficial monta tudo de uma vez: com
  N = 20.000 e 4 continuações seriam 80.000 vetores e ≈ 80 GB de logits);
* devolve, por linha, o diagnóstico do passo (m usado, fallback, maior contagem, blocos distintos).

A cabeça usada é a oficial (`modelo.generative_head.sample`). Sortear em pedaços muda só a ordem em
que o gerador aleatório é consumido: a distribuição das amostras é a mesma.

Bishop §12.3.2 (temperatura), §14.1.3 (amostragem por rejeição); experimento E0.3 (custo e viés da
aproximação em lote).
"""

from __future__ import annotations

import math
import random
from collections import Counter

import torch

from .brier import decodificar_argmax


@torch.no_grad()
def sortear_blocos(modelo, h: torch.Tensor, n_amostras: int, pedaco_cabeca: int = 2500,
                   pedaco_decodificacao: int = 256) -> torch.Tensor:
    """h (B, H) -> blocos (B, N, K): N amostras da cabeça oficial por linha, decodificadas por argmax."""
    b, k = h.shape[0], modelo.patch_size
    partes = []
    for inicio in range(0, n_amostras, pedaco_cabeca):
        n = min(pedaco_cabeca, n_amostras - inicio)
        z = modelo.generative_head.sample(h.unsqueeze(1).repeat(1, n, 1))          # (B, n, latente)
        blocos = decodificar_argmax(modelo.ae_model, z.reshape(b * n, -1), pedaco_decodificacao)
        partes.append(blocos.reshape(b, n, k))
    return torch.cat(partes, dim=1)


def escolher_com_temperatura(blocos: list[tuple], inv_temp: int) -> tuple[tuple, dict]:
    """A regra do temperature_sampling oficial sobre uma lista de blocos. Devolve (bloco, diagnóstico)."""
    contagens = Counter(blocos)
    for m in range(inv_temp, 0, -1):
        candidatos = {x: c for x, c in contagens.items() if c >= m}
        if candidatos:
            pesos = [math.comb(c, m) for c in candidatos.values()]
            escolhido = random.choices(list(candidatos.keys()), weights=pesos, k=1)[0]
            break
    maior = max(contagens.values())
    return escolhido, {"m_usado": m, "fallback_total": inv_temp > 1 and m == 1, "maior_contagem": maior,
                       "fracao_bloco_mais_votado": maior / len(blocos), "blocos_distintos": len(contagens)}


@torch.no_grad()
def temperatura_em_lote(modelo, h: torch.Tensor, inv_temp: int, n_amostras: int, pedaco_cabeca: int = 2500,
                        pedaco_decodificacao: int = 256) -> tuple[torch.Tensor, list[dict]]:
    """h (B, H) -> (blocos escolhidos (B, K), diagnóstico por linha). inv_temp = n em T = 1/n.

    Com inv_temp = 1 usa uma única amostra por linha (T = 1), como o código oficial.
    """
    if inv_temp == 1:
        blocos = sortear_blocos(modelo, h, 1, pedaco_cabeca, pedaco_decodificacao)[:, 0]
        return blocos, [{} for _ in range(h.shape[0])]
    todos = sortear_blocos(modelo, h, n_amostras, pedaco_cabeca, pedaco_decodificacao).tolist()
    escolhidos, diagnostico = [], []
    for linha in todos:
        bloco, info = escolher_com_temperatura([tuple(x) for x in linha], inv_temp)
        escolhidos.append(bloco)
        diagnostico.append(info)
    return torch.tensor(escolhidos, dtype=torch.long, device=h.device), diagnostico
