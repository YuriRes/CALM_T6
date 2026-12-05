"""Estimativa do BrierLM sem verossimilhança, como em CALM.eval_brier (modeling_calm.py).

Para cada posição, a cabeça gera duas amostras independentes z1, z2; o autoencoder as
decodifica (argmax) em blocos de K tokens x1, x2. Com o bloco verdadeiro y, o estimador
não viesado do Brier para os n primeiros tokens do bloco é

    Ŝ_n = 1[x1_{1:n} = y_{1:n}] + 1[x2_{1:n} = y_{1:n}] − 1[x1_{1:n} = x2_{1:n}],

cuja esperança é 2·q(y) − Σ_x q(x)²  (Brier, 1950; maior é melhor).
BrierLM = 100 · (Brier-1 · Brier-2 · Brier-3 · Brier-4)^(1/4)  (o código devolve sem o
fator 100; o paper multiplica, issue #17).

Diferenças em relação ao caminho oficial, nenhuma muda a conta:
* só 2 amostras por posição (o oficial sorteia 8 e usa as 2 primeiras no Brier);
* a energy loss não é calculada;
* a decodificação é feita em pedaços (o oficial cria logits de 2 × 8188 × 128257 ≈ 4 GB).
"""

from __future__ import annotations

import numpy as np
import torch


@torch.no_grad()
def decodificar_argmax(autoencoder, z: torch.Tensor, pedaco: int = 512) -> torch.Tensor:
    """z: (N, latente) -> tokens (N, K). O decoder age bloco a bloco, então dividir é exato."""
    saidas = []
    for i in range(0, z.shape[0], pedaco):
        logits = autoencoder.decoder(latent_states=z[i:i + pedaco].unsqueeze(0))  # (1, c*K, V)
        saidas.append(logits.argmax(dim=-1).reshape(-1, autoencoder.patch_size))
    return torch.cat(saidas)


@torch.no_grad()
def estados_ocultos(modelo, input_ids: torch.Tensor) -> torch.Tensor:
    """h para cada bloco de K tokens, menos o último: (B, L/K − 1, H). Igual a EnergyTransformer.forward."""
    k = modelo.patch_size
    b, comprimento = input_ids.shape
    emb = modelo.transformer.embed_tokens(input_ids).reshape(b, comprimento // k, -1)[:, :-1, :]
    emb = modelo.embed_proj(emb)
    return modelo.transformer(inputs_embeds=emb)[0]


@torch.no_grad()
def brier_de_amostras(modelo, z: torch.Tensor, input_ids: torch.Tensor, max_n: int = 4,
                      pedaco: int = 512) -> torch.Tensor:
    """z: (2, B·(P−1), latente) amostras da cabeça; devolve Brier-1..max_n médios no lote."""
    k = modelo.patch_size
    if k < max_n:
        raise NotImplementedError("este atalho cobre K >= 4 (caso dos checkpoints públicos)")
    b = input_ids.shape[0]
    alvo = input_ids[:, k:].reshape(b, -1, k)
    x1 = decodificar_argmax(modelo.ae_model, z[0], pedaco).reshape(b, -1, k)
    x2 = decodificar_argmax(modelo.ae_model, z[1], pedaco).reshape(b, -1, k)
    acerto_1 = torch.cumprod((x1 == alvo).float(), dim=-1)
    acerto_2 = torch.cumprod((x2 == alvo).float(), dim=-1)
    colisao = torch.cumprod((x1 == x2).float(), dim=-1)
    return (acerto_1 + acerto_2 - colisao).mean(dim=(0, 1))[:max_n]


@torch.no_grad()
def brier_bloco(modelo, input_ids: torch.Tensor, cabeca=None, pedaco: int = 512) -> torch.Tensor:
    """Brier-1..4 de um bloco. `cabeca` permite trocar a cabeça geradora (experimentos E3/E4)."""
    h = estados_ocultos(modelo, input_ids)
    h = h.reshape(1, -1, h.shape[-1]).expand(2, -1, -1).contiguous()
    cabeca = cabeca if cabeca is not None else modelo.generative_head
    z = cabeca.sample(h)
    return brier_de_amostras(modelo, z, input_ids, pedaco=pedaco)


def brierlm(medias_brier: np.ndarray | torch.Tensor) -> float:
    """BrierLM (escala do paper, ×100) a partir das médias de Brier-1..4."""
    produto = float(np.prod(np.asarray(medias_brier, dtype=np.float64)))
    return 100.0 * max(produto, 0.0) ** 0.25


def bootstrap_brierlm(por_bloco: np.ndarray, n_reamostras: int = 5000, semente: int = 0) -> dict:
    """IC de 95% por bootstrap sobre os blocos de teste (incerteza do conjunto de teste finito).

    por_bloco: (n_blocos, 4) Brier-1..4 de cada bloco.
    """
    rng = np.random.default_rng(semente)
    n = por_bloco.shape[0]
    indices = rng.integers(0, n, size=(n_reamostras, n))
    medias = por_bloco[indices].mean(axis=1)                       # (n_reamostras, 4)
    valores = 100.0 * np.clip(np.prod(medias, axis=1), 0, None) ** 0.25
    return {
        "ic95": [float(np.percentile(valores, 2.5)), float(np.percentile(valores, 97.5))],
        "erro_padrao": float(valores.std(ddof=1)),
        "n_reamostras": n_reamostras,
    }
