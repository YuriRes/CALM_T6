"""Entropias com correção de Miller-Madow e correlação total entre as K posições de um bloco (numpy, CPU)."""
from __future__ import annotations

import numpy as np


def entropia_mm(valores: np.ndarray) -> tuple[float, float]:
    """valores: (N,) inteiros ou (N, d) linhas. Devolve (H plug-in, H Miller-Madow) em nats."""
    if valores.ndim == 1:
        _, c = np.unique(valores, return_counts=True)
    else:
        _, c = np.unique(valores, axis=0, return_counts=True)
    n = c.sum()
    p = c / n
    h = float(-(p * np.log(p)).sum())
    return h, h + (len(c) - 1) / (2 * n)


def correlacao_total(blocos: np.ndarray) -> dict:
    """blocos: (N, K). TC = sum_k H(X_k) - H(X_1..K), plug-in e Miller-Madow."""
    marg = [entropia_mm(blocos[:, k]) for k in range(blocos.shape[1])]
    conj = entropia_mm(blocos)
    pares = [(i, j) for i in range(blocos.shape[1]) for j in range(i + 1, blocos.shape[1])]
    mi_pares = {f"{i}{j}": marg[i][1] + marg[j][1] - entropia_mm(blocos[:, [i, j]])[1] for i, j in pares}
    return {"tc_plugin": sum(m[0] for m in marg) - conj[0], "tc_mm": sum(m[1] for m in marg) - conj[1],
            "mi_pares_mm": mi_pares, "mi_pares_soma_mm": float(sum(mi_pares.values())),
            "h_marg_soma_mm": sum(m[1] for m in marg), "h_conj_mm": conj[1],
            "h_marg_mm": [m[1] for m in marg]}


def permutar_colunas(blocos: np.ndarray, rng) -> np.ndarray:
    """Cada posição permutada entre amostras: independência exata, mesmas marginais."""
    return np.stack([rng.permutation(blocos[:, k]) for k in range(blocos.shape[1])], axis=1)


def pmi_bloco(blocos: np.ndarray, y: np.ndarray, piso: float) -> float:
    """log p̂(y) - sum_k log p̂_k(y_k), com piso nas frequências."""
    pj = max(float((blocos == y).all(1).mean()), piso)
    pm = [max(float((blocos[:, k] == y[k]).mean()), piso) for k in range(blocos.shape[1])]
    return float(np.log(pj) - np.sum(np.log(pm)))
