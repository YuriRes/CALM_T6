"""Regras de pontuação (orientação de perda: MENOR é melhor).

Energy score (Gneiting & Raftery, 2007):

    ES_β(P, y) = E ||X − y||^β − ½ E ||X − X'||^β,    X, X' ~ P independentes.

* Para 0 < β < 2 a regra é *estritamente própria*: o valor esperado (sob y ~ Q) só é mínimo
  quando P = Q. Treinar com ela ensina a distribuição inteira, não só a média.
* Para β = 2 deixa de ser estritamente própria:
      E||X − y||² − ½E||X − X'||² = ||E[X] − y||²,
  ou seja, só a média de P importa (é a perda quadrática disfarçada; Bishop §4.2).

O CALM usa β = 1 e a forma 2·ES (external/calm/models/modeling_energy.py:
`loss = 2·dist(x, y) − dist(x, x')`), que tem o mesmo minimizador.
"""

import torch


def _distancia(a: torch.Tensor, b: torch.Tensor, beta: float, eps: float = 1e-12) -> torch.Tensor:
    # eps evita gradiente infinito de ||·||^β em zero quando β < 1 (viés desprezível)
    return ((a - b).pow(2).sum(-1) + eps).pow(beta / 2)


def energy_score(amostras: torch.Tensor, alvo: torch.Tensor, beta: float = 1.0) -> torch.Tensor:
    """Estimador não viesado do energy score para cada exemplo.

    amostras: (n, B, d) amostras do modelo, n >= 2.
    alvo:     (B, d) uma observação, ou (m, B, d) várias amostras do alvo.
    Retorna:  (B,)
    """
    n = amostras.shape[0]
    if n < 2:
        raise ValueError("o energy score precisa de pelo menos 2 amostras do modelo")
    if alvo.dim() == amostras.dim() - 1:
        alvo = alvo.unsqueeze(0)
    termo_alvo = _distancia(amostras.unsqueeze(1), alvo.unsqueeze(0), beta).mean(dim=(0, 1))
    i, j = torch.triu_indices(n, n, offset=1)
    termo_diversidade = _distancia(amostras[i], amostras[j], beta).mean(dim=0)
    return termo_alvo - 0.5 * termo_diversidade
