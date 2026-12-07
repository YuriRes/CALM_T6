"""Amostrador de posições compartilhado por C-quimeras-pmi e F-dispersao-vs-margem (cópia idêntica nas duas pastas).

Para cada um dos 62 documentos do WikiText-103 (teste): tokeniza com BOS, corta em 1024 tokens (múltiplo de 4),
e sorteia uma permutação fixa (semente 0 + índice do documento) dos blocos-alvo 1..nb-1. As primeiras `por_doc`
entradas da permutação são as posições. Assim as 5 primeiras (C) são um subconjunto das 16 primeiras (F).
Posição j = bloco-alvo j (tokens 4j..4j+3), previsto pelo estado oculto de índice j-1.
"""
from __future__ import annotations

import json

import numpy as np

MAX_TOKENS = 1024
K = 4


def documentos_teste():
    from calm_t6.paths import WIKITEXT_TESTE
    return [json.loads(l)["text"] for l in WIKITEXT_TESTE.read_text(encoding="utf-8").splitlines()]


def posicoes_wikitext(tokenizer, por_doc: int, max_tokens: int = MAX_TOKENS, semente: int = 0):
    """Lista de dicts {doc, ids (lista), posicoes (lista ordenada de j)}."""
    saida = []
    for d, texto in enumerate(documentos_teste()):
        ids = tokenizer(texto)["input_ids"][:max_tokens]
        ids = ids[: len(ids) - len(ids) % K]
        nb = len(ids) // K
        if nb < 2:
            continue
        perm = np.random.default_rng(semente + d).permutation(np.arange(1, nb))
        saida.append({"doc": d, "ids": ids, "posicoes": sorted(int(j) for j in perm[:por_doc])})
    return saida
