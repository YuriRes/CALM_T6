"""Posições holdout do r4_E-cobertura-escala-holdout (determinísticas, iguais nas duas máquinas).

Por documento d do WikiText-103 teste (1024 tokens Llama com BOS, múltiplo de 4): permutação default_rng(1 + d) dos blocos
1..nb−1, excluindo as posições da R3 (posicoes_wikitext(por_doc=32, semente=0)); as primeiras `por_doc` restantes.
`python3 posicoes_holdout.py --gravar` (python do CALM_T6) grava posicoes_holdout.json com o sha256 da lista.
`carregar_conferido(tok)` regenera e aborta se o hash não bater com o arquivo.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
ARQ = AQUI / "posicoes_holdout.json"
MAX_TOKENS, K, POR_DOC = 1024, 4, 10


def documentos_teste():
    from calm_t6.paths import WIKITEXT_TESTE
    return [json.loads(l)["text"] for l in WIKITEXT_TESTE.read_text(encoding="utf-8").splitlines()]


def gerar(tok, por_doc=POR_DOC):
    """-> itens [{doc, ids, posicoes}], lista canônica [[doc, j, b0, b1, b2, b3], ...], sha256."""
    itens, canon = [], []
    for d, texto in enumerate(documentos_teste()):
        ids = tok(texto)["input_ids"][:MAX_TOKENS]
        ids = ids[: len(ids) - len(ids) % K]
        nb = len(ids) // K
        if nb < 2:
            continue
        r3 = set(int(j) for j in np.random.default_rng(0 + d).permutation(np.arange(1, nb))[:32])
        perm = [int(j) for j in np.random.default_rng(1 + d).permutation(np.arange(1, nb)) if int(j) not in r3]
        js = sorted(perm[:por_doc])
        itens.append({"doc": d, "ids": ids, "posicoes": js})
        canon += [[d, j, *ids[4 * j:4 * j + 4]] for j in js]
    h = hashlib.sha256(json.dumps(canon, separators=(",", ":")).encode()).hexdigest()
    return itens, canon, h


def carregar_conferido(tok, max_posicoes=None):
    itens, canon, h = gerar(tok)
    esperado = json.loads(ARQ.read_text())["sha256"]
    if h != esperado:
        raise SystemExit(f"hash das posições não bate: {h} != {esperado}")
    return itens, h


if __name__ == "__main__":
    from calm_t6.upstream import carregar_tokenizer
    itens, canon, h = gerar(carregar_tokenizer("m"))
    if "--gravar" in sys.argv:
        ARQ.write_text(json.dumps({"sha256": h, "n": len(canon), "por_doc": POR_DOC, "semente": 1,
                                   "exclui": "posicoes_wikitext(por_doc=32, semente=0) da R3",
                                   "posicoes_doc_j_bloco": canon}, separators=(",", ":")))
    print(len(canon), "posições; sha256", h)
