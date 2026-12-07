"""Posições do r4_C-vazamento-reverso: 500 das 1959 do r3_C/r3_E, estratificadas pelo c4 do CALM-XL já salvo.

`python3 posicoes_c.py --gravar` (no Linux; lê _spark/calm-fila/r3_E-escala-cabeca-XL.json) grava posicoes_c.json.
`carregar_conferido(tok)` (Spark e 3050) regenera os ids com posicoes_wikitext(por_doc=32) e confere bloco a bloco + sha256.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
ARQ = AQUI / "posicoes_c.json"
ESTRATOS = (("aberta", 0.0, 1e-3, 300), ("intermediaria", 1e-3, 0.05, 100), ("topo", 0.05, 2.0, 100))


def _hash(canon):
    return hashlib.sha256(json.dumps(canon, separators=(",", ":")).encode()).hexdigest()


def gravar():
    f = AQUI.parents[2] / "_spark/calm-fila/r3_E-escala-cabeca-XL.json"
    x = json.load(open(f))["por_posicao"]
    rng = np.random.default_rng(0)
    canon = []
    for nome, lo, hi, n in ESTRATOS:
        cand = [l for l in x if lo <= l["c4"] < hi]
        esc = rng.choice(len(cand), size=min(n, len(cand)), replace=False)
        for i in sorted(esc):
            l = cand[i]
            canon.append([l["doc"], l["j"], nome, *l["bloco_verdadeiro"]])
    canon.sort(key=lambda r: (r[0], r[1]))
    ARQ.write_text(json.dumps({"sha256": _hash(canon), "n": len(canon), "estratos_c4_xl": ESTRATOS,
                               "fonte": "r3_E-escala-cabeca-XL.json (c4 do CALM-XL, N = 2000)",
                               "posicoes_doc_j_estrato_bloco": canon}, separators=(",", ":")))
    print(len(canon), _hash(canon))


def carregar_conferido(tok):
    """-> (itens [{doc, ids, posicoes, estratos}], sha256). Aborta se os blocos regenerados não baterem."""
    sys.path.insert(0, str(AQUI))
    from posicoes import posicoes_wikitext
    dado = json.loads(ARQ.read_text())
    canon = dado["posicoes_doc_j_estrato_bloco"]
    if _hash(canon) != dado["sha256"]:
        raise SystemExit("posicoes_c.json corrompido")
    docs = {it["doc"]: it["ids"] for it in posicoes_wikitext(tok, por_doc=32)}
    por_doc = {}
    for d, j, est, *blk in canon:
        if docs[d][4 * j:4 * j + 4] != blk:
            raise SystemExit(f"bloco regenerado não bate em doc {d} j {j}")
        por_doc.setdefault(d, []).append((j, est))
    itens = [{"doc": d, "ids": docs[d], "posicoes": [j for j, _ in v], "estratos": [e for _, e in v]}
             for d, v in sorted(por_doc.items())]
    return itens, dado["sha256"]


if __name__ == "__main__":
    if "--gravar" in sys.argv:
        gravar()
