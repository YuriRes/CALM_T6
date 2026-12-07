"""Posições NOVAS do backlog (cópia idêntica em bk_vazamento-cabeca-decoder-escala e bk_cobertura-escala-3000).

Gera, de uma vez e de forma determinística, os DOIS conjuntos disjuntos:
  vaz: pool de 850 posições com cauda reprodutível (amostrador_lm.preparar_cauda), para o bk_vazamento (as "abertas" são
       escolhidas depois pelo c4 do CALM-XL com N=2000, mesma regra do r4_C: c4 < 1e-3; as 600 primeiras abertas).
  cob: 3000 posições (sem exigência de cauda), para o bk_cobertura.
Documentos: WikiText-103 TESTE (doc = d, 0..61; calm_t6.paths.WIKITEXT_TESTE) + VALIDAÇÃO (doc = 1000 + d;
wikitext_document_level-validation.json nesta pasta, EleutherAI/wikitext_document_level rev 6472347, coluna page).
Por documento: ids = tok(texto)[:1024], múltiplo de 4 (igual ao r4); candidatos = blocos 1..nb−1 MENOS (só no teste) as
posições da R3 (permutação default_rng(0 + d)[:32], que contém posicoes_c e as 60 do r5_B) e as 610 do holdout r4_E
(posicoes_holdout.json, conferido por interseção). Permutação default_rng(20261207 + doc) dos candidatos; percorrendo-a,
as primeiras com cauda válida vão para o vaz até a cota do documento; as demais vão para o cob até o cap do documento.
Cotas: vaz = ceil(850 / nº de docs) por doc, cob começa em 25 por doc e sobe em rodízio se não chegar a 3000; os totais
são cortados para 850 / 3000 tirando do documento com mais itens (ordem determinística).
Grava posicoes_bk_vaz.json e posicoes_bk_cob.json (cada um com sha256 da lista canônica [doc, j, b0..b3]).
`carregar(tok, qual)` lê o JSON, confere o sha256 e confere bloco a bloco contra a tokenização regenerada.
Uso: $PY posicoes_bk.py --gravar   (CPU; só tokenizador)
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
MAX_TOKENS, K = 1024, 4
N_VAZ, N_COB, CAP_COB = 850, 3000, 25
VAL = AQUI / "wikitext_document_level-validation.json"
HOLDOUT = AQUI.parents[1] / "rodada4/r4_E-cobertura-escala-holdout/posicoes_holdout.json"
POSC = AQUI.parents[1] / "rodada4/r4_C-vazamento-reverso/posicoes_c.json"


def _hash(canon):
    return hashlib.sha256(json.dumps(canon, separators=(",", ":")).encode()).hexdigest()


def documentos():
    """-> lista de (doc, fonte, texto)."""
    from calm_t6.paths import WIKITEXT_TESTE
    t = [json.loads(l)["text"] for l in WIKITEXT_TESTE.read_text(encoding="utf-8").splitlines()]
    v = [json.loads(l)["text"] for l in VAL.read_text(encoding="utf-8").splitlines()]
    return [(d, "teste", x) for d, x in enumerate(t)] + [(1000 + d, "validacao", x) for d, x in enumerate(v)]


def ids_docs(tok):
    out = {}
    for d, fonte, texto in documentos():
        ids = tok(texto)["input_ids"][:MAX_TOKENS]
        out[d] = (fonte, ids[: len(ids) - len(ids) % K])
    return out


def gerar(tok):
    sys.path.insert(0, str(AQUI))
    from amostrador_lm import preparar_cauda
    docs = ids_docs(tok)
    hold = {(r[0], r[1]) for r in json.loads(HOLDOUT.read_text())["posicoes_doc_j_bloco"]}
    posc = {(r[0], r[1]) for r in json.loads(POSC.read_text())["posicoes_doc_j_estrato_bloco"]}
    perms, excl = {}, set()
    for d, (fonte, ids) in docs.items():
        nb = len(ids) // K
        if nb < 2:
            continue
        ex = set()
        if fonte == "teste":
            ex |= {int(j) for j in np.random.default_rng(0 + d).permutation(np.arange(1, nb))[:32]}
            ex |= {j for (dd, j) in hold if dd == d}
        excl |= {(d, j) for j in ex}
        perms[d] = [int(j) for j in np.random.default_rng(20261207 + d).permutation(np.arange(1, nb)) if int(j) not in ex]
    ndocs = len(perms)
    cota_vaz = math.ceil(N_VAZ / ndocs)
    vaz, resto = {}, {}
    for d, perm in perms.items():
        ids = docs[d][1]
        dec = lambda k, ids=ids: tok.decode(ids[:k], skip_special_tokens=True, clean_up_tokenization_spaces=False)
        v, r = [], []
        for j in perm:
            if len(v) < cota_vaz and preparar_cauda(tok, ids[:4 * j], dec)[0] is not None:
                v.append(j)
            else:
                r.append(j)
        vaz[d], resto[d] = v, r
    cap = CAP_COB
    while sum(min(len(r), cap) for r in resto.values()) < N_COB and cap < 1000:
        cap += 1
    cob = {d: r[:cap] for d, r in resto.items()}

    def cortar(sel, n):
        while sum(len(v) for v in sel.values()) > n:
            dmax = max(sorted(sel), key=lambda d: len(sel[d]))
            sel[dmax].pop()          # tira o último da permutação (os primeiros ficam)
        return sel
    vaz, cob = cortar(vaz, N_VAZ), cortar(cob, N_COB)
    out = {}
    for nome, sel in (("vaz", vaz), ("cob", cob)):
        canon = sorted([[d, j, *docs[d][1][4 * j:4 * j + 4]] for d, js in sel.items() for j in js], key=lambda r: (r[0], r[1]))
        out[nome] = canon
    a = {(r[0], r[1]) for r in out["vaz"]}
    b = {(r[0], r[1]) for r in out["cob"]}
    conf = {"vaz_inter_cob": len(a & b), "vaz_inter_holdout": len(a & hold), "cob_inter_holdout": len(b & hold),
            "vaz_inter_posicoes_c": len(a & posc), "cob_inter_posicoes_c": len(b & posc),
            "vaz_inter_R3": len(a & excl), "cob_inter_R3_ou_holdout": len(b & excl),
            "docs": ndocs, "cota_vaz": cota_vaz, "cap_cob": cap,
            "sha256_holdout": json.loads(HOLDOUT.read_text())["sha256"], "sha256_posicoes_c": json.loads(POSC.read_text())["sha256"]}
    return out, conf


def gravar(tok):
    out, conf = gerar(tok)
    for nome, canon in out.items():
        docs = sorted({r[0] for r in canon})
        (AQUI / f"posicoes_bk_{nome}.json").write_text(json.dumps({
            "sha256": _hash(canon), "n": len(canon), "documentos": len(docs),
            "docs_teste": sum(d < 1000 for d in docs), "docs_validacao": sum(d >= 1000 for d in docs),
            "conferencia_disjuncao": conf, "regra": __doc__.strip().splitlines()[0],
            "posicoes_doc_j_bloco": canon}, separators=(",", ":")))
        print(nome, len(canon), "posições em", len(docs), "docs; sha256", _hash(canon))
    print(json.dumps(conf))


def carregar(tok, qual, max_posicoes=None):
    """-> (itens [{doc, fonte, ids, posicoes}], sha256). Confere sha256 e blocos regenerados."""
    dado = json.loads((AQUI / f"posicoes_bk_{qual}.json").read_text())
    canon = dado["posicoes_doc_j_bloco"]
    if _hash(canon) != dado["sha256"]:
        raise SystemExit(f"posicoes_bk_{qual}.json corrompido")
    docs = ids_docs(tok)
    por_doc = {}
    for d, j, *blk in canon:
        if docs[d][1][4 * j:4 * j + 4] != blk:
            raise SystemExit(f"bloco regenerado não bate em doc {d} j {j}")
        por_doc.setdefault(d, []).append(j)
    itens = [{"doc": d, "fonte": docs[d][0], "ids": docs[d][1], "posicoes": js} for d, js in sorted(por_doc.items())]
    return itens, dado["sha256"]


if __name__ == "__main__":
    from calm_t6.upstream import carregar_tokenizer
    if "--gravar" in sys.argv:
        gravar(carregar_tokenizer("m"))
