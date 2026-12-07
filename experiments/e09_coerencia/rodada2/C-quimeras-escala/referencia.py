"""C-quimeras-escala — referências de texto real (CPU, Linux; roda ANTES da GPU). Gera:

* referencia.json: para as posições `posicoes_wikitext(por_doc=8)` (CALM, Llama 3), classe = último token antes
  do bloco (≥ 2000 ocorrências no WikiText-103 treino), excesso de MI por pares e de TC (Miller-Madow, sobre o
  permutado) em amostras de N = 2000 E de N = 500 blocos reais da classe (3 sorteios cada) → referência pareada em
  N para o CALM nas duas guardas. Usa o cache de blocos de rodada2/B-ruido-z-mi/_saida_dados (mesmo recorte do r1).
* referencia_gpt2.json: controle discreto. Para as posições do GPT-2 (tokenizador GPT-2, mesmo desenho do
  rodada1/C-quimeras-pmi/_validacao_interp/gpt2_controle.py: EOS + texto, 1024 tokens, permutação semente = doc,
  por_doc = 3), o contexto (últimos 128 tokens) e a referência pela classe do token anterior (treino tokenizado
  com GPT-2; primeiros 12.000 documentos), N = 2000 e N = 500.
Uso: CALM_T6/.venv/bin/python referencia.py
"""
from __future__ import annotations

import glob
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
from medidas import correlacao_total, permutar_colunas  # noqa: E402
from posicoes import K, posicoes_wikitext  # noqa: E402

CACHE = AQUI.parent / "B-ruido-z-mi/_saida_dados"
PARQUET = sorted(glob.glob(str(AQUI.parents[1] / "rodada1/C-quimeras-pmi/_saida_dados/**/train-0000*-of-00002.parquet"), recursive=True))
NS = (2000, 500)
SORTEIOS = 3
POR_DOC, POR_DOC_GPT2, CTX_GPT2, DOCS_GPT2 = 8, 3, 128, 12000


def medir_classe(B, idx, rng):
    out = {}
    if len(idx) < NS[0]:
        return None
    for n in NS:
        r = []
        for _ in range(SORTEIOS):
            s = np.asarray(B[np.sort(rng.choice(idx, n, replace=False))], dtype=np.int64)
            x, xp = correlacao_total(s), correlacao_total(permutar_colunas(s, rng))
            r.append((x["mi_pares_soma_mm"] - xp["mi_pares_soma_mm"], x["tc_mm"] - xp["tc_mm"], x["h_marg_soma_mm"], x["tc_mm"]))
        m = np.mean(r, 0)
        out[f"n{n}"] = {"excesso_mi_pares_mm": float(m[0]), "excesso_tc_mm": float(m[1]), "h_marg_soma_mm": float(m[2]), "tc_mm": float(m[3])}
    return out


def main():
    t0 = time.time()
    from calm_t6.registro import metadados, salvar_json
    from calm_t6.upstream import carregar_tokenizer
    rng = np.random.default_rng(0)
    # ---------------- CALM
    tok = carregar_tokenizer("m")
    B = np.load(CACHE / "blocos_treino.npy", mmap_mode="r")
    A = np.load(CACHE / "anterior_treino.npy")
    ordem = np.argsort(A, kind="stable")
    Ao = A[ordem]
    cache, linhas = {}, []
    for item in posicoes_wikitext(tok, por_doc=POR_DOC):
        ids = np.asarray(item["ids"])
        for j in item["posicoes"]:
            prev = int(ids[4 * j - 1])
            if prev not in cache:
                ini, fim = np.searchsorted(Ao, prev, "left"), np.searchsorted(Ao, prev, "right")
                cache[prev] = (int(fim - ini), medir_classe(B, ordem[ini:fim], rng))
            cnt, ent = cache[prev]
            linhas.append({"doc": item["doc"], "j": j, "token_anterior": prev, "ocorrencias_classe": cnt, "ref": ent})
    cob = [l for l in linhas if l["ref"]]
    print(f"CALM: {len(linhas)} posições, {len(cob)} com referência ({time.time() - t0:.0f}s)", flush=True)
    salvar_json(AQUI / "referencia.json", {
        "meta": metadados("r2 C-quimeras-escala: referência de 4-gramas (WikiText-103 treino), N = 2000 e 500", segundos_total=time.time() - t0),
        "config": {"posicoes": f"posicoes_wikitext(por_doc={POR_DOC})", "ns": NS, "sorteios": SORTEIOS,
                   "classe": "último token antes do bloco, ≥ 2000 ocorrências", "cache_blocos": str(CACHE)},
        "resumo": {"posicoes": len(linhas), "com_referencia": len(cob),
                   "exc_mi_n2000_media": float(np.mean([l["ref"]["n2000"]["excesso_mi_pares_mm"] for l in cob])),
                   "exc_mi_n500_media": float(np.mean([l["ref"]["n500"]["excesso_mi_pares_mm"] for l in cob]))},
        "por_posicao": linhas})
    # ---------------- GPT-2
    import pyarrow.parquet as pq
    from transformers import GPT2TokenizerFast
    from calm_t6.paths import WIKITEXT_TESTE
    tg = GPT2TokenizerFast.from_pretrained("gpt2")
    eos = tg.eos_token_id
    TIT = re.compile(r"^ = [^=].* = $")
    docs, atual = [], []
    for a in PARQUET:
        for l in pq.read_table(a).column("text").to_pylist():
            if TIT.match(l.rstrip("\n")):
                if atual:
                    docs.append("".join(atual))
                atual = [l]
            else:
                atual.append(l)
            if len(docs) >= DOCS_GPT2:
                break
        if len(docs) >= DOCS_GPT2:
            break
    Bs, As = [], []
    for i in range(0, len(docs), 1000):
        for ids in tg(docs[i:i + 1000])["input_ids"]:
            ids = np.asarray([eos] + ids, dtype=np.int64)
            ids = ids[: len(ids) - len(ids) % K]
            nb = len(ids) // K
            if nb < 2:
                continue
            b = ids.reshape(nb, K)
            Bs.append(b[1:]); As.append(b[:-1, -1])
    Bg, Ag = np.concatenate(Bs), np.concatenate(As)
    og = np.argsort(Ag, kind="stable"); Ago = Ag[og]
    print(f"GPT-2: {len(docs)} docs de treino, {len(Bg)} blocos ({time.time() - t0:.0f}s)", flush=True)
    teste = [json.loads(l)["text"] for l in WIKITEXT_TESTE.read_text(encoding="utf-8").splitlines()]
    lg, cg = [], {}
    for d, texto in enumerate(teste):
        ids = [eos] + tg(texto)["input_ids"][:1023]
        ids = ids[: len(ids) - len(ids) % K]
        nb = len(ids) // K
        if nb < 2:
            continue
        perm = np.random.default_rng(d).permutation(np.arange(1, nb))
        for j in sorted(int(x) for x in perm[:POR_DOC_GPT2]):
            prev = int(ids[4 * j - 1])
            if prev not in cg:
                ini, fim = np.searchsorted(Ago, prev, "left"), np.searchsorted(Ago, prev, "right")
                cg[prev] = medir_classe(Bg, og[ini:fim], rng)
            if cg[prev] is None:
                continue
            lg.append({"doc": d, "j": j, "token_anterior": prev, "ctx": ids[max(0, 4 * j - CTX_GPT2):4 * j], "ref": cg[prev]})
    print(f"GPT-2: {len(lg)} posições com referência ({time.time() - t0:.0f}s)", flush=True)
    salvar_json(AQUI / "referencia_gpt2.json", {
        "meta": metadados("r2 C-quimeras-escala: controle GPT-2 — contextos e referência (tokenizador GPT-2)", segundos_total=time.time() - t0),
        "config": {"por_doc": POR_DOC_GPT2, "ctx": CTX_GPT2, "docs_treino": len(docs), "ns": NS, "sorteios": SORTEIOS,
                   "desenho": "igual a rodada1/C-quimeras-pmi/_validacao_interp/gpt2_controle.py"},
        "por_posicao": lg})
    print("ok", f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
