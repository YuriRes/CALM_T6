"""C-quimeras-pmi — referência de dependência real entre as 4 posições do bloco (CPU, Linux; sem GPU).

WikiText-103 de treino (raw), documentos separados pelos títulos " = X = ", cada um com BOS, tokenizador do
CALM (Llama 3), blocos alinhados de 4 tokens. Gera `referencia.json` nesta pasta (lido por rodar.py na Spark):
  * TC_ref por posição de avaliação: classe = último token antes do bloco; 2000 blocos do treino que seguem esse
    token; correlação total com Miller-Madow; média de 5 sorteios. Só tokens com >= 2000 ocorrências.
  * TC_ref global: 2000 blocos quaisquer (50 sorteios).
  * PMI_ref do bloco verdadeiro com as contagens do treino inteiro (unigrama por posição do bloco).
Uso: CALM_T6/.venv/bin/python referencia_4gramas.py [--max-docs N]
"""
from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
from posicoes import K, posicoes_wikitext  # noqa: E402
from medidas import correlacao_total, permutar_colunas  # noqa: E402

DADOS = AQUI / "_saida_dados"
ARQS = ["wikitext-103-raw-v1/train-00000-of-00002.parquet", "wikitext-103-raw-v1/train-00001-of-00002.parquet"]
N_AMOSTRA = 2000
TITULO = re.compile(r"^ = [^=].* = $")


def documentos_treino(max_docs=None):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    docs, atual = [], []
    for arq in ARQS:
        caminho = hf_hub_download("Salesforce/wikitext", arq, repo_type="dataset", cache_dir=str(DADOS))
        for linha in pq.read_table(caminho).column("text").to_pylist():
            if TITULO.match(linha.rstrip("\n")):
                if atual:
                    docs.append("".join(atual))
                atual = [linha]
                if max_docs and len(docs) >= max_docs:
                    return docs
            else:
                atual.append(linha)
    if atual:
        docs.append("".join(atual))
    return docs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-docs", type=int, default=None)
    ap.add_argument("--saida", default=str(AQUI / "referencia.json"))
    args = ap.parse_args()
    t0 = time.time()
    from calm_t6.registro import metadados, salvar_json
    from calm_t6.upstream import carregar_tokenizer
    tok = carregar_tokenizer("m")
    docs = documentos_treino(args.max_docs)
    print(f"{len(docs)} documentos de treino ({time.time() - t0:.0f}s)", flush=True)
    blocos, anteriores = [], []
    lote = 2000
    for i in range(0, len(docs), lote):
        for ids in tok(docs[i:i + lote])["input_ids"]:
            ids = np.asarray(ids[: len(ids) - len(ids) % K], dtype=np.int64)
            nb = len(ids) // K
            if nb < 2:
                continue
            b = ids.reshape(nb, K)
            blocos.append(b[1:])                    # o bloco 0 contém o BOS
            anteriores.append(b[:-1, -1])           # último token antes de cada bloco
        print(f"  tokenizados {min(i + lote, len(docs))}/{len(docs)} ({time.time() - t0:.0f}s)", flush=True)
    B = np.concatenate(blocos)
    A = np.concatenate(anteriores)
    n = len(B)
    print(f"{n} blocos ({n * K} tokens) ({time.time() - t0:.0f}s)", flush=True)
    V = int(B.max()) + 2
    # contagens: unigrama por posição e bloco inteiro (hash de 64 bits; colisão ~ n^2/2^64, desprezível)
    uni = [np.bincount(B[:, k], minlength=V) for k in range(K)]
    chave = lambda b: ((b[..., 0].astype(np.uint64) * np.uint64(V) + b[..., 1].astype(np.uint64)) * np.uint64(V * V)
                       + b[..., 2].astype(np.uint64) * np.uint64(V) + b[..., 3].astype(np.uint64))
    chaves, contagens = np.unique(chave(B), return_counts=True)
    ordem = np.argsort(A, kind="stable")
    A_ord = A[ordem]
    rng = np.random.default_rng(0)

    # global
    tcs, exc, excp = [], [], []
    for _ in range(50):
        amostra = B[rng.choice(n, N_AMOSTRA, replace=False)]
        x, xp = correlacao_total(amostra), correlacao_total(permutar_colunas(amostra, rng))
        tcs.append(x["tc_mm"])
        exc.append(x["tc_mm"] - xp["tc_mm"])
        excp.append(x["mi_pares_soma_mm"] - xp["mi_pares_soma_mm"])
    glob = {"tc_mm_media": float(np.mean(tcs)), "tc_mm_dp": float(np.std(tcs, ddof=1)),
            "excesso_tc_mm_media": float(np.mean(exc)), "excesso_tc_mm_dp": float(np.std(exc, ddof=1)),
            "excesso_mi_pares_mm_media": float(np.mean(excp)), "excesso_mi_pares_mm_dp": float(np.std(excp, ddof=1))}
    print("TC global (N=2000):", glob, flush=True)

    cache_tc = {}
    def tc_classe(prev):
        if prev in cache_tc:
            return cache_tc[prev]
        ini, fim = np.searchsorted(A_ord, prev, "left"), np.searchsorted(A_ord, prev, "right")
        cnt = int(fim - ini)
        if cnt < N_AMOSTRA:
            cache_tc[prev] = (cnt, None, None)
        else:
            idx = ordem[ini:fim]
            r = []
            for _ in range(5):
                amostra = B[rng.choice(idx, N_AMOSTRA, replace=False)]
                x = correlacao_total(amostra)
                xp = correlacao_total(permutar_colunas(amostra, rng))
                x["tc_perm_mm"] = xp["tc_mm"]
                x["excesso_tc_mm"] = x["tc_mm"] - x["tc_perm_mm"]
                x["mi_pares_soma_mm"] = x["mi_pares_soma_mm"]
                x["excesso_mi_pares_mm"] = x["mi_pares_soma_mm"] - xp["mi_pares_soma_mm"]
                r.append(x)
            cache_tc[prev] = (cnt, float(np.mean([x["tc_mm"] for x in r])),
                              {c: float(np.mean([x[c] for x in r]))
                               for c in ("h_marg_soma_mm", "h_conj_mm", "tc_perm_mm", "excesso_tc_mm",
                                        "mi_pares_soma_mm", "excesso_mi_pares_mm")})
        return cache_tc[prev]

    pos = posicoes_wikitext(tok, por_doc=5)
    linhas = []
    for item in pos:
        ids = np.asarray(item["ids"])
        for j in item["posicoes"]:
            y = ids[4 * j: 4 * j + 4]
            prev = int(ids[4 * j - 1])
            cnt, tc, ent = tc_classe(prev)
            kk = chave(y[None])[0]
            i = np.searchsorted(chaves, kk)
            cy = int(contagens[i]) if i < len(chaves) and chaves[i] == kk else 0
            pmi = (float(np.log(cy / n) - sum(np.log(uni[k][y[k]] / n) for k in range(K)))
                   if cy > 0 and all(uni[k][y[k]] > 0 for k in range(K)) else None)
            linhas.append({"doc": item["doc"], "j": j, "bloco": y.tolist(), "token_anterior": prev,
                           "ocorrencias_classe": cnt, "tc_ref_mm": tc, "entropias_ref": ent,
                           "contagem_bloco_treino": cy, "pmi_ref": pmi})
    cobertos = [l for l in linhas if l["tc_ref_mm"] is not None]
    vistos = [l for l in linhas if l["pmi_ref"] is not None]
    resumo = {"posicoes": len(linhas), "posicoes_com_tc_ref": len(cobertos),
              "tc_ref_mm_media": float(np.mean([l["tc_ref_mm"] for l in cobertos])) if cobertos else None,
              "excesso_tc_ref_mm_media": (float(np.mean([l["entropias_ref"]["excesso_tc_mm"] for l in cobertos]))
                                          if cobertos else None),
              "excesso_mi_pares_ref_mm_media": (float(np.mean([l["entropias_ref"]["excesso_mi_pares_mm"] for l in cobertos]))
                                                if cobertos else None),
              "posicoes_bloco_visto_no_treino": len(vistos),
              "pmi_ref_media": float(np.mean([l["pmi_ref"] for l in vistos])) if vistos else None,
              "pmi_ref_mediana": float(np.median([l["pmi_ref"] for l in vistos])) if vistos else None,
              "tc_global": glob}
    print(resumo, flush=True)
    salvar_json(Path(args.saida), {
        "meta": metadados("C-quimeras-pmi: referência de 4-gramas do WikiText-103 de treino",
                          segundos_total=time.time() - t0),
        "config": {"fonte": "Salesforce/wikitext wikitext-103-raw-v1 train (parquet)", "arquivos": ARQS,
                   "max_docs": args.max_docs, "documentos": len(docs), "blocos": n, "n_amostra": N_AMOSTRA,
                   "classe_contexto": "último token antes do bloco", "sorteios_por_classe": 5,
                   "sorteios_global": 50, "estimador": "correlação total com Miller-Madow em cada entropia; excesso = TC - TC das mesmas amostras com colunas permutadas",
                   "posicoes": "posicoes.posicoes_wikitext(por_doc=5), compartilhado com F-dispersao-vs-margem"},
        "resumo": resumo, "por_posicao": linhas})
    print("salvo em", args.saida, f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
