"""Cache dos blocos de 4 tokens do WikiText-103 de TREINO (tokenizador do CALM), para a referência pareada.

Mesmo recorte de rodada1/C-quimeras-pmi/referencia_4gramas.py (documentos pelos títulos " = X = ", BOS, blocos
alinhados, bloco 0 descartado). Salva _saida_dados/blocos_treino.npy (n, 4) int32 e _saida_dados/anterior_treino.npy (n,)
int32 (último token antes de cada bloco). Lê o parquet do cache HF da rodada 1 (sem download).
Uso: CALM_T6/.venv/bin/python preparar_blocos.py
"""
import re, sys, time, glob
from pathlib import Path
import numpy as np
AQUI = Path(__file__).resolve().parent
ARQS = sorted(glob.glob(str(AQUI.parents[1] / "rodada1/C-quimeras-pmi/_saida_dados/**/train-0000*-of-00002.parquet"), recursive=True))
TITULO = re.compile(r"^ = [^=].* = $")
K = 4

def main():
    import pyarrow.parquet as pq
    from calm_t6.upstream import carregar_tokenizer
    t0 = time.time()
    tok = carregar_tokenizer("m")
    assert len(ARQS) == 2, ARQS
    docs, atual = [], []
    for arq in ARQS:
        for linha in pq.read_table(arq).column("text").to_pylist():
            if TITULO.match(linha.rstrip("\n")):
                if atual:
                    docs.append("".join(atual))
                atual = [linha]
            else:
                atual.append(linha)
    if atual:
        docs.append("".join(atual))
    print(len(docs), "documentos", flush=True)
    blocos, anteriores = [], []
    for i in range(0, len(docs), 2000):
        for ids in tok(docs[i:i + 2000])["input_ids"]:
            ids = np.asarray(ids[: len(ids) - len(ids) % K], dtype=np.int32)
            nb = len(ids) // K
            if nb < 2:
                continue
            b = ids.reshape(nb, K)
            blocos.append(b[1:]); anteriores.append(b[:-1, -1])
        print(f"  {min(i + 2000, len(docs))}/{len(docs)} ({time.time() - t0:.0f}s)", flush=True)
    np.save(AQUI / "_saida_dados/blocos_treino.npy", np.concatenate(blocos))
    np.save(AQUI / "_saida_dados/anterior_treino.npy", np.concatenate(anteriores))
    print("ok", len(np.concatenate(anteriores)), f"{time.time() - t0:.0f}s")

if __name__ == "__main__":
    main()
