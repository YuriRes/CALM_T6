"""bk_vazamento-cabeca-decoder-escala — σ̄²_post (média da variância posterior do encoder do AE) em 2.000 blocos do WikiText-103
train, EXATAMENTE como rodada5/r5_B-cabeca-vs-decoder/rodar.py:sigma2_medio_train (mesmos docs/blocos, semente 2026).
Roda no Linux (o parquet de train não vai para a Spark); grava sigma2_bar.json, lido por rodar_calm_bk.py. O AE é o mesmo
para M, L e XL. Uso: $PY sigma2_bar.py [--dispositivo cuda|cpu]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
from dados import documentos_teste, hash_texto, ler_paginas  # noqa: E402

PARQUET = (AQUI.parents[1] / "rodada2/H-sonda-cabeca/_saida_dados/hf/datasets--EleutherAI--wikitext_document_level/snapshots/"
           "647234772b9554e208af6c826f23b99e3cac88c8/wikitext-103-raw-v1/wikitext-103-raw-v1-train.parquet")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dispositivo", default="cpu")
    args = ap.parse_args()
    from calm_t6.upstream import carregar_calm, carregar_tokenizer, revisao_checkpoint
    from rodar_calm_bk import codificar
    dev = args.dispositivo
    tl = carregar_tokenizer("m")
    ae = carregar_calm("m", device=dev).ae_model
    paginas = ler_paginas(str(PARQUET))
    hteste = {hash_texto(t) for t in documentos_teste()}
    rng = np.random.default_rng(2026)
    X, nd = [], 0
    for p in paginas:
        if nd >= 400:
            break
        if hash_texto(p) in hteste:
            continue
        ids = tl(p)["input_ids"][:1024]
        if len(ids) < 64:
            continue
        ids = ids[: len(ids) - len(ids) % 4]
        arr = np.asarray(ids).reshape(-1, 4)[1:]
        X.append(arr[np.sort(rng.choice(len(arr), size=min(5, len(arr)), replace=False))])
        nd += 1
    _, ls = codificar(ae, np.concatenate(X), dev)
    s2 = (2 * ls).exp().mean(0)
    out = {"sigma2_bar": s2.cpu().tolist(), "n_blocos": int(sum(len(x) for x in X)), "media": float(s2.mean()),
           "fonte": "WikiText-103 train (EleutherAI/wikitext_document_level), 400 docs × 5 blocos, default_rng(2026) — igual ao r5_B",
           "autoencoder": revisao_checkpoint("autoencoder"), "dispositivo": dev}
    (AQUI / "sigma2_bar.json").write_text(json.dumps(out))
    print({k: v for k, v in out.items() if k != "sigma2_bar"})


if __name__ == "__main__":
    main()
