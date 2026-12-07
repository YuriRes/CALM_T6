"""Dados do H-sonda-cabeca: WikiText-103 train (formato documento), divisão por documento e exclusão do teste.

Fonte: EleutherAI/wikitext_document_level, config wikitext-103-raw-v1 (coluna 'page'), o mesmo formato do arquivo
oficial de teste external/calm/data/wikitext_document_level-test.json. Baixado com huggingface_hub (cache em
HF_HOME ou --cache-dir).
"""
from __future__ import annotations

import hashlib
import json
import re

import numpy as np

REPO = "EleutherAI/wikitext_document_level"
ARQ_TREINO = "wikitext-103-raw-v1/wikitext-103-raw-v1-train.parquet"
ARQ_TESTE = "wikitext-103-raw-v1/wikitext-103-raw-v1-test.parquet"


def baixar(arquivo: str, cache_dir: str | None = None) -> str:
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo_id=REPO, filename=arquivo, repo_type="dataset", cache_dir=cache_dir)


def ler_paginas(caminho: str) -> list[str]:
    import pyarrow.parquet as pq
    return pq.read_table(caminho, columns=["page"]).column("page").to_pylist()


def documentos_teste() -> list[str]:
    from calm_t6.paths import WIKITEXT_TESTE
    return [json.loads(l)["text"] for l in WIKITEXT_TESTE.read_text(encoding="utf-8").splitlines()]


def titulo(texto: str) -> str:
    for l in texto.split("\n"):
        m = re.fullmatch(r"\s*= (.+?) =\s*", l)
        if m:
            return m.group(1).strip().lower()
        if l.strip():
            break
    return ""


def hash_texto(texto: str) -> str:
    return hashlib.sha1(" ".join(texto.split()).encode("utf-8")).hexdigest()


def dividir(paginas: list[str], teste: list[str], n_aval: int, n_val: int, n_treino: int, semente: int = 0,
            tamanho_minimo_palavras: int = 450) -> dict:
    """Embaralha os documentos (semente) e divide por documento. Exclui título/texto do teste e docs curtos.

    tamanho_minimo_palavras: garante (com folga) ≥ 512 tokens Llama-3 por documento (~1,3 tok/palavra).
    """
    tit_teste = {titulo(t) for t in teste} - {""}
    hash_teste = {hash_texto(t) for t in teste}
    rng = np.random.default_rng(semente)
    ordem = rng.permutation(len(paginas))
    elegiveis, excluidos_teste, curtos = [], 0, 0
    for i in ordem:
        p = paginas[i]
        if titulo(p) in tit_teste or hash_texto(p) in hash_teste:
            excluidos_teste += 1
            continue
        if len(p.split()) < tamanho_minimo_palavras:
            curtos += 1
            continue
        elegiveis.append(int(i))
        if len(elegiveis) >= n_aval + n_val + n_treino:
            break
    aval = elegiveis[:n_aval]
    val = elegiveis[n_aval:n_aval + n_val]
    treino = elegiveis[n_aval + n_val:]
    return {"aval": aval, "val": val, "treino": treino,
            "excluidos_por_coincidir_com_teste": excluidos_teste, "descartados_curtos_vistos": curtos,
            "n_paginas": len(paginas), "n_titulos_teste": len(tit_teste)}


def checar_vazamento(paginas: list[str], divisao: dict, teste: list[str]) -> dict:
    a, v, t = set(divisao["aval"]), set(divisao["val"]), set(divisao["treino"])
    tit_teste = {titulo(x) for x in teste} - {""}
    hash_teste = {hash_texto(x) for x in teste}
    usados = a | v | t
    # duplicatas de texto entre partes (mesmo texto em índices diferentes)
    h = {i: hash_texto(paginas[i]) for i in usados}
    ha, hv, ht = {h[i] for i in a}, {h[i] for i in v}, {h[i] for i in t}
    return {"intersecao_indices": len(a & v) + len(a & t) + len(v & t),
            "intersecao_texto_aval_treino": len(ha & ht), "intersecao_texto_aval_val": len(ha & hv),
            "intersecao_texto_val_treino": len(hv & ht),
            "docs_com_titulo_do_teste": sum(titulo(paginas[i]) in tit_teste for i in usados),
            "docs_com_texto_do_teste": sum(h[i] in hash_teste for i in usados)}
