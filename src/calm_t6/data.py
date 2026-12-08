"""Dados de avaliação, preparados exatamente como em external/calm/train/train_calm.py.

Protocolo oficial (train/eval_energy.sh): os 62 documentos do WikiText-103 (teste) são
tokenizados (cada documento ganha um <|begin_of_text|>), concatenados e cortados em blocos
de `block_size` tokens; a sobra do final é descartada. O padrão do script é 8192.

Atenção: o BrierLM muda ~30% se o block_size mudar (issue #20), porque o modelo passa a
ter menos contexto. Para comparar números, use sempre o mesmo block_size.
"""

from __future__ import annotations

from itertools import chain
from pathlib import Path

import numpy as np
import torch

from .paths import CACHE_DADOS, WIKITEXT_TESTE


def blocos_wikitext(tokenizer, block_size: int = 8192, caminho: Path = WIKITEXT_TESTE) -> torch.Tensor:
    """Devolve um tensor (n_blocos, block_size) de ids de token."""
    from datasets import load_dataset

    bruto = load_dataset("json", data_files={"validation": str(caminho)}, cache_dir=str(CACHE_DADOS))["validation"]
    tokenizado = bruto.map(lambda ex: tokenizer(ex["text"]), batched=True, remove_columns=["text"],
                           desc="tokenizando")

    def agrupar(exemplos):  # igual a group_texts() do script oficial
        concatenado = {k: list(chain(*exemplos[k])) for k in exemplos.keys()}
        total = (len(concatenado["input_ids"]) // block_size) * block_size
        return {k: [t[i:i + block_size] for i in range(0, total, block_size)] for k, t in concatenado.items()}

    blocos = tokenizado.map(agrupar, batched=True, desc=f"blocos de {block_size}")
    return torch.tensor(blocos["input_ids"], dtype=torch.long)


# WikiText-103 (raw, por documento), a mesma fonte do arquivo de teste do código oficial. Usado para
# TREINAR partes pequenas (E13). Licença CC BY-SA 3.0.
WIKITEXT_TREINO = {
    "repositorio": "EleutherAI/wikitext_document_level",
    "revisao": "647234772b9554e208af6c826f23b99e3cac88c8",
    "arquivos": {"treino": "wikitext-103-raw-v1/wikitext-103-raw-v1-train.parquet",
                 "validacao": "wikitext-103-raw-v1/wikitext-103-raw-v1-validation.parquet"},
}


def tokens_wikitext_treino(tokenizer) -> tuple[np.ndarray, np.ndarray]:
    """(treino, validação): todos os documentos tokenizados (um <|begin_of_text|> cada) e concatenados.

    Na primeira chamada baixa os parquets e tokeniza (alguns minutos); depois lê o cache .npy
    em data/cache/ (fora do git) com mmap.
    """
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    saida = []
    for nome, arquivo in WIKITEXT_TREINO["arquivos"].items():
        cache = CACHE_DADOS / f"wikitext103_{nome}_llama3.npy"
        if not cache.exists():
            caminho = hf_hub_download(WIKITEXT_TREINO["repositorio"], arquivo, repo_type="dataset",
                                      revision=WIKITEXT_TREINO["revisao"], cache_dir=str(CACHE_DADOS))
            textos = pq.read_table(caminho, columns=["page"]).column("page").to_pylist()
            partes = []
            for i in range(0, len(textos), 500):
                partes += [np.asarray(ids, dtype=np.uint32) for ids in tokenizer(textos[i:i + 500]).input_ids]
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache, np.concatenate(partes))
        saida.append(np.load(cache, mmap_mode="r"))
    return saida[0], saida[1]
