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
