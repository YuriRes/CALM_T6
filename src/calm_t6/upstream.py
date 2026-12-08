"""Carrega os modelos do código oficial (external/calm) em qualquer máquina.

O script oficial (train/train_calm.py) fixa `attn_implementation="flash_attention_2"` e
espera Linux + 8 GPUs. Aqui usamos as MESMAS classes (EnergyTransformer, Autoencoder) com
atenção "sdpa" (PyTorch puro, roda em Windows e CPU) e corrigimos o `ae_path`, que nos
checkpoints públicos aponta para um caminho do servidor dos autores (issue #20).
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

from .paths import CHECKPOINTS, UPSTREAM

PASTAS = {"autoencoder": "CALM-Autoencoder", "m": "CALM-M", "l": "CALM-L", "xl": "CALM-XL",
          "juiz": "Qwen2.5-0.5B", "pythia": "pythia-410m"}


def caminho_checkpoint(nome: str) -> Path:
    """Aceita um nome curto (m, l, xl, autoencoder) ou um caminho."""
    caminho = Path(nome)
    if caminho.exists():
        return caminho
    pasta = CHECKPOINTS / PASTAS.get(nome.lower(), nome)
    if not pasta.exists():
        raise FileNotFoundError(f"{pasta} não existe. Rode: python scripts/baixar_checkpoints.py {nome}")
    return pasta


def revisao_checkpoint(nome: str) -> str | None:
    """Commit do Hugging Face do checkpoint baixado (gravado pelo huggingface_hub ao baixar)."""
    try:
        pasta = caminho_checkpoint(nome)
    except FileNotFoundError:
        return None
    meta = pasta / ".cache" / "huggingface" / "download" / "config.json.metadata"
    return meta.read_text().splitlines()[0].strip() if meta.exists() else None


def garantir_upstream() -> None:
    if not (UPSTREAM / "models" / "modeling_energy.py").exists():
        raise FileNotFoundError("external/calm está vazio. Rode: git submodule update --init")
    if str(UPSTREAM) not in sys.path:
        sys.path.insert(0, str(UPSTREAM))


def carregar_tokenizer(modelo: str = "m"):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(str(caminho_checkpoint(modelo)))


def carregar_calm(modelo: str = "m", autoencoder: str = "autoencoder", device: str | None = None,
                  dtype: torch.dtype = torch.float32, attn: str = "sdpa"):
    """Devolve o EnergyTransformer oficial em modo de avaliação."""
    garantir_upstream()
    from models.configuration_calm import CALMConfig
    from models.modeling_energy import EnergyTransformer

    pasta_modelo = caminho_checkpoint(modelo)
    config = CALMConfig.from_pretrained(str(pasta_modelo))
    config.ae_path = str(caminho_checkpoint(autoencoder))
    modelo_calm, info = EnergyTransformer.from_pretrained(
        str(pasta_modelo), config=config, attn_implementation=attn, torch_dtype=dtype,
        output_loading_info=True,
    )
    problemas = {k: v for k, v in info.items() if v}
    if problemas:
        raise RuntimeError(f"Os pesos do checkpoint não casaram com a arquitetura: {problemas}")
    _reamarrar_lm_head(modelo_calm.ae_model)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    return modelo_calm.to(device).eval()


def _reamarrar_lm_head(ae) -> None:
    """No autoencoder, a matriz de saída do decoder É o embedding do encoder (pesos amarrados).

    O from_pretrained do CALM inteiro carrega as duas chaves do checkpoint em tensores separados.
    Os valores continuam iguais, mas a cópia ocupa 65,7M parâmetros a mais (até 263 MB de GPU) e
    infla a contagem do autoencoder de 75,8M para 141,5M. Aqui a cópia é descartada.
    """
    embedding = ae.encoder.embed_tokens.weight
    if ae.decoder.lm_head_weight is embedding:
        return
    if not torch.equal(ae.decoder.lm_head_weight, embedding):
        raise RuntimeError("lm_head do decoder difere do embedding do encoder: checkpoint inesperado")
    ae.decoder.lm_head_weight = embedding


def carregar_autoencoder(autoencoder: str = "autoencoder", device: str | None = None,
                         dtype: torch.dtype = torch.float32):
    garantir_upstream()
    from models.configuration_autoencoder import AutoencoderConfig
    from models.modeling_autoencoder import Autoencoder

    pasta = caminho_checkpoint(autoencoder)
    config = AutoencoderConfig.from_pretrained(str(pasta))
    ae = Autoencoder.from_pretrained(str(pasta), config=config, torch_dtype=dtype)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    return ae.to(device).eval()


def contar_parametros(modelo_calm) -> dict[str, int]:
    """Parâmetros por componente (parâmetros compartilhados contam uma vez)."""
    def n(modulo) -> int:
        return sum(p.numel() for p in modulo.parameters())

    partes = {
        "backbone_transformer": n(modelo_calm.transformer),
        "compressor_entrada_embed_proj": n(modelo_calm.embed_proj),
        "cabeca_geradora": n(modelo_calm.generative_head),
        "autoencoder": n(modelo_calm.ae_model),
    }
    partes["total_sem_autoencoder"] = (partes["backbone_transformer"] + partes["compressor_entrada_embed_proj"]
                                       + partes["cabeca_geradora"])
    partes["total"] = n(modelo_calm)
    return partes
