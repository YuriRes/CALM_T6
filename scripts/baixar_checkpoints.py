"""Baixa os checkpoints públicos do CALM (Hugging Face, licença MIT) para checkpoints/<nome>.

Uso:
    python scripts/baixar_checkpoints.py                 # autoencoder + CALM-M (padrão)
    python scripts/baixar_checkpoints.py autoencoder m l # também o CALM-L

As revisões estão fixadas (commit do Hugging Face) para que todo o grupo use exatamente os
mesmos arquivos. O CALM-M foi reenviado pelo autor em 02/12/2025 porque o arquivo anterior
estava corrompido (issue #14); a revisão abaixo já é a corrigida.

Tamanhos: autoencoder 0,3 GB | M 1,8 GB | L 3,2 GB | XL 3,9 GB.
Para o E5: python scripts/baixar_checkpoints.py juiz pythia (Qwen2.5-0.5B 1,0 GB | Pythia-410M 0,9 GB).
"""

import argparse
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

RAIZ = Path(__file__).resolve().parents[1]
DESTINO = RAIZ / "checkpoints"

# nome curto -> (repositório, revisão fixada, arquivos necessários)
MODELOS = {
    "autoencoder": (
        "cccczshao/CALM-Autoencoder",
        "615a8d00f37f3aebb34e43271d7b61f171bd0c56",
        ["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
         "special_tokens_map.json"],
    ),
    "m": (
        "cccczshao/CALM-M",
        "391dbc2b40aa292e8dd6dd8506fd8de46d5e1af6",
        ["config.json", "generation_config.json", "pytorch_model.bin", "tokenizer.json",
         "tokenizer_config.json", "special_tokens_map.json"],
    ),
    "l": (
        "cccczshao/CALM-L",
        "95a52d74ee413e353bb2431a0bcdd07330a60726",
        ["config.json", "generation_config.json", "pytorch_model.bin", "tokenizer.json",
         "tokenizer_config.json", "special_tokens_map.json"],
    ),
    "xl": (
        "cccczshao/CALM-XL",
        "c02d00a9b6fd20cff9dd544de85b186581c8201b",
        ["config.json", "generation_config.json", "pytorch_model.bin", "tokenizer.json",
         "tokenizer_config.json", "special_tokens_map.json"],
    ),
    # E5: juiz externo (perplexidade do texto gerado) e um LM discreto de referência,
    # treinado no mesmo corpus do CALM (The Pile). Ambos Apache-2.0.
    "juiz": (
        "Qwen/Qwen2.5-0.5B",
        "060db6499f32faf8b98477b0a26969ef7d8b9987",
        ["config.json", "generation_config.json", "model.safetensors", "tokenizer.json",
         "tokenizer_config.json", "vocab.json", "merges.txt"],
    ),
    "pythia": (
        "EleutherAI/pythia-410m",
        "9879c9b5f8bea9051dcb0e68dff21493d67e9d4f",
        ["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
         "special_tokens_map.json"],
    ),
}

# Pasta local de cada modelo (usada também por src/calm_t6/upstream.py).
PASTAS = {"autoencoder": "CALM-Autoencoder", "m": "CALM-M", "l": "CALM-L", "xl": "CALM-XL",
          "juiz": "Qwen2.5-0.5B", "pythia": "pythia-410m"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("modelos", nargs="*", default=["autoencoder", "m"], choices=sorted(MODELOS))
    args = parser.parse_args()

    for nome in args.modelos:
        repo, revisao, arquivos = MODELOS[nome]
        pasta = DESTINO / PASTAS[nome]
        print(f"==> {repo} @ {revisao[:10]} -> {pasta}")
        snapshot_download(repo_id=repo, revision=revisao, local_dir=pasta, allow_patterns=arquivos)
        faltando = [a for a in arquivos if not (pasta / a).exists()]
        if faltando:
            print(f"ERRO: arquivos ausentes em {pasta}: {faltando}", file=sys.stderr)
            return 1
        total = sum((pasta / a).stat().st_size for a in arquivos) / 1e9
        print(f"    ok ({total:.2f} GB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
