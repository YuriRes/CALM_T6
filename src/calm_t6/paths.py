"""Caminhos do projeto (tudo relativo à raiz do repositório)."""

from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
UPSTREAM = RAIZ / "external" / "calm"          # código oficial (submódulo)
CHECKPOINTS = RAIZ / "checkpoints"             # pesos baixados (fora do git)
RESULTADOS = RAIZ / "results"                  # JSON/PNG pequenos (versionados)
CACHE_DADOS = RAIZ / "data" / "cache"          # cache do `datasets` (fora do git)

# Conjunto de avaliação oficial: WikiText-103 (teste), um documento por linha.
WIKITEXT_TESTE = UPSTREAM / "data" / "wikitext_document_level-test.json"
