"""Código do grupo para estudar e testar o CALM (Shao et al., arXiv 2510.27688).

O código oficial fica em external/calm (submódulo git, commit fixado). Este pacote só
importa de lá e acrescenta o que falta para rodar em Windows/GPU pequena e para medir
com barras de erro.
"""

import sys

# No Windows, a saída do Python redirecionada (Git Bash, pipes) usa cp1252 e quebra com
# símbolos como β, σ e ≈. Forçamos UTF-8 para todos os scripts do projeto.
for _fluxo in (sys.stdout, sys.stderr):
    if hasattr(_fluxo, "reconfigure"):
        try:
            _fluxo.reconfigure(encoding="utf-8", errors="replace")
        except (OSError, ValueError):
            pass
