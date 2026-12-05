#!/usr/bin/env bash
# Linux/WSL: cria .venv (Python 3.11) com PyTorch 2.5.1 CUDA e as dependências fixadas.
# Google Colab: bash setup_env.sh --colab   (usa o Python e o PyTorch que já vêm no Colab)
set -euo pipefail
cd "$(dirname "$0")"
git submodule update --init --recursive

if [[ "${1:-}" == "--colab" ]]; then
    pip install -q -r requirements.txt
    pip install -q -e .
    python -c "import torch; print('PyTorch', torch.__version__, '| CUDA:', torch.cuda.is_available())"
    exit 0
fi

python3 -m pip install --user --quiet uv
[[ -d .venv ]] || python3 -m uv venv .venv --python 3.11 --seed
python3 -m uv pip install --python .venv/bin/python "torch==2.5.1" --index-url https://download.pytorch.org/whl/cu124
python3 -m uv pip install --python .venv/bin/python -r requirements.txt
python3 -m uv pip install --python .venv/bin/python -e .
.venv/bin/python -c "import torch; print('PyTorch', torch.__version__, '| CUDA:', torch.cuda.is_available())"
echo "Pronto. Próximo passo: .venv/bin/python scripts/baixar_checkpoints.py"
