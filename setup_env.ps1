# Cria o ambiente do projeto no Windows: Python 3.11 + PyTorch 2.5.1 + dependências fixadas.
#
# Uso, na raiz do repositório:
#     powershell -ExecutionPolicy Bypass -File setup_env.ps1          # GPU NVIDIA (CUDA 12.4)
#     powershell -ExecutionPolicy Bypass -File setup_env.ps1 -Cpu     # sem GPU NVIDIA
#
# Por que Python 3.11: o código oficial exige transformers==4.43.0 (issue #16), que exige
# tokenizers 0.19.x, e essa versão não tem pacote pronto para Python 3.13 no Windows.
# O uv baixa um Python 3.11 só para este projeto; o Python do sistema não muda.
param([switch]$Cpu)
$ErrorActionPreference = "Stop"

function Invoke-Passo([string]$Descricao, [scriptblock]$Comando) {
    Write-Host "==> $Descricao"
    & $Comando
    if ($LASTEXITCODE -ne 0) { throw "Falhou: $Descricao" }
}

Invoke-Passo "instalando o uv" { python -m pip install --user --quiet uv }
Invoke-Passo "baixando o código oficial do CALM (submódulo)" { git submodule update --init --recursive }
if (-not (Test-Path ".venv")) {
    Invoke-Passo "criando .venv com Python 3.11" { python -m uv venv .venv --python 3.11 --seed }
}
$py = ".venv\Scripts\python.exe"
if ($Cpu) { $indice = "https://download.pytorch.org/whl/cpu" } else { $indice = "https://download.pytorch.org/whl/cu124" }
Invoke-Passo "instalando PyTorch 2.5.1" { python -m uv pip install --python $py "torch==2.5.1" --index-url $indice }
Invoke-Passo "instalando dependências" { python -m uv pip install --python $py -r requirements.txt }
Invoke-Passo "instalando o pacote do projeto (src/calm_t6)" { python -m uv pip install --python $py -e . }
& $py -c "import torch; print('PyTorch', torch.__version__, '| CUDA disponível:', torch.cuda.is_available())"
Write-Host "Pronto. Próximo passo: $py scripts\baixar_checkpoints.py"
