"""Registro padronizado: todo resultado em results/ diz como, quando e com que código foi gerado.

Cada JSON de saída começa com um bloco "meta" (ver `metadados`) e um bloco "config" com TODOS
os parâmetros do experimento, inclusive as constantes internas do script. Com isso, qualquer
pessoa do grupo consegue refazer o número a partir do próprio arquivo de resultado.

Fluxo recomendado (docs/experimentos.md, "Convenções"):
  1. commitar o código do experimento;
  2. rodar o script com o repositório limpo ("repositorio_modificado": false no JSON);
  3. commitar os resultados num commit separado.
Mudanças dentro de results/ não contam como "modificado", para que vários scripts possam
rodar em sequência antes do commit dos resultados.

Nada pessoal é gravado: sem nome da máquina, do usuário ou caminhos absolutos.
"""

from __future__ import annotations

import json
import platform
import subprocess
import sys
from datetime import datetime
from importlib import metadata
from pathlib import Path

from .paths import RAIZ, UPSTREAM

BIBLIOTECAS = ("torch", "transformers", "tokenizers", "datasets", "accelerate", "huggingface-hub",
               "safetensors", "numpy", "scipy", "matplotlib")


def _git(*argumentos: str, pasta: Path = RAIZ) -> str | None:
    try:
        return subprocess.run(["git", "-C", str(pasta), *argumentos], capture_output=True, text=True,
                              check=True).stdout.rstrip()  # rstrip: o status começa com espaço
    except (OSError, subprocess.CalledProcessError):
        return None


def estado_git() -> dict:
    """Commit atual do repositório e do código oficial, e arquivos com mudanças não commitadas.

    Conta arquivos modificados e arquivos novos fora do .gitignore; ignora tudo dentro de results/.
    """
    modificados = _git("status", "--porcelain", "--untracked-files=normal", "--", ".", ":(exclude)results")
    lista = [linha[3:] for linha in modificados.splitlines()] if modificados else []
    return {
        "commit_repositorio": _git("rev-parse", "HEAD"),
        "repositorio_modificado": bool(lista) if modificados is not None else None,
        "arquivos_modificados": lista[:20],
        "commit_upstream": _git("rev-parse", "HEAD", pasta=UPSTREAM),
    }


def versoes() -> dict:
    saida = {"python": platform.python_version()}
    for nome in BIBLIOTECAS:
        try:
            saida[nome] = metadata.version(nome)
        except metadata.PackageNotFoundError:
            saida[nome] = None
    return saida


def hardware() -> dict:
    """CPU sempre; GPU só se o script já importou o torch (os brinquedos em numpy não precisam)."""
    saida = {"sistema": platform.platform(), "cpu": platform.processor() or platform.machine()}
    torch = sys.modules.get("torch")
    if torch is not None:
        saida["threads_torch"] = torch.get_num_threads()
        if torch.cuda.is_available():
            propriedades = torch.cuda.get_device_properties(0)
            saida["gpu"] = propriedades.name
            saida["gpu_memoria_gb"] = round(propriedades.total_memory / 1e9, 2)
            saida["cuda"] = torch.version.cuda
    return saida


def comando() -> str:
    """A linha de comando, com o script relativo à raiz do repositório."""
    script = Path(sys.argv[0]).resolve()
    try:
        script = script.relative_to(RAIZ)
    except ValueError:
        script = Path(script.name)
    return " ".join(["python", script.as_posix(), *sys.argv[1:]])


def metadados(experimento: str, **extra) -> dict:
    """Bloco "meta" de todo JSON de resultado. `extra` acrescenta campos específicos."""
    return {
        "experimento": experimento,
        "data_hora": datetime.now().astimezone().isoformat(timespec="seconds"),
        "comando": comando(),
        **estado_git(),
        "versoes": versoes(),
        "hardware": hardware(),
        **extra,
    }


def salvar_texto(caminho: Path, texto: str) -> None:
    """Grava em UTF-8 com fim de linha LF (o mesmo que o git guarda; ver .gitattributes)."""
    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    caminho.write_text(texto if texto.endswith("\n") else texto + "\n", encoding="utf-8", newline="\n")


def salvar_json(caminho: Path, dados: dict) -> None:
    salvar_texto(caminho, json.dumps(dados, indent=2, ensure_ascii=False))
