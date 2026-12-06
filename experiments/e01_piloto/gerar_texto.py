"""E1c: teste de fumaça. O CALM gera texto? Qual o efeito da temperatura?

Gera continuações para começos de documentos do WikiText-103 (teste) e para prompts curtos,
com T = 1, 1/2 e 1/3 (o algoritmo do CALM só aceita T = 1/n, n inteiro). As issues #14 e
#18 relatam "salada de palavras" com T = 1 e texto legível com T <= 1/2.

Bishop §12.3.2 (eq. 12.35): temperatura num modelo com softmax. O CALM não tem softmax; a
temperatura vem de amostragem por rejeição (§14.1.3), ver experiments/e00_brinquedos/
temperatura_rejeicao.py.

Detalhe: o prompt precisa ter um número de tokens múltiplo de K = 4. O generate() oficial
completa com [PAD] no fim; aqui cortamos os últimos tokens (no máximo 3) e mostramos o
prompt efetivo.

Uso: python experiments/e01_piloto/gerar_texto.py [--modelo m] [--novos-tokens 48] [--inv-temp 1 2 3]
"""

from __future__ import annotations

import argparse
import json
import time

import torch
from transformers import set_seed

from calm_t6.paths import RESULTADOS, WIKITEXT_TESTE
from calm_t6.registro import metadados, salvar_json, salvar_texto
from calm_t6.upstream import carregar_calm, carregar_tokenizer, revisao_checkpoint

PROMPTS_LIVRES = [
    "Supervised learning is the machine learning task of",
    "The city of Goiânia, in central Brazil, is known for",
]
PALAVRAS_POR_PROMPT = 60


def prompts_wikitext(n: int, palavras: int = PALAVRAS_POR_PROMPT) -> list[str]:
    documentos = [json.loads(linha)["text"] for linha in WIKITEXT_TESTE.read_text(encoding="utf-8").splitlines()]
    escolhidos = documentos[:: max(1, len(documentos) // n)][:n]
    return [" ".join(doc.split()[:palavras]) for doc in escolhidos]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--modelo", default="m")
    parser.add_argument("--novos-tokens", type=int, default=48)
    parser.add_argument("--inv-temp", type=int, nargs="+", default=[1, 2, 3], help="n em T = 1/n")
    parser.add_argument("--n-wikitext", type=int, default=3)
    parser.add_argument("--semente", type=int, default=0)
    args = parser.parse_args()
    inicio = time.time()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = carregar_tokenizer(args.modelo)
    modelo = carregar_calm(args.modelo, device=device)
    k = modelo.patch_size
    ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if device == "cuda" else torch.no_grad()

    linhas = [f"# Gerações do CALM-{args.modelo.upper()}", "",
              f"{args.novos_tokens} tokens novos por amostra, semente {args.semente}. "
              "T = 1/n; o CALM só aceita temperaturas desse tipo. Configuração completa e metadados em "
              f"`geracoes_{args.modelo}.json`.", ""]
    geracoes = []
    prompts = [("WikiText-103 (teste)", p) for p in prompts_wikitext(args.n_wikitext)]
    prompts += [("prompt livre", p) for p in PROMPTS_LIVRES]
    for origem, texto in prompts:
        ids = tokenizer(texto, return_tensors="pt").input_ids
        comprimento = ids.shape[1] - ids.shape[1] % k
        ids = ids[:, :comprimento].to(device)
        efetivo = tokenizer.decode(ids[0], skip_special_tokens=True)
        linhas += [f"## {origem}", "", f"**Prompt efetivo:** {efetivo}", ""]
        print(f"\n=== {origem}: {efetivo[:90]}...")
        for n in args.inv_temp:
            set_seed(args.semente)
            t0 = time.time()
            with ctx:
                saida = modelo.generate(ids, max_length=comprimento + args.novos_tokens, temperature=1.0 / n)
            segundos = time.time() - t0
            novo = tokenizer.decode(saida[0, comprimento:], skip_special_tokens=True).replace("\n", " ")
            rotulo = "T = 1" if n == 1 else f"T = 1/{n}"
            linhas += [f"- **{rotulo}** ({segundos:.1f}s): {novo}", ""]
            geracoes.append({"origem": origem, "prompt_efetivo": efetivo, "tokens_prompt": comprimento,
                             "temperatura": rotulo, "segundos": segundos, "texto": novo})
            print(f"[{rotulo}] {novo}")

    meta = metadados("E1c: teste de fumaça da geração de texto do CALM",
                     revisao_hf={"modelo": revisao_checkpoint(args.modelo),
                                 "autoencoder": revisao_checkpoint("autoencoder")},
                     dispositivo=device, segundos_total=time.time() - inicio)
    config = {
        **vars(args),
        "prompts_wikitext": f"{args.n_wikitext} documentos do WikiText-103 (teste), um a cada "
                            f"len(documentos) // n_wikitext, primeiras {PALAVRAS_POR_PROMPT} palavras",
        "prompts_livres": PROMPTS_LIVRES,
        "corte_do_prompt": "tokens do fim descartados (no máximo K − 1 = 3) até o comprimento ser múltiplo de 4",
        "algoritmo": "generate() oficial: com T = 1, uma amostra por passo; com T = 1/n, temperature_sampling "
                     "com N = 200 amostras por passo (padrão do código oficial)",
        "semente": "set_seed(--semente) antes de cada geração",
        "pesos": "fp32",
        "calculo": "autocast bf16" if device == "cuda" else "fp32",
    }
    saida = RESULTADOS / "e01_piloto"
    salvar_texto(saida / f"geracoes_{args.modelo}.md", "\n".join(linhas))
    salvar_json(saida / f"geracoes_{args.modelo}.json", {"meta": meta, "config": config, "geracoes": geracoes})
    print(f"\nsalvo em {saida}")


if __name__ == "__main__":
    main()
