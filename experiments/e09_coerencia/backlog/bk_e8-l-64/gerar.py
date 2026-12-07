"""[backlog bk_e8-xl-64] Cópia de CALM_T6/experiments/e08_n_extremo/gerar.py (o original NÃO foi alterado).
Mudanças: prompts = --n-prompts (64) primeiros de prompts_320.json (lista sha256 do bk_T1-juiz-320, 128 tokens de
WikiText-103 teste, ids usados direto, sem prompts livres); laço prompt-externo/regra-interna; --timebox-min corta
PROMPTS (nunca regras) e grava; JSON parcial após cada prompt; tokens mantidos no JSON; --inicio para dividir em partes;
--rapido. Regras, temperatura (calm_t6.temperatura), pedaços, pesos fp32 + autocast bf16 e métricas iguais ao E8.

E8: N extremo. O texto coerente está dentro do modelo?

A temperatura do CALM é uma aproximação em lote (algoritmo 2 do paper) que converge para a
distribuição concentrada p(bloco)^(1/T) quando N → ∞ (Teorema 3). Com o padrão N = 200 ela quase
não atua (E1d: 67% das posições sem repetição). Aqui aumentamos N até 20.000 e perguntamos:

* se o texto ficar coerente, o modelo "sabe" o texto e o problema é achá-lo (amostragem);
* se continuar sem sentido, nem a versão concentrada da distribuição do modelo é coerente
  (o problema está no modelo, e nenhuma regra de amostragem resolve).

Desenho: prompts do E1c (3 começos de documentos do WikiText-103 teste + 2 prompts livres), cortados
no fim até múltiplo de 4 tokens; 4 continuações por prompt, 64 tokens novos, generate() oficial com a
temperatura trocada por `calm_t6.temperatura.temperatura_em_lote` (a regra oficial, em pedaços e com
diagnóstico por passo).

Métricas (o CALM não tem verossimilhança, então com juiz externo e por passo):
* perplexidade da continuação sob o GPT-2 (124M), condicionada ao prompt (média geométrica);
* repetição de 4-gramas na continuação; distinct-2 entre as 4 continuações; "the the" por 100 palavras;
* por passo: fallback (a temperatura não atuou), fração de N do bloco mais votado, blocos distintos;
* tokens por segundo.
A perplexidade sob outro modelo favorece texto repetitivo: os textos ficam no .md e são parte da evidência.

Bishop: §12.3.2 (temperatura), §14.1.3 (rejeição); E0.3 (custo e viés da aproximação em lote).

Uso: python experiments/e08_n_extremo/gerar.py --modelo m --sementes 0 1 --regras 1:1 2:200 2:2000 2:20000
     (cada regra é n:N, com T = 1/n e N amostras por passo; n = 1 é uma amostra só)
"""

from __future__ import annotations

import argparse
import json
import re
import time
import types
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

from calm_t6.paths import RESULTADOS, WIKITEXT_TESTE
from calm_t6.registro import metadados, salvar_json, salvar_texto
from calm_t6.temperatura import temperatura_em_lote
from calm_t6.upstream import carregar_calm, carregar_tokenizer, contar_parametros, revisao_checkpoint

PROMPTS_LIVRES = [   # os mesmos do E1c
    "Supervised learning is the machine learning task of",
    "The city of Goiânia, in central Brazil, is known for",
]
PALAVRAS_POR_PROMPT = 60
N_WIKITEXT = 3
JUIZ = "gpt2"


def prompts_wikitext(n: int = N_WIKITEXT, palavras: int = PALAVRAS_POR_PROMPT) -> list[str]:
    """Igual ao E1c (experiments/e01_piloto/gerar_texto.py)."""
    documentos = [json.loads(l)["text"] for l in WIKITEXT_TESTE.read_text(encoding="utf-8").splitlines()]
    escolhidos = documentos[:: max(1, len(documentos) // n)][:n]
    return [" ".join(doc.split()[:palavras]) for doc in escolhidos]


def continuacoes_reais(n: int = N_WIKITEXT, palavras: int = PALAVRAS_POR_PROMPT, extra: int = 48) -> list[str]:
    """As ~48 palavras (≈ 64 tokens) que seguem cada prompt do WikiText: a referência humana."""
    documentos = [json.loads(l)["text"] for l in WIKITEXT_TESTE.read_text(encoding="utf-8").splitlines()]
    escolhidos = documentos[:: max(1, len(documentos) // n)][:n]
    return [" " + " ".join(doc.split()[palavras:palavras + extra]) for doc in escolhidos]


def rotulo(inv_temp: int, n_amostras: int) -> str:
    return "T=1" if inv_temp == 1 else f"T=1/{inv_temp} N={n_amostras}"


def repeticao_4gramas(tokens: list[int]) -> float:
    vistos, repetidos, total = set(), 0, 0
    for i in range(len(tokens) - 3):
        g = tuple(tokens[i:i + 4])
        repetidos += g in vistos
        vistos.add(g)
        total += 1
    return repetidos / max(total, 1)


def distinct_2(listas: list[list[int]]) -> float:
    bigramas = [tuple(t[i:i + 2]) for t in listas for i in range(len(t) - 1)]
    return len(set(bigramas)) / max(len(bigramas), 1)


@torch.no_grad()
def perplexidade(juiz, tok_juiz, prompt: str, continuacao: str) -> float:
    if not continuacao.strip():
        return float("nan")
    n_prompt = len(tok_juiz(prompt).input_ids)
    ids = tok_juiz(prompt + continuacao, return_tensors="pt").input_ids[:, :1024].cuda()
    rotulos = ids.clone()
    rotulos[:, :n_prompt] = -100
    return float(torch.exp(juiz(ids, labels=rotulos).loss))


def resumir(geracoes: list[dict], passos: list[dict], regras: list[str], sementes: list[int]) -> dict:
    resumo = {}
    for nome in regras:
        por_semente = []
        for s in sementes:
            gs = [g for g in geracoes if g["regra"] == nome and g["semente"] == s]
            if not gs:
                continue
            grupos = {}
            for g in gs:
                grupos.setdefault(g["prompt_efetivo"], []).append(g["tokens"])
            linha = {"repeticao_4gramas": float(np.mean([g["repeticao_4gramas"] for g in gs])),
                     "distinct_2": float(np.mean([distinct_2(v) for v in grupos.values()])),
                     "the_the_por_100_palavras": float(np.mean([g["the_the_por_100_palavras"] for g in gs])),
                     "tokens_por_segundo": float(np.mean([g["tokens_por_segundo"] for g in gs]))}
            if all("ppl_gpt2" in g for g in gs):
                linha["log_ppl_gpt2"] = float(np.nanmean([np.log(g["ppl_gpt2"]) for g in gs]))
            por_semente.append(linha)
        if not por_semente:
            continue
        r = {}
        for chave in por_semente[0]:
            vals = [p[chave] for p in por_semente]
            r[chave] = {"media": float(np.mean(vals)), "dp": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0}
        if "log_ppl_gpt2" in r:
            r["ppl_gpt2_geometrica"] = float(np.exp(r["log_ppl_gpt2"]["media"]))
        ps = [p for p in passos if p["regra"] == nome]
        if ps:
            r["passos"] = len(ps)
            r["fallback_total"] = float(np.mean([p["fallback_total"] for p in ps]))
            r["fracao_bloco_mais_votado_mediana"] = float(np.median([p["fracao_bloco_mais_votado"] for p in ps]))
            r["maior_contagem_mediana"] = float(np.median([p["maior_contagem"] for p in ps]))
            r["blocos_distintos_media"] = float(np.mean([p["blocos_distintos"] for p in ps]))
        resumo[nome] = r
    return resumo


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--modelo", default="m")
    parser.add_argument("--sementes", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--regras", nargs="+", default=["1:1", "2:200", "2:2000", "2:5000", "2:10000", "2:20000",
                                                        "3:20000", "4:20000"],
                        help="n:N, com T = 1/n e N amostras por passo")
    parser.add_argument("--continuacoes", type=int, default=4)
    parser.add_argument("--novos-tokens", type=int, default=64)
    parser.add_argument("--dtype-pesos", choices=["fp32", "bf16"], default="fp32")
    parser.add_argument("--pedaco-cabeca", type=int, default=1250, help="amostras da cabeça por vez (não muda a regra)")
    parser.add_argument("--pedaco-decodificacao", type=int, default=256, help="vetores decodificados por vez (exato)")
    parser.add_argument("--saida", default=None)
    parser.add_argument("--prompts-arquivo", default=str(Path(__file__).resolve().parent / "prompts_320.json"))
    parser.add_argument("--inicio", type=int, default=0, help="índice do 1º prompt da lista")
    parser.add_argument("--n-prompts", type=int, default=64)
    parser.add_argument("--timebox-min", type=float, default=0, help="0 = sem limite; corta prompts, nunca regras")
    parser.add_argument("--sem-juiz", action="store_true", help="não calcula a ppl GPT-2 no fim (feita na 3050)")
    parser.add_argument("--rapido", action="store_true", help="teste: 2 prompts, 2 continuações, 8 tokens, regras 1:1 2:64")
    args = parser.parse_args()
    if args.rapido:
        args.n_prompts, args.continuacoes, args.novos_tokens, args.regras = 2, 2, 8, ["1:1", "2:64"]
    inicio = time.time()
    dtype = {"fp32": torch.float32, "bf16": torch.bfloat16}[args.dtype_pesos]
    regras = [tuple(int(x) for x in r.split(":")) for r in args.regras]
    nomes = [rotulo(n, N) for n, N in regras]
    saida = Path(args.saida) if args.saida else RESULTADOS / "e08_n_extremo" / f"geracao_{args.modelo}.json"

    tokenizer = carregar_tokenizer(args.modelo)
    modelo = carregar_calm(args.modelo, dtype=dtype)
    parametros = contar_parametros(modelo)
    k = modelo.patch_size
    ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    import hashlib
    lista = json.loads(Path(args.prompts_arquivo).read_text(encoding="utf-8"))
    canon = [[x["origem"], x["documento"], x["offset_tokens"], x["prompt_ids"]] for x in lista["itens"]]
    sha = hashlib.sha256(json.dumps(canon, separators=(",", ":")).encode()).hexdigest()
    assert sha == lista["sha256_lista"], "sha256 da lista de prompts não confere"
    escolhidos = lista["itens"][args.inicio:args.inicio + args.n_prompts]
    assert all(len(x["prompt_ids"]) % k == 0 for x in escolhidos)
    config = {**vars(args), "regras_lidas": [{"inv_temp": n, "n_amostras": N, "rotulo": rotulo(n, N)} for n, N in regras],
              "prompts": f"itens [{args.inicio}, {args.inicio + args.n_prompts}) de prompts_320.json (bk_T1-juiz-320), 128 tokens, ids diretos",
              "sha256_lista": sha, "prompt_ids_usados": [x["prompt_id"] for x in escolhidos],
              "pesos": args.dtype_pesos, "calculo": "autocast bf16",
              "semente": "transformers.set_seed(semente) antes de cada geração",
              "temperatura": "regra oficial do temperature_sampling (calm_t6.temperatura), N amostras da cabeça "
                             "oficial em pedaços de --pedaco-cabeca",
              "agregacao": "métricas por semente (média sobre prompts e continuações); média ± dp entre sementes"}

    def gravar(geracoes, passos, final: bool, juiz_info=None) -> None:
        meta = metadados("E8: N extremo — o texto coerente está dentro do modelo?",
                         revisao_hf={"modelo": revisao_checkpoint(args.modelo),
                                     "autoencoder": revisao_checkpoint("autoencoder")},
                         juiz=juiz_info, dispositivo="cuda", segundos_total=time.time() - inicio, parcial=not final,
                         pico_memoria_gpu_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2), parametros=parametros,
                         prompts_feitos=sorted({g["prompt_id"] for g in geracoes}), cortado_por_timebox=cortado[0])
        salvar_json(saida, {"meta": meta, "config": config, "resumo": resumir(geracoes, passos, nomes, args.sementes),
                            "passos": passos, "geracoes": geracoes})

    geracoes, passos, cortado = [], [], [False]
    for item in escolhidos:
        if args.timebox_min and time.time() - inicio > 60 * args.timebox_min:
            cortado[0] = True
            print(f"timebox de {args.timebox_min} min: parando antes do prompt {item['prompt_id']}", flush=True)
            break
        origem = f"WikiText-103 (teste) doc {item['documento']} off {item['offset_tokens']}"
        comprimento = len(item["prompt_ids"])
        ids = torch.tensor([item["prompt_ids"]]).repeat(args.continuacoes, 1).cuda()
        efetivo = tokenizer.decode(ids[0], skip_special_tokens=True)
        for (inv_temp, n_amostras), nome in zip(regras, nomes):
            diagnostico = []

            def amostragem(self, h, temperature=None, num_samples=None, _n=inv_temp, _N=n_amostras, _d=diagnostico):
                blocos, infos = temperatura_em_lote(self, h, _n, _N, args.pedaco_cabeca, args.pedaco_decodificacao)
                _d.extend(infos)
                return blocos

            modelo.temperature_sampling = types.MethodType(amostragem, modelo)   # o generate() oficial chama este método
            for semente in args.sementes:
                set_seed(semente)
                inicio_diag = len(diagnostico)
                torch.cuda.synchronize()
                t0 = time.time()
                with torch.no_grad(), ctx:
                    gerado = modelo.generate(ids, max_length=comprimento + args.novos_tokens, temperature=0.5)
                torch.cuda.synchronize()
                segundos = time.time() - t0
                for i, info in enumerate(diagnostico[inicio_diag:]):
                    if info:
                        passos.append({"regra": nome, "origem": origem, "prompt_id": item["prompt_id"], "semente": semente,
                                       "passo": i // args.continuacoes, **info})
                for j in range(gerado.shape[0]):
                    novos = [t for t in gerado[j, comprimento:].tolist() if t != tokenizer.pad_token_id]
                    continuacao = tokenizer.decode(novos, skip_special_tokens=True)
                    geracoes.append({"regra": nome, "inv_temp": inv_temp, "n_amostras": n_amostras, "origem": origem,
                                     "prompt_id": item["prompt_id"], "documento": item["documento"],
                                     "prompt_efetivo": efetivo, "semente": semente, "continuacao": j, "tokens": novos,
                                     "texto": continuacao, "segundos_lote": segundos,
                                     "tokens_por_segundo": args.continuacoes * args.novos_tokens / segundos,
                                     "repeticao_4gramas": repeticao_4gramas(novos),
                                     "the_the_por_100_palavras": 100 * len(re.findall(r"\bthe the\b", continuacao, re.I))
                                                                 / max(len(continuacao.split()), 1)})
                print(f"prompt {item['prompt_id']:3d} {nome:16s} semente {semente}: {segundos:6.1f}s "
                      f"(total {time.time() - inicio:.0f}s)", flush=True)
        gravar(geracoes, passos, final=False)          # salvamento incremental por prompt (sem a perplexidade ainda)

    if args.sem_juiz:
        gravar(geracoes, passos, final=True)
        print(f"salvo em {saida} (sem juiz GPT-2)")
        return
    # Juiz externo: libera o CALM e carrega o GPT-2
    del modelo
    torch.cuda.empty_cache()
    tok_juiz = AutoTokenizer.from_pretrained(JUIZ)
    juiz = AutoModelForCausalLM.from_pretrained(JUIZ).cuda().eval()
    for g in geracoes:
        g["ppl_gpt2"] = perplexidade(juiz, tok_juiz, g["prompt_efetivo"], g["texto"])
    referencia = [{"prompt_id": x["prompt_id"], "prompt": x["prompt"], "continuacao_real": x["humano"],
                   "ppl_gpt2": perplexidade(juiz, tok_juiz, x["prompt"], x["humano"])} for x in escolhidos]
    config["referencia_humana"] = referencia
    config["ppl_gpt2_referencia_humana_geometrica"] = float(np.exp(np.mean([np.log(r["ppl_gpt2"]) for r in referencia])))
    gravar(geracoes, passos, final=True, juiz_info={"nome": JUIZ, "commit_hf": getattr(juiz.config, "_commit_hash", None)})

    resumo = resumir(geracoes, passos, nomes, args.sementes)
    for nome, r in resumo.items():
        print(f"{nome:16s} ppl {r.get('ppl_gpt2_geometrica', float('nan')):8.1f} | rep {r['repeticao_4gramas']['media']:.3f} | "
              f"distinct-2 {r['distinct_2']['media']:.3f} | the-the {r['the_the_por_100_palavras']['media']:.2f} | "
              f"{r['tokens_por_segundo']['media']:7.1f} tok/s | fallback {r.get('fallback_total', float('nan')):.2f} | "
              f"mais votado {r.get('fracao_bloco_mais_votado_mediana', float('nan')):.4f}")

    linhas = [f"# E8: gerações do CALM-{args.modelo.upper()} com N crescente", "",
              f"{args.novos_tokens} tokens novos, semente {args.sementes[0]}, continuações 0 e 1. Todas as gerações "
              f"e métricas em `{saida.name}`.", ""]
    for efetivo in dict.fromkeys(g["prompt_efetivo"] for g in geracoes):
        gs = [g for g in geracoes if g["prompt_efetivo"] == efetivo and g["semente"] == args.sementes[0]]
        linhas += [f"## {gs[0]['origem']}", "", f"**Prompt efetivo:** {efetivo}", ""]
        for nome in nomes:
            for g in [g for g in gs if g["regra"] == nome and g["continuacao"] < 2]:
                linhas.append(f"- **{nome}** [{g['continuacao']}] (ppl {g['ppl_gpt2']:.0f}): " + g["texto"].replace("\n", " "))
        linhas.append("")
    salvar_texto(saida.with_suffix(".md"), "\n".join(linhas))
    print(f"salvo em {saida}")


if __name__ == "__main__":
    main()
