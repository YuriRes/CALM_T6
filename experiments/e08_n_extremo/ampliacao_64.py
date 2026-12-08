"""E8, ampliação para 64 prompts: junta as partes geradas por modelo (sem rodar modelo).

As gerações vieram de experiments/e09_coerencia/backlog/bk_e8-{m,l,xl}-64/gerar.py, uma cópia do gerar.py do E8 que
troca os prompts (64 primeiros da lista prompts_320.json, 128 tokens do WikiText-103 teste) e divide a execução em
partes. Este script lê results/e08_n_extremo/ampliacao_64/bk_e8-*.json, confere a lista de prompts e agrega por modelo
e regra:
  * ppl GPT-2 geométrica sobre todas as gerações (a mesma conta do E8, refeita a partir de cada geração e conferida com
    o resumo de cada parte);
  * passos em que a temperatura não atuou (fallback), ponderado pelos passos;
  * distinct-2 entre as 4 continuações (média sobre prompts), repetição de 4-gramas e "the the" (média sobre gerações).
Saídas: results/e08_n_extremo/ampliacao_64/resumo.json e resumo.md.
Uso: python experiments/e08_n_extremo/ampliacao_64.py
"""

from __future__ import annotations

import json
import math
from collections import defaultdict

from calm_t6.paths import RESULTADOS
from calm_t6.registro import metadados, salvar_json, salvar_texto

PASTA = RESULTADOS / "e08_n_extremo" / "ampliacao_64"
ORDEM_REGRAS = ["T=1", "T=1/2 N=2000", "T=1/2 N=20000", "T=1/4 N=20000"]
ORDEM_MODELOS = ["m", "l", "xl"]
N_PROMPTS_ALVO = 64


def main() -> None:
    partes = defaultdict(list)
    lista = set()
    for caminho in sorted(PASTA.glob("bk_e8-*.json")):
        d = json.loads(caminho.read_text(encoding="utf-8"))
        partes[d["config"]["modelo"]].append((caminho.name, d))
        lista.add(d["config"]["sha256_lista"])
    if len(lista) != 1:
        raise ValueError(f"partes com listas de prompts diferentes: {lista}")

    resumo, origem = {}, {}
    for modelo in [m for m in ORDEM_MODELOS if m in partes]:
        gen = defaultdict(list)                   # regra -> gerações
        acum = defaultdict(lambda: defaultdict(float))
        prompts_por_regra = defaultdict(set)
        ref_log, ref_n = 0.0, 0
        origem[modelo] = []
        for nome, d in partes[modelo]:
            origem[modelo].append({"arquivo": nome, "commit": d["meta"]["commit_repositorio"],
                                   "repositorio_modificado": d["meta"]["repositorio_modificado"],
                                   "regras": d["config"]["regras"], "inicio": d["config"]["inicio"],
                                   "prompts": len(d["config"]["prompt_ids_usados"]),
                                   "segundos": d["meta"].get("segundos_total")})
            n_p = len(d["config"]["prompt_ids_usados"])
            h = d["config"].get("ppl_gpt2_referencia_humana_geometrica")
            if h and not any(o["inicio"] == d["config"]["inicio"] for o in origem[modelo][:-1]):
                ref_log += n_p * math.log(h)
                ref_n += n_p
            for g in d["geracoes"]:
                gen[g["regra"]].append(g)
                prompts_por_regra[g["regra"]].add(g["prompt_id"])
            for regra, r in d["resumo"].items():
                ger_parte = [g for g in d["geracoes"] if g["regra"] == regra]
                if "ppl_gpt2_geometrica" in r and ger_parte:          # confere a conta com o resumo da parte
                    geo = math.exp(sum(math.log(g["ppl_gpt2"]) for g in ger_parte) / len(ger_parte))
                    if abs(geo / r["ppl_gpt2_geometrica"] - 1) > 1e-6:
                        raise ValueError(f"{nome} {regra}: ppl {geo} ≠ resumo {r['ppl_gpt2_geometrica']}")
                n_prompts_regra = len({g["prompt_id"] for g in ger_parte})
                a = acum[regra]
                a["d2_soma"] += r["distinct_2"]["media"] * n_prompts_regra
                a["d2_n"] += n_prompts_regra
                if "passos" in r:
                    a["fb_soma"] += r["fallback_total"] * r["passos"]
                    a["passos"] += r["passos"]
        resumo[modelo] = {"referencia_humana_ppl_gpt2_geometrica": math.exp(ref_log / ref_n) if ref_n else None,
                          "regras": {}}
        for regra in [r for r in ORDEM_REGRAS if r in gen]:
            g = gen[regra]
            com_ppl = [x for x in g if x.get("ppl_gpt2")]
            a = acum[regra]
            resumo[modelo]["regras"][regra] = {
                "prompts": len(prompts_por_regra[regra]),
                "completo": len(prompts_por_regra[regra]) == N_PROMPTS_ALVO,
                "geracoes": len(g),
                "ppl_gpt2_geometrica": (math.exp(sum(math.log(x["ppl_gpt2"]) for x in com_ppl) / len(com_ppl))
                                        if len(com_ppl) == len(g) else None),
                "fallback_total": a["fb_soma"] / a["passos"] if a["passos"] else None,
                "distinct_2": a["d2_soma"] / a["d2_n"],
                "repeticao_4gramas": sum(x["repeticao_4gramas"] for x in g) / len(g),
                "the_the_por_100_palavras": sum(x["the_the_por_100_palavras"] for x in g) / len(g),
            }

    config = {"pasta": "results/e08_n_extremo/ampliacao_64", "sha256_lista": lista.pop(),
              "n_prompts_alvo": N_PROMPTS_ALVO, "partes": origem}
    salvar_json(PASTA / "resumo.json", {"meta": metadados("e08_n_extremo_ampliacao_64"), "config": config,
                                        "resumo": resumo})

    linhas = ["# E8, ampliação para 64 prompts: resumo por modelo", "",
              "Gerado por `experiments/e08_n_extremo/ampliacao_64.py` a partir dos JSONs desta pasta.", "",
              "| Modelo | Regra | prompts | ppl GPT-2 | temperatura não atuou | distinct-2 | repetição 4-gramas | \"the the\"/100 pal. |",
              "|---|---|---|---|---|---|---|---|"]
    for modelo, r in resumo.items():
        for regra, x in r["regras"].items():
            ppl = f"{x['ppl_gpt2_geometrica']:.1f}" if x["ppl_gpt2_geometrica"] else "—"
            fb = f"{100 * x['fallback_total']:.1f}%" if x["fallback_total"] is not None else "—"
            linhas.append(f"| CALM-{modelo.upper()} | {regra} | {x['prompts']} | {ppl} | {fb} | {x['distinct_2']:.3f} | "
                          f"{100 * x['repeticao_4gramas']:.1f}% | {x['the_the_por_100_palavras']:.2f} |")
        h = r["referencia_humana_ppl_gpt2_geometrica"]
        linhas.append(f"| CALM-{modelo.upper()} | *texto humano* | | {h:.1f} | | | | |" if h else "")
    salvar_texto(PASTA / "resumo.md", "\n".join(l for l in linhas if l is not None))
    print("\n".join(linhas))


if __name__ == "__main__":
    main()
