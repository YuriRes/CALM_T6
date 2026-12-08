"""E5 (parte 2): mede a qualidade das continuações geradas por gerar.py.

O CALM não dá probabilidades de tokens, então a qualidade do texto é medida por um juiz externo:
o Qwen2.5-0.5B (outro tokenizador, outro corpus, Apache-2.0). Para cada continuação:

- NLL do juiz: −log p_juiz(continuação | prompt) por token do juiz. A perplexidade (PPL) de um
  método é exp(média das NLLs sobre os prompts). Menor = mais plausível para o juiz. MAS texto
  repetitivo também tem PPL baixa, e texto humano NÃO é o de menor PPL (Bishop §12.3.2, Fig.
  12.17; Holtzman et al., 2019). Por isso a PPL do juiz na continuação humana vem junto, como
  referência, e as medidas de repetição e diversidade abaixo.
- rep-4: fração dos 4-gramas (tokens do juiz) que repetem um 4-grama anterior da mesma continuação.
- distinct-2: bigramas distintos / bigramas, somando todas as continuações do método.
- inícios repetidos: fração das continuações cujos 3 primeiros tokens do juiz também abrem a
  continuação de OUTRO prompt (o "consolidated to…" do E1c).
- ms por token: tempo de geração por token gerado (tokens do próprio modelo).

Comparações: diferença pareada (mesmo prompt) da NLL do juiz contra T = 1, com IC de 95% por
bootstrap sobre os prompts.

Uso: python experiments/e05_amostragem/julgar.py
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from calm_t6.paths import RESULTADOS
from calm_t6.plot_style import CORES, DADOS, TINTA, TINTA_2, aplicar_estilo
from calm_t6.registro import metadados, salvar_json, salvar_texto
from calm_t6.upstream import caminho_checkpoint, revisao_checkpoint

PASTA = RESULTADOS / "e05_amostragem"
BASE = "t1"
HUMANO = "humano"
N_REP = 4
N_DISTINTO = 2
TOKENS_INICIO = 3
N_REAMOSTRAS = 5000
SEMENTE_BOOTSTRAP = 0
GRUPOS = {  # grupo -> (cor, métodos); ordem fixa das cores categóricas
    "CALM, regras oficiais": (CORES["azul"], ["t1", "lote_t2_n200"]),
    "CALM, regras novas": (CORES["laranja"], ["lote_t2_n1000", "prefixo_t2", "prefixo_guloso", "prefixo_top_p",
                                              "ruido_0.5", "ruido_0", "medoide"]),
    "Pythia-410M (LM discreto)": (CORES["agua"], ["pythia_t1", "pythia_t2"]),
    "controle": (DADOS, ["media"]),
}


def grupo_de(metodo: str) -> str | None:
    return next((g for g, (_, ms) in GRUPOS.items() if metodo in ms), None)


@torch.no_grad()
def nll_continuacao(juiz, tok, prompt: str, continuacao: str, device: str) -> tuple[float | None, list[int]]:
    ids_p, ids_c = tok(prompt).input_ids, tok(continuacao).input_ids
    if not ids_c:
        return None, ids_c
    ids = torch.tensor([ids_p + ids_c], device=device)
    logits = juiz(ids).logits[0, len(ids_p) - 1:-1].float()
    return F.cross_entropy(logits, ids[0, len(ids_p):]).item(), ids_c


def ngramas(ids: list[int], n: int) -> list[tuple]:
    return [tuple(ids[i:i + n]) for i in range(len(ids) - n + 1)]


def rep_n(ids: list[int], n: int = N_REP) -> float | None:
    g = ngramas(ids, n)
    return 1 - len(set(g)) / len(g) if g else None


def bootstrap_media(valores: np.ndarray, rng) -> list[float]:
    medias = valores[rng.integers(0, len(valores), size=(N_REAMOSTRAS, len(valores)))].mean(axis=1)
    return [float(np.percentile(medias, 2.5)), float(np.percentile(medias, 97.5))]


def resumir(por_geracao: list[dict], dados: dict, metodos: list[str]) -> dict:
    rng = np.random.default_rng(SEMENTE_BOOTSTRAP)
    tabela = {(g["metodo"], g["prompt"]): g for g in por_geracao}
    extras = {(g["metodo"], g["prompt"]): g for g in dados["geracoes"]}
    prompts = [p["indice"] for p in dados["prompts"]]
    resumo = {}
    for m in metodos:
        linhas = [tabela[(m, p)] for p in prompts if (m, p) in tabela]
        nll = np.array([l["nll"] for l in linhas if l["nll"] is not None])
        inicios = Counter(tuple(l["ids_juiz"][:TOKENS_INICIO]) for l in linhas if len(l["ids_juiz"]) >= TOKENS_INICIO)
        todos_bigramas = [g for l in linhas for g in ngramas(l["ids_juiz"], N_DISTINTO)]
        reps = [l["rep4"] for l in linhas if l["rep4"] is not None]
        r = {"n": len(linhas), "vazias": int(sum(l["nll"] is None for l in linhas)),
             "ppl": math.exp(nll.mean()), "ppl_ic95": [math.exp(x) for x in bootstrap_media(nll, rng)],
             "nll": float(nll.mean()), "rep4": float(np.mean(reps)),
             "distinct2": len(set(todos_bigramas)) / max(1, len(todos_bigramas)),
             "inicios_repetidos": sum(c for c in inicios.values() if c >= 2) / max(1, sum(inicios.values())),
             "tokens_juiz": float(np.mean([len(l["ids_juiz"]) for l in linhas]))}
        if m != HUMANO:
            ger = [extras[(m, p)] for p in prompts if (m, p) in extras]
            r["ms_por_token"] = 1000 * float(np.mean([g["segundos"] / max(1, g["n_tokens"]) for g in ger]))
            r["parou_no_eos"] = float(np.mean([g["parou_no_eos"] for g in ger]))
            if "temperatura_aplicada" in ger[0]:
                r["temperatura_aplicada"] = float(np.mean([g["temperatura_aplicada"] for g in ger]))
            if m != BASE:
                pares = [(tabela[(m, p)]["nll"], tabela[(BASE, p)]["nll"]) for p in prompts
                         if (m, p) in tabela and tabela[(m, p)]["nll"] is not None
                         and tabela[(BASE, p)]["nll"] is not None]
                dif = np.array([a - b for a, b in pares])
                r["dif_nll_vs_t1"] = float(dif.mean())
                r["dif_nll_vs_t1_ic95"] = bootstrap_media(dif, rng)
        resumo[m] = r
    return resumo


def tabela_md(resumo: dict, rotulos: dict) -> str:
    def ic(a, b, casas=1):
        return f"[{a:.{casas}f}; {b:.{casas}f}]"
    linhas = ["| método | PPL do juiz [IC 95%] | Δ NLL vs. T = 1 [IC 95%] | rep-4 | distinct-2 | "
              "inícios repetidos | temperatura aplicada | ms/token |",
              "|---|---|---|---|---|---|---|---|"]
    for m, r in resumo.items():
        dif = (f"{r['dif_nll_vs_t1']:+.2f} {ic(*r['dif_nll_vs_t1_ic95'], casas=2)}"
               if "dif_nll_vs_t1" in r else "–")
        temp = f"{100 * r['temperatura_aplicada']:.0f}%" if "temperatura_aplicada" in r else "–"
        ms = f"{r['ms_por_token']:.0f}" if "ms_por_token" in r else "–"
        linhas.append(f"| {rotulos.get(m, m)} | {r['ppl']:.0f} {ic(*r['ppl_ic95'], casas=0)} | {dif} | "
                      f"{100 * r['rep4']:.1f}% | {r['distinct2']:.2f} | {100 * r['inicios_repetidos']:.0f}% | "
                      f"{temp} | {ms} |")
    return "\n".join(linhas)


def figura(resumo: dict, rotulos: dict, caminho) -> None:
    aplicar_estilo()
    metodos = [m for m in resumo if m != HUMANO]
    metodos.sort(key=lambda m: resumo[m]["ppl"])
    y = np.arange(len(metodos))[::-1]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 0.42 * len(metodos) + 1.6), sharey=True,
                                 gridspec_kw={"width_ratios": [1.6, 1]})
    humano = resumo[HUMANO]
    for eixo, valor in ((a1, humano["ppl"]), (a2, 100 * humano["rep4"])):
        eixo.axvline(valor, color=TINTA, lw=1, ls="--", zorder=1)
    a1.text(humano["ppl"], y[0] + 0.7, " texto humano", color=TINTA, fontsize=9, va="center")
    for yi, m in zip(y, metodos):
        r, cor = resumo[m], GRUPOS[grupo_de(m)][0]
        a1.errorbar(r["ppl"], yi, xerr=[[r["ppl"] - r["ppl_ic95"][0]], [r["ppl_ic95"][1] - r["ppl"]]],
                    fmt="o", ms=7, color=cor, ecolor=cor, elinewidth=1.4, capsize=0, mec="white", mew=1, zorder=3)
        a2.plot(100 * r["rep4"], yi, "o", ms=7, color=cor, mec="white", mew=1, zorder=3)
    a1.set_xscale("log")
    a1.set_yticks(y, [rotulos.get(m, m) for m in metodos], color=TINTA)
    a1.set_ylim(y[-1] - 0.7, y[0] + 1.2)
    a1.set_xlabel("perplexidade do juiz (Qwen2.5-0.5B), escala log; menor = mais plausível")
    a2.set_xlabel("rep-4 (%): repetição dentro da continuação")
    a1.grid(axis="y", visible=False)
    a2.grid(axis="y", visible=False)
    for g, (cor, _) in GRUPOS.items():
        a1.plot([], [], "o", color=cor, ms=7, label=g)
    a1.legend(loc="upper right", fontsize=8.5)
    fig.suptitle("E5: regras de amostragem do CALM-M, 100 prompts do WikiText-103, 64 tokens", x=0.02,
                 ha="left", fontsize=11, fontweight="bold", color=TINTA)
    fig.text(0.02, -0.02, "Barras: IC de 95% por bootstrap sobre os prompts. Linha tracejada: continuação "
             "humana real.", color=TINTA_2, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(caminho)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--entrada", default=str(PASTA / "geracoes.json"))
    args = parser.parse_args()
    inicio = time.time()
    dados = json.loads(open(args.entrada, encoding="utf-8").read())
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pasta = caminho_checkpoint("juiz")
    tok = AutoTokenizer.from_pretrained(str(pasta))
    juiz = AutoModelForCausalLM.from_pretrained(str(pasta), torch_dtype=torch.float32).to(device).eval()

    textos = {p["indice"]: p["texto"] for p in dados["prompts"]}
    alvos = [(HUMANO, p["indice"], p["referencia"]) for p in dados["prompts"]]
    alvos += [(g["metodo"], g["prompt"], g["texto"]) for g in dados["geracoes"]]
    por_geracao = []
    for i, (metodo, prompt, texto) in enumerate(alvos):
        nll, ids_c = nll_continuacao(juiz, tok, textos[prompt], texto, device)
        por_geracao.append({"metodo": metodo, "prompt": prompt, "nll": nll, "rep4": rep_n(ids_c), "ids_juiz": ids_c})
        if (i + 1) % 200 == 0:
            print(f"  {i + 1}/{len(alvos)}", flush=True)

    rotulos = {HUMANO: "humano (continuação real)", **dados["config"]["rotulos"]}
    metodos = [HUMANO] + list(dados["config"]["rotulos"])
    resumo = resumir(por_geracao, dados, metodos)
    tabela = tabela_md(resumo, rotulos)
    print(tabela)

    meta = metadados("E5: regras de amostragem do CALM (avaliação)",
                     revisao_hf={"juiz": revisao_checkpoint("juiz")}, dispositivo=device,
                     geracoes_avaliadas={"arquivo": "results/e05_amostragem/geracoes.json",
                                         "commit": dados["meta"].get("commit_repositorio"),
                                         "repositorio_modificado": dados["meta"].get("repositorio_modificado")},
                     segundos_total=time.time() - inicio)
    config = {
        "juiz": {"repositorio": "Qwen/Qwen2.5-0.5B", "pesos": "fp32", "calculo": "fp32"},
        "entrada_do_juiz": "tokens do juiz do prompt (texto) + tokens do juiz da continuação (texto), "
                           "tokenizados separadamente e concatenados; só a continuação é pontuada",
        "ppl": "exp(média sobre os prompts da NLL média por token do juiz)",
        "rep": f"rep-{N_REP} em tokens do juiz", "distinct": f"distinct-{N_DISTINTO} em tokens do juiz, por método",
        "inicios_repetidos": f"{TOKENS_INICIO} primeiros tokens do juiz",
        "bootstrap": {"reamostras": N_REAMOSTRAS, "semente": SEMENTE_BOOTSTRAP, "unidade": "prompt"},
        "base_da_comparacao": BASE,
    }
    salvar_json(PASTA / "metricas.json", {
        "meta": meta, "config": config, "por_metodo": resumo,
        "por_geracao": [{k: v for k, v in g.items() if k != "ids_juiz"} | {"tokens_juiz": len(g["ids_juiz"])}
                        for g in por_geracao]})
    salvar_texto(PASTA / "metricas.md", "\n".join([
        "# E5: métricas das regras de amostragem", "",
        f"{len(dados['prompts'])} prompts do WikiText-103 (teste), {dados['config']['novos_tokens']} tokens novos. "
        "Juiz: Qwen2.5-0.5B. Definições em `experiments/e05_amostragem/julgar.py`; números em `metricas.json`.", "",
        tabela, ""]))
    figura(resumo, rotulos, PASTA / "qualidade_repeticao.png")
    print(f"salvo em {PASTA} ({time.time() - inicio:.0f} s)")


if __name__ == "__main__":
    main()
