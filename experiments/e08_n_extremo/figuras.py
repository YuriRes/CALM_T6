"""Figura do E8 a partir de results/e08_n_extremo/geracao_<modelo>.json (sem rodar modelo).

Saída: results/e08_n_extremo/n_extremo.png. Quatro painéis em função de N (escala log): perplexidade
GPT-2, passos em que a temperatura não atuou (fallback), distinct-2 e repetição de 4-gramas.
Uso: python experiments/e08_n_extremo/figuras.py
"""

from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from calm_t6.paths import RESULTADOS  # noqa: E402
from calm_t6.plot_style import CORES, TINTA_2, aplicar_estilo  # noqa: E402

PASTA = RESULTADOS / "e08_n_extremo"


def main() -> None:
    aplicar_estilo()
    dados = {m: json.loads((PASTA / f"geracao_{m}.json").read_text(encoding="utf-8"))
             for m in ("m", "l", "xl") if (PASTA / f"geracao_{m}.json").exists()}
    fig, eixos = plt.subplots(1, 4, figsize=(18, 4.4))
    estilos = {"m": (CORES["azul"], "o"), "l": (CORES["laranja"], "^"), "xl": (CORES["verde"], "v")}
    for m, d in dados.items():
        cor, marcador = estilos[m]
        for inv_temp, ls in ((2, "-"), (3, "none"), (4, "none")):
            regras = sorted([r for r in d["resumo"] if r.startswith(f"T=1/{inv_temp} ")],
                            key=lambda r: int(r.split("N=")[1]))
            if not regras:
                continue
            n = [int(r.split("N=")[1]) for r in regras]
            rr = [d["resumo"][r] for r in regras]
            rot = f"CALM-{m.upper()}, T = 1/{inv_temp}"
            mk = {2: marcador, 3: "s", 4: "D"}[inv_temp]
            mfc = cor if inv_temp == 2 else "white"
            eixos[0].plot(n, [x["ppl_gpt2_geometrica"] for x in rr], marker=mk, ls=ls, color=cor, mfc=mfc, label=rot)
            eixos[1].plot(n, [100 * x["fallback_total"] for x in rr], marker=mk, ls=ls, color=cor, mfc=mfc, label=rot)
            eixos[2].errorbar(n, [x["distinct_2"]["media"] for x in rr], yerr=[x["distinct_2"]["dp"] for x in rr],
                              marker=mk, ls=ls, color=cor, mfc=mfc, capsize=3, label=rot)
            eixos[3].plot(n, [100 * x["repeticao_4gramas"]["media"] for x in rr], marker=mk, ls=ls, color=cor,
                          mfc=mfc, label=rot)
        if "T=1" in d["resumo"]:
            eixos[0].axhline(d["resumo"]["T=1"]["ppl_gpt2_geometrica"], color=cor, ls=":", lw=1,
                             label=f"CALM-{m.upper()}, T = 1 (1 amostra)")
    humano = next((d["config"].get("ppl_gpt2_referencia_humana_geometrica") for d in dados.values()), None)
    if humano:
        eixos[0].axhline(humano, color="black", ls="--", lw=1, label="texto humano (continuação real)")
    titulos = ["perplexidade GPT-2 (média geométrica)", "passos em que a temperatura não atuou (%)",
               "distinct-2 entre as 4 continuações", "repetição de 4-gramas (%)"]
    for ax, t in zip(eixos, titulos):
        ax.set_xscale("log")
        ax.set_xlabel("N, amostras da cabeça por passo (escala log)")
        ax.set_title(t, fontsize=10)
        ax.legend(fontsize=7)
    eixos[0].set_yscale("log")
    fig.suptitle("E8: o texto do CALM melhora com N? (5 prompts do E1c × 4 continuações × 64 tokens)",
                 fontsize=10, color=TINTA_2)
    fig.tight_layout()
    fig.savefig(PASTA / "n_extremo.png", dpi=150)
    print("figura em", PASTA / "n_extremo.png")


if __name__ == "__main__":
    main()
