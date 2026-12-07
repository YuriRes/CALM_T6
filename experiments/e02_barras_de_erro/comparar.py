"""E2: barras de erro e comparação pareada entre CALM-M, L e XL (só análise; não roda modelo).

Lê os JSONs gravados por experiments/e01_piloto/avaliar_brierlm.py em
results/e02_barras_de_erro/brierlm/ e calcula:
  * por modelo: BrierLM com as sementes 1 a 10, desvio-padrão entre sementes (ruído de Monte Carlo) e
    IC 95% por bootstrap dos 35 blocos de teste (incerteza do conjunto de teste);
  * por par de modelos: IC 95% da diferença por bootstrap PAREADO (os mesmos índices de bloco nos dois
    modelos), comparado com o IC que se obteria sorteando os blocos de forma independente;
  * só no CALM-M: o ruído de Monte Carlo com todas as sementes disponíveis.

Saídas: results/e02_barras_de_erro/comparacao.json e comparacao.png.
Uso: python experiments/e02_barras_de_erro/comparar.py
"""

from __future__ import annotations

import json
from collections import defaultdict
from itertools import combinations

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from calm_t6.brier import brierlm  # noqa: E402
from calm_t6.paths import RESULTADOS  # noqa: E402
from calm_t6.plot_style import CORES, TINTA_2, aplicar_estilo  # noqa: E402
from calm_t6.registro import metadados, salvar_json  # noqa: E402

PASTA = RESULTADOS / "e02_barras_de_erro"
ENTRADAS = PASTA / "brierlm"
BLOCK_SIZE = 8192
MODELOS = ("m", "l", "xl")
SEMENTES_PAREADAS = list(range(1, 11))       # as mesmas 10 sementes nos três modelos
BOOTSTRAP = {"n_reamostras": 10000, "semente": 0}
PAPER = {"m": 5.72, "l": 6.58, "xl": 8.53}    # Tabela 1 do paper


def carregar() -> tuple[dict, dict]:
    """Junta as sementes de todos os JSONs por (modelo, block_size). Aborta se uma semente aparecer duas vezes."""
    por_semente: dict = defaultdict(dict)
    origem: dict = defaultdict(list)
    for caminho in sorted(ENTRADAS.glob("*.json")):
        dados = json.loads(caminho.read_text(encoding="utf-8"))
        chave = (dados["config"]["modelo"], dados["config"]["block_size"])
        origem[chave].append({"arquivo": caminho.name, "commit": dados["meta"]["commit_repositorio"],
                              "repositorio_modificado": dados["meta"]["repositorio_modificado"],
                              "parametros": dados.get("parametros")})
        for s in dados["por_semente"]:
            if s["semente"] in por_semente[chave]:
                raise ValueError(f"semente {s['semente']} repetida em {chave}")
            por_semente[chave][s["semente"]] = {"brierlm": s["brierlm"], "por_bloco": np.asarray(s["por_bloco"])}
    return por_semente, origem


def bl_lote(medias: np.ndarray) -> np.ndarray:
    """BrierLM de um lote de médias (..., 4)."""
    return 100.0 * np.clip(np.prod(medias, axis=-1), 0, None) ** 0.25


def ic(valores: np.ndarray) -> list[float]:
    return [float(np.percentile(valores, 2.5)), float(np.percentile(valores, 97.5))]


def main() -> None:
    por_semente, origem = carregar()
    blocos = {}                                                        # modelo -> (35, 4), média das 10 sementes
    resumo_modelos = {}
    for m in MODELOS:
        sem = por_semente[(m, BLOCK_SIZE)]
        faltam = [s for s in SEMENTES_PAREADAS if s not in sem]
        if faltam:
            raise ValueError(f"CALM-{m.upper()} sem as sementes {faltam}")
        pb = np.stack([sem[s]["por_bloco"] for s in SEMENTES_PAREADAS])  # (10, 35, 4)
        blocos[m] = pb.mean(axis=0)
        valores_sementes = np.array([sem[s]["brierlm"] for s in SEMENTES_PAREADAS])
        resumo_modelos[m] = {
            "brierlm_agregado": brierlm(blocos[m].mean(axis=0)),
            "brier_n_agregado": blocos[m].mean(axis=0).tolist(),
            "brierlm_por_semente": valores_sementes.tolist(),
            "dp_sementes": float(valores_sementes.std(ddof=1)),
            "paper": PAPER[m],
        }
    n_blocos = blocos["m"].shape[0]

    rng = np.random.default_rng(BOOTSTRAP["semente"])
    n = BOOTSTRAP["n_reamostras"]
    idx = rng.integers(0, n_blocos, size=(n, n_blocos))                # os mesmos índices para todos (pareado)
    idx_indep = {m: rng.integers(0, n_blocos, size=(n, n_blocos)) for m in MODELOS}  # um sorteio por modelo
    reamostras = {m: bl_lote(blocos[m][idx].mean(axis=1)) for m in MODELOS}
    reamostras_indep = {m: bl_lote(blocos[m][idx_indep[m]].mean(axis=1)) for m in MODELOS}
    for m in MODELOS:
        resumo_modelos[m]["bootstrap_blocos"] = {"ic95": ic(reamostras[m]),
                                                 "erro_padrao": float(reamostras[m].std(ddof=1))}

    pares = {}
    for a, b in combinations(MODELOS, 2):
        d = reamostras[b] - reamostras[a]
        d_indep = reamostras_indep[b] - reamostras_indep[a]
        ic_p, ic_i = ic(d), ic(d_indep)
        pares[f"{b}-{a}"] = {
            "diferenca": resumo_modelos[b]["brierlm_agregado"] - resumo_modelos[a]["brierlm_agregado"],
            "diferenca_paper": PAPER[b] - PAPER[a],
            "pareado": {"ic95": ic_p, "erro_padrao": float(d.std(ddof=1)),
                        "fracao_reamostras_positivas": float((d > 0).mean())},
            "independente": {"ic95": ic_i, "erro_padrao": float(d_indep.std(ddof=1))},
            "razao_larguras_independente_sobre_pareado": (ic_i[1] - ic_i[0]) / (ic_p[1] - ic_p[0]),
            "correlacao_entre_blocos": float(np.corrcoef(bl_lote(blocos[a]), bl_lote(blocos[b]))[0, 1]),
        }

    # Ruído de Monte Carlo do CALM-M com todas as sementes disponíveis.
    sem_m = por_semente[("m", BLOCK_SIZE)]
    todas = sorted(sem_m)
    v = np.array([sem_m[s]["brierlm"] for s in todas])
    pb_todas = np.stack([sem_m[s]["por_bloco"] for s in todas]).mean(axis=0)
    ruido_mc = {
        "n_sementes": len(todas), "sementes": [todas[0], todas[-1]],
        "media": float(v.mean()), "dp": float(v.std(ddof=1)),
        "quantis_2_5_50_97_5": [float(q) for q in np.percentile(v, [2.5, 50, 97.5])],
        "min_max": [float(v.min()), float(v.max())],
        "erro_padrao_da_media_10_sementes": float(v.std(ddof=1) / np.sqrt(10)),
        "brierlm_agregado_todas": brierlm(pb_todas.mean(axis=0)),
        "bootstrap_blocos_todas": {"ic95": ic(bl_lote(pb_todas[idx].mean(axis=1))),
                                   "erro_padrao": float(bl_lote(pb_todas[idx].mean(axis=1)).std(ddof=1))},
    }

    protocolo = {}
    if ("m", 1024) in por_semente:
        s1024 = por_semente[("m", 1024)]
        protocolo["m_block_size_1024"] = {"sementes": sorted(s1024),
                                          "brierlm_por_semente": [s1024[s]["brierlm"] for s in sorted(s1024)]}

    config = {"block_size": BLOCK_SIZE, "modelos": list(MODELOS), "sementes_pareadas": SEMENTES_PAREADAS,
              "bootstrap": BOOTSTRAP, "n_blocos": n_blocos, "paper": PAPER,
              "entradas": {f"{k[0]}_bs{k[1]}": v for k, v in origem.items()}}
    salvar_json(PASTA / "comparacao.json", {"meta": metadados("e02_barras_de_erro"), "config": config,
                                            "modelos": resumo_modelos, "pares": pares, "ruido_monte_carlo_m": ruido_mc,
                                            "protocolo": protocolo})

    # Figura.
    aplicar_estilo()
    fig, eixos = plt.subplots(1, 3, figsize=(16, 4.6))
    cores = {"m": CORES["azul"], "l": CORES["laranja"], "xl": CORES["verde"]}
    ax = eixos[0]
    for i, m in enumerate(MODELOS):
        r = resumo_modelos[m]
        lo, hi = r["bootstrap_blocos"]["ic95"]
        ax.errorbar(i, r["brierlm_agregado"], yerr=[[r["brierlm_agregado"] - lo], [hi - r["brierlm_agregado"]]],
                    fmt="o", color=cores[m], capsize=6, lw=1.5, label="nosso (IC 95% dos blocos)" if i == 0 else None)
        ax.errorbar(i, r["brierlm_agregado"], yerr=1.96 * r["dp_sementes"], fmt="none", color=cores[m], lw=6,
                    alpha=0.35, label="±1,96 dp entre sementes" if i == 0 else None)
        ax.plot(i + 0.18, PAPER[m], "x", color="black", label="paper" if i == 0 else None)
    ax.set_xticks(range(len(MODELOS)), [f"CALM-{m.upper()}" for m in MODELOS])
    ax.set_ylabel("BrierLM")
    ax.set_title("BrierLM por modelo (10 sementes, 35 blocos)", fontsize=10)
    ax.legend(fontsize=8)

    ax = eixos[1]
    for j, (nome, p) in enumerate(pares.items()):
        b, a = nome.split("-")
        lo, hi = p["independente"]["ic95"]
        ax.plot([lo, hi], [j, j], color="0.7", lw=2, label="blocos independentes" if j == 0 else None)
        lo, hi = p["pareado"]["ic95"]
        ax.plot([lo, hi], [j, j], color=CORES["violeta"], lw=6, label="pareado (mesmos blocos)" if j == 0 else None)
        ax.plot(p["diferenca"], j, "o", color="black")
        ax.plot(p["diferenca_paper"], j + 0.15, "x", color="black", label="paper" if j == 0 else None)
    ax.axvline(0, color="0.5", lw=0.8, ls=":")
    ax.set_yticks(range(len(pares)), [f"{n.split('-')[0].upper()} − {n.split('-')[1].upper()}" for n in pares])
    ax.set_xlabel("diferença de BrierLM (IC 95%)")
    ax.set_title("Comparação pareada × independente", fontsize=10)
    ax.legend(fontsize=8, loc="lower right")

    ax = eixos[2]
    ax.hist(v, bins=40, color=CORES["azul"], alpha=0.8)
    ax.axvline(PAPER["m"], color="black", ls="--", lw=1, label=f"paper ({PAPER['m']})")
    ax.set_xlabel("BrierLM de uma semente")
    ax.set_title(f"CALM-M: ruído de Monte Carlo em {len(todas)} sementes", fontsize=10)
    ax.legend(fontsize=8)
    fig.suptitle("E2: barras de erro e comparação pareada (WikiText-103 teste, block_size 8192)",
                 fontsize=10, color=TINTA_2)
    fig.tight_layout()
    fig.savefig(PASTA / "comparacao.png", dpi=150)

    for m in MODELOS:
        r = resumo_modelos[m]
        print(f"CALM-{m.upper()}: {r['brierlm_agregado']:.3f} (dp sementes {r['dp_sementes']:.3f}; "
              f"IC blocos [{r['bootstrap_blocos']['ic95'][0]:.2f}; {r['bootstrap_blocos']['ic95'][1]:.2f}]; "
              f"paper {PAPER[m]})")
    for nome, p in pares.items():
        print(f"{nome}: {p['diferenca']:+.3f} pareado [{p['pareado']['ic95'][0]:+.3f}; {p['pareado']['ic95'][1]:+.3f}]"
              f" independente [{p['independente']['ic95'][0]:+.3f}; {p['independente']['ic95'][1]:+.3f}]"
              f" razão {p['razao_larguras_independente_sobre_pareado']:.1f}x; corr {p['correlacao_entre_blocos']:.3f}")
    print(f"M, {len(todas)} sementes: {ruido_mc['media']:.3f} ± {ruido_mc['dp']:.3f}; "
          f"agregado {ruido_mc['brierlm_agregado_todas']:.3f} IC {ruido_mc['bootstrap_blocos_todas']['ic95']}")


if __name__ == "__main__":
    main()
