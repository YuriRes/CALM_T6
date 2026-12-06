"""E0.2: BrierLM, uma métrica sem verossimilhança estimada por Monte Carlo.

Brier (1950). Para uma distribuição prevista q e o resultado observado y, a versão "maior é
melhor" usada pelo CALM é

    S(q, y) = 2 q(y) − Σ_x q(x)²        (= 1 − perda de Brier).

É estritamente própria: E_{y~p}[S(q, y)] = Σ p² − ||p − q||², máxima só em q = p.
O CALM não tem q (só sabe AMOSTRAR), então usa o estimador não viesado com 2 amostras:

    Ŝ = 1[x1 = y] + 1[x2 = y] − 1[x1 = x2],    x1, x2 ~ q,    E[Ŝ] = 2q(y) − Σ q².

Bishop §14.1.1, eqs. (14.3)–(14.4): a média de L estimativas independentes é não viesada e
tem variância var[Ŝ]/L. Bishop §5.2: teoria da decisão para classificação.

Com um "vocabulário" sintético (Zipf, V = 2000), o script mostra:
  (A) S e a entropia cruzada (CE) são ambas próprias: as duas preferem T = 1 (q = p);
  (B) o estimador de 2 amostras converge, com faixa ±2σ/√L calculada exatamente;
  (C) S e CE concordam na maioria dos modelos, mas a CE explode quando o modelo dá
      probabilidade ~0 a tokens possíveis e S quase não muda (S é limitada, CE não).

Uso: python experiments/e00_brinquedos/brier_monte_carlo.py
"""

from __future__ import annotations

import json
import time

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

from calm_t6.paths import RESULTADOS
from calm_t6.plot_style import CORES, TINTA_2, aplicar_estilo
from calm_t6.registro import metadados, salvar_json

SAIDA = RESULTADOS / "e00_brinquedos"

# Especificação completa (também gravada no JSON de saída, em "config")
SEMENTE = 0
V, ZIPF_S = 2000, 1.1                     # "vocabulário" sintético: p = Zipf(s = 1,1)
TEMPERATURAS = (0.3, 3.0, 60)            # (A) grade log de T
T_DESCALIBRADO = 1.3                     # (B) modelo q = p^(1/1,3) normalizado
L_MAX = 200_000                          # (B) posições simuladas
POSICOES_WIKITEXT = 35 * 2047            # posições pontuadas na avaliação oficial (E1)
N_PERTURBADOS, N_CAUDA_CORTADA = 300, 80  # (C) tamanhos das duas famílias de modelos


def zipf(v: int, s: float) -> np.ndarray:
    p = 1.0 / np.arange(1, v + 1) ** s
    return p / p.sum()


def com_temperatura(p: np.ndarray, t: float) -> np.ndarray:
    q = p ** (1.0 / t)
    return q / q.sum()


def brier_esperado(p, q) -> float:
    return float(2 * p @ q - q @ q)


def ce_esperada(p, q) -> float:
    return float(-(p @ np.log(q)))


def variancia_estimador(p, q) -> float:
    """Var[Ŝ] exata: E[Ŝ²] = 2a + c − 2d, com a = Σpq, c = Σq², d = Σpq² (indicadores ao quadrado = eles mesmos)."""
    a, c, d = p @ q, q @ q, p @ q ** 2
    return float(2 * a + c - 2 * d - (2 * a - c) ** 2)


def main() -> None:
    inicio = time.time()
    rng = np.random.default_rng(SEMENTE)
    SAIDA.mkdir(parents=True, exist_ok=True)
    p = zipf(V, ZIPF_S)

    # (A) as duas regras são próprias
    temperaturas = np.geomspace(*TEMPERATURAS)
    s_t = [brier_esperado(p, com_temperatura(p, t)) for t in temperaturas]
    ce_t = [ce_esperada(p, com_temperatura(p, t)) for t in temperaturas]

    # (B) convergência do estimador de 2 amostras para um modelo levemente descalibrado
    q = com_temperatura(p, T_DESCALIBRADO)
    alvo, var = brier_esperado(p, q), variancia_estimador(p, q)
    l_max = L_MAX
    y = rng.choice(V, size=l_max, p=p)
    x1 = rng.choice(V, size=l_max, p=q)
    x2 = rng.choice(V, size=l_max, p=q)
    s_hat = (x1 == y).astype(float) + (x2 == y) - (x1 == x2)
    l = np.arange(1, l_max + 1)
    media_corrida = np.cumsum(s_hat) / l
    erro_rel_wikitext = 1.96 * np.sqrt(var / POSICOES_WIKITEXT) / alvo

    # (C) S x CE numa família de modelos imperfeitos
    pontos = {"perturbados": [], "cauda_cortada": []}
    for _ in range(N_PERTURBADOS):
        t = np.exp(rng.uniform(np.log(0.5), np.log(2.0)))
        ruido = np.exp(rng.normal(0, rng.uniform(0, 1.5), V))
        alfa = rng.uniform(0, 0.3)
        qq = com_temperatura(p, t) * ruido
        qq = (1 - alfa) * qq / qq.sum() + alfa / V
        pontos["perturbados"].append((ce_esperada(p, qq), brier_esperado(p, qq)))
    for _ in range(N_CAUDA_CORTADA):
        t = np.exp(rng.uniform(np.log(0.7), np.log(1.4)))
        k = int(rng.choice([20, 50, 100, 300, 800]))
        qq = com_temperatura(p, t)
        qq[k:] = 1e-12  # o modelo "esquece" a cauda: tokens possíveis com probabilidade ~0
        qq /= qq.sum()
        pontos["cauda_cortada"].append((ce_esperada(p, qq), brier_esperado(p, qq)))
    pert = np.array(pontos["perturbados"])
    todos = np.vstack([pert, np.array(pontos["cauda_cortada"])])
    rho_pert = spearmanr(-pert[:, 0], pert[:, 1]).statistic  # > 0: as duas concordam
    rho_todos = spearmanr(-todos[:, 0], todos[:, 1]).statistic

    aplicar_estilo()
    fig, eixos = plt.subplots(2, 2, figsize=(11, 8.4))
    ax = eixos[0, 0]
    ax.plot(temperaturas, s_t, color=CORES["azul"])
    ax.axvline(1.0, color=TINTA_2, linestyle=":", linewidth=1.2)
    ax.set_xscale("log")
    ax.set_title("(A1) Brier esperado: máximo em T = 1", loc="left")
    ax.set_xlabel("temperatura T do modelo (q = p^(1/T) normalizado)")
    ax.set_ylabel("E[S(q, y)]  (maior é melhor)")
    ax = eixos[0, 1]
    ax.plot(temperaturas, ce_t, color=CORES["laranja"])
    ax.axvline(1.0, color=TINTA_2, linestyle=":", linewidth=1.2)
    ax.set_xscale("log")
    ax.set_title("(A2) Entropia cruzada: mínima em T = 1", loc="left")
    ax.set_xlabel("temperatura T do modelo (q = p^(1/T) normalizado)")
    ax.set_ylabel("CE em nats  (menor é melhor)")

    ax = eixos[1, 0]
    ax.fill_between(l, alvo - 2 * np.sqrt(var / l), alvo + 2 * np.sqrt(var / l), color=CORES["azul"], alpha=0.15,
                    linewidth=0, label="± 2σ/√L (eq. 14.4)")
    ax.plot(l, media_corrida, color=CORES["azul"], linewidth=1.2, label="média de L estimativas Ŝ")
    ax.axhline(alvo, color=TINTA_2, linewidth=1, label="valor exato")
    ax.axvline(POSICOES_WIKITEXT, color=TINTA_2, linestyle=":", linewidth=1.2)
    ax.text(POSICOES_WIKITEXT * 0.92, alvo + 0.75 * (2 * np.sqrt(var / 30)), "posições do\nteste (E1)",
            ha="right", fontsize=9, color=TINTA_2)
    ax.set_xscale("log")
    ax.set_xlim(30, l_max)
    ax.set_ylim(alvo - 3 * np.sqrt(var / 30), alvo + 3 * np.sqrt(var / 30))
    ax.set_title("(B) Estimador de 2 amostras: não viesado, erro cai como 1/√L", loc="left")
    ax.set_xlabel("número de posições L")
    ax.set_ylabel("Brier estimado")
    ax.legend(loc="lower right")

    ax = eixos[1, 1]
    ax.scatter(pert[:, 0], pert[:, 1], s=14, color=CORES["azul"], alpha=0.7, linewidths=0,
               label=f"modelos perturbados (concordância ρ = {rho_pert:.2f})")
    cc = np.array(pontos["cauda_cortada"])
    ax.scatter(cc[:, 0], cc[:, 1], s=14, color=CORES["laranja"], alpha=0.8, linewidths=0,
               label="cauda cortada: CE explode, Brier não")
    ax.set_xscale("log")
    ax.set_title(f"(C) Brier x entropia cruzada (concordância com todos: ρ = {rho_todos:.2f})", loc="left")
    ax.set_xlabel("entropia cruzada esperada (nats, escala log)")
    ax.set_ylabel("Brier esperado")
    ax.legend(loc="lower right")
    fig.suptitle("Brier como regra própria e sem verossimilhança (vocabulário Zipf sintético, V = 2000)",
                 fontsize=11.5, x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(SAIDA / "brier_monte_carlo.png")
    plt.close(fig)

    resumo = {
        "B": {"brier_exato": alvo, "variancia_por_posicao": var, "dp_por_posicao": float(np.sqrt(var)),
              "posicoes_wikitext": POSICOES_WIKITEXT,
              "meia_largura_ic95_relativa_no_wikitext": float(erro_rel_wikitext),
              "posicoes_para_ic95_de_1pct": float((1.96 * np.sqrt(var) / (0.01 * alvo)) ** 2)},
        "C": {"spearman_menosCE_vs_brier_perturbados": float(rho_pert), "spearman_menosCE_vs_brier_todos": float(rho_todos),
              "ce_cauda_cortada_media": float(cc[:, 0].mean()), "brier_cauda_cortada_media": float(cc[:, 1].mean()),
              "ce_perturbados_media": float(pert[:, 0].mean()), "brier_perturbados_media": float(pert[:, 1].mean())},
        "otimo_em_T": {"brier": float(temperaturas[int(np.argmax(s_t))]), "ce": float(temperaturas[int(np.argmin(ce_t))])},
    }
    config = {
        "semente": f"numpy default_rng({SEMENTE}), um único gerador para todo o script",
        "distribuicao_verdadeira": f"p = Zipf(s = {ZIPF_S}) sobre V = {V} símbolos",
        "A_temperaturas": f"q = p^(1/T) normalizado, T em np.geomspace{TEMPERATURAS}",
        "B_estimador": {"modelo": f"q = p^(1/{T_DESCALIBRADO}) normalizado", "posicoes": L_MAX,
                        "estimador": "Ŝ = 1[x1 = y] + 1[x2 = y] − 1[x1 = x2], y ~ p, x1, x2 ~ q",
                        "faixa": "± 2·sqrt(Var[Ŝ]/L), com Var[Ŝ] exata",
                        "posicoes_wikitext": POSICOES_WIKITEXT},
        "C_familias": {
            "perturbados": {"n": N_PERTURBADOS,
                            "receita": "q = p^(1/T)·ruído, T log-uniforme em [0,5; 2]; ruído log-normal com "
                                       "σ ~ U(0; 1,5); mistura com a uniforme, α ~ U(0; 0,3)"},
            "cauda_cortada": {"n": N_CAUDA_CORTADA,
                              "receita": "q = p^(1/T), T log-uniforme em [0,7; 1,4]; todo símbolo além dos k "
                                         "mais prováveis recebe 1e−12 (antes de renormalizar), "
                                         "k em {20, 50, 100, 300, 800}"},
            "concordancia": "Spearman entre −CE e Brier esperados (> 0: as duas ordenam igual)"},
    }
    meta = metadados("E0.2: Brier como regra própria estimada por Monte Carlo",
                     segundos_total=time.time() - inicio)
    salvar_json(SAIDA / "brier_monte_carlo.json", {"meta": meta, "config": config, **resumo})
    print(json.dumps(resumo, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
