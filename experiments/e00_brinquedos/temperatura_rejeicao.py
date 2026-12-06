"""E0.3: temperatura sem probabilidades, por amostragem por rejeição.

Com softmax, temperatura é trivial: p_T(x) ∝ p(x)^(1/T) (Bishop §12.3.2, eq. 12.35). O CALM
não tem p(x), só um amostrador. Para T = 1/n (n inteiro), o algoritmo exato do paper é:

    sorteie n amostras independentes; se forem TODAS iguais, aceite o valor; senão, repita.

P(aceitar x) = p(x)^n, então o que sai é p^n / Σ p^n = p_{T=1/n}: é amostragem por rejeição
(Bishop §14.1.3). O custo esperado é n / Σ_x p(x)^n sorteios = n·exp((n−1)·H_n(p)), com H_n
a entropia de Rényi de ordem n: explode quando o modelo está incerto, e no CALM o "x" é um
bloco de 4 tokens (espaço de 128k^4 valores).

O código oficial usa uma aproximação em lote (models/modeling_calm.py::temperature_sampling):
N amostras; entre os valores que aparecem >= n vezes, escolhe com peso C(contagem, n); se
nenhum aparece n vezes, tenta n−1, …, 1 (e n = 1 é T = 1). O script mede:
  (A) a versão exata reproduz p^n/Σp^n;
  (B) o custo esperado vs n, para distribuições de entropia baixa/média/alta e para um bloco
      de 4 tokens;
  (C) o viés da aproximação em lote (distância de variação total) vs N, e com que frequência
      ela "cai" para n menor.

Uso: python experiments/e00_brinquedos/temperatura_rejeicao.py
"""

from __future__ import annotations

import json
import time

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import comb

from calm_t6.paths import RESULTADOS
from calm_t6.plot_style import CORES, DADOS, TINTA_2, aplicar_estilo
from calm_t6.registro import metadados, salvar_json

SAIDA = RESULTADOS / "e00_brinquedos"

# Especificação completa (também gravada no JSON de saída, em "config")
SEMENTE = 0
A_V, A_ZIPF_S, A_N, A_ACEITAS = 1000, 1.0, 2, 200_000   # (A) rejeição exata com T = 1/2
B_V = 128_256                                           # (B) vocabulário do Llama 3
B_NS = tuple(range(1, 7))                               # (B) T = 1, 1/2, ..., 1/6
C_V, C_ZIPF_S, C_SORTEIOS = 100, 1.0, 20_000           # (C) aproximação em lote
C_NS_LOTE = (10, 20, 50, 100, 200, 500, 1000, 2000)
C_INV_TEMP = (2, 3)


def zipf(v: int, s: float) -> np.ndarray:
    p = 1.0 / np.arange(1, v + 1) ** s
    return p / p.sum()


def alvo_temperatura(p: np.ndarray, n: int) -> np.ndarray:
    q = p ** n
    return q / q.sum()


def rejeicao_exata(p: np.ndarray, n: int, m: int, rng, lote: int = 200_000) -> tuple[np.ndarray, int]:
    aceitas, sorteios, total = [], 0, 0
    while total < m:
        tentativas = rng.choice(len(p), size=(lote, n), p=p)
        ok = (tentativas == tentativas[:, :1]).all(axis=1)
        aceitas.append(tentativas[ok, 0])
        sorteios += lote * n
        total += int(ok.sum())
    return np.concatenate(aceitas)[:m], sorteios


def aproximacao_em_lote(p: np.ndarray, n: int, n_amostras: int, m: int, rng) -> tuple[np.ndarray, np.ndarray]:
    """Mesma regra de temperature_sampling(), vetorizada sobre m sorteios independentes."""
    contagens = rng.multinomial(n_amostras, p, size=m)
    escolha = np.full(m, -1)
    nivel = np.zeros(m, dtype=int)
    for k in range(n, 0, -1):
        pendentes = np.flatnonzero(escolha < 0)
        if pendentes.size == 0:
            break
        pesos = comb(contagens[pendentes], k)
        tem = pesos.sum(axis=1) > 0
        linhas = pendentes[tem]
        acumulado = np.cumsum(pesos[tem], axis=1)
        u = rng.random(linhas.size) * acumulado[:, -1]
        escolha[linhas] = (acumulado < u[:, None]).sum(axis=1)
        nivel[linhas] = k
    return escolha, nivel


def variacao_total(amostras: np.ndarray, alvo: np.ndarray) -> float:
    emp = np.bincount(amostras, minlength=len(alvo)) / len(amostras)
    return float(0.5 * np.abs(emp - alvo).sum())


def main() -> None:
    inicio = time.time()
    rng = np.random.default_rng(SEMENTE)
    SAIDA.mkdir(parents=True, exist_ok=True)

    # (A) rejeição exata com T = 1/2
    p_a = zipf(A_V, A_ZIPF_S)
    alvo_a = alvo_temperatura(p_a, A_N)
    amostras_a, sorteios_a = rejeicao_exata(p_a, A_N, A_ACEITAS, rng)
    freq_a = np.bincount(amostras_a, minlength=len(p_a)) / len(amostras_a)
    tv_a = variacao_total(amostras_a, alvo_a)

    # (B) custo esperado n / Σ p^n, vocabulário do tamanho do Llama 3
    v_tok = B_V
    ns = np.array(B_NS)
    casos = {"token, entropia baixa (Zipf s=1,6)": (zipf(v_tok, 1.6), 1),
             "token, entropia média (Zipf s=1,2)": (zipf(v_tok, 1.2), 1),
             "token, entropia alta (Zipf s=0,9)": (zipf(v_tok, 0.9), 1),
             "bloco de 4 tokens (média, independentes)": (zipf(v_tok, 1.2), 4)}
    custos = {}
    for nome, (p, potencia) in casos.items():
        custos[nome] = [float(n / (np.sum(p ** n) ** potencia)) for n in ns]

    # (C) viés da aproximação em lote
    p_c = zipf(C_V, C_ZIPF_S)
    ns_lote = list(C_NS_LOTE)
    m = C_SORTEIOS
    vies, quedas = {}, {}
    for n in C_INV_TEMP:
        alvo = alvo_temperatura(p_c, n)
        vies[n], quedas[n] = [], []
        for n_amostras in ns_lote:
            escolha, nivel = aproximacao_em_lote(p_c, n, n_amostras, m, rng)
            vies[n].append(variacao_total(escolha, alvo))
            quedas[n].append(float(np.mean(nivel < n)))
    piso = variacao_total(rng.choice(len(p_c), size=m, p=alvo_temperatura(p_c, 2)), alvo_temperatura(p_c, 2))

    aplicar_estilo()
    fig, eixos = plt.subplots(1, 3, figsize=(15, 4.6))
    ax = eixos[0]
    r = np.arange(1, 26)
    ax.plot(r, p_a[:25], color=DADOS, linestyle="--", label="p original (T = 1)")
    ax.plot(r, alvo_a[:25], color=CORES["azul"], label="alvo p²/Σp² (T = 1/2)")
    ax.scatter(r, freq_a[:25], s=36, color=CORES["laranja"], zorder=3, edgecolors="white", linewidths=1.5,
               label="rejeição exata (frequências)")
    ax.set_yscale("log")
    ax.set_title(f"(A) Rejeição exata acerta p_T (VT = {tv_a:.3f})", loc="left")
    ax.set_xlabel("posição do token no ranking")
    ax.set_ylabel("probabilidade")
    ax.legend(loc="upper right")

    ax = eixos[1]
    cores_b = [CORES["azul"], CORES["laranja"], CORES["agua"], CORES["amarelo"]]
    for (nome, valores), cor in zip(custos.items(), cores_b):
        ax.plot(ns, valores, color=cor, marker="o", markersize=5, label=nome)
    ax.set_yscale("log")
    ax.set_xticks(ns, [f"1/{n}" if n > 1 else "1" for n in ns])
    ax.set_title("(B) Custo da rejeição: n / Σ pⁿ sorteios", loc="left")
    ax.set_xlabel("temperatura T = 1/n")
    ax.set_ylabel("sorteios esperados por amostra aceita")
    ax.legend(loc="upper left", fontsize=8)

    ax = eixos[2]
    for n, cor in ((2, CORES["azul"]), (3, CORES["laranja"])):
        ax.plot(ns_lote, vies[n], color=cor, marker="o", markersize=5, label=f"aproximação em lote, T = 1/{n}")
    ax.axhline(piso, color=TINTA_2, linestyle=":", linewidth=1.2)
    ax.text(ns_lote[0], piso * 1.15, "piso de ruído (amostras exatas)", fontsize=9, color=TINTA_2)
    ax.axvline(200, color=TINTA_2, linestyle="--", linewidth=1)
    ax.text(215, 0.13, "N = 200\n(padrão do código)", fontsize=9, color=TINTA_2)
    ax.set_xscale("log")
    ax.set_title("(C) Viés da aproximação em lote vs N", loc="left")
    ax.set_xlabel("N amostras por passo")
    ax.set_ylabel("distância de variação total até p_T")
    ax.legend(loc="upper right")
    fig.suptitle("Temperatura sem probabilidades: rejeição exata, custo e aproximação do código oficial",
                 fontsize=11.5, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(SAIDA / "temperatura_rejeicao.png")
    plt.close(fig)

    resumo = {
        "A": {"variacao_total": tv_a, "sorteios_por_aceita": sorteios_a / len(amostras_a),
              "sorteios_por_aceita_teorico": float(2 / np.sum(p_a ** 2))},
        "B_custo_esperado": {nome: dict(zip([f"T=1/{n}" for n in ns], valores)) for nome, valores in custos.items()},
        "C": {"N": ns_lote, "variacao_total": {f"T=1/{n}": v for n, v in vies.items()},
              "fracao_que_caiu_para_n_menor": {f"T=1/{n}": q for n, q in quedas.items()}, "piso_de_ruido": piso},
    }
    config = {
        "semente": f"numpy default_rng({SEMENTE}), um único gerador para todo o script",
        "A_rejeicao_exata": {"p": f"Zipf(s = {A_ZIPF_S}) sobre {A_V} símbolos", "n": A_N,
                             "amostras_aceitas": A_ACEITAS,
                             "algoritmo": "sorteia n amostras; aceita se forem todas iguais (lotes de 200 mil)",
                             "metrica": "distância de variação total até p^n/Σp^n"},
        "B_custo": {"vocabulario": B_V, "n": list(B_NS),
                    "custo": "n / Σ_x p(x)^n sorteios por amostra aceita (exato, sem simulação)",
                    "casos": "token com Zipf s = 1,6 / 1,2 / 0,9; bloco de 4 tokens independentes, cada um "
                             "Zipf s = 1,2 (Σ sobre blocos = (Σ_x p(x)^n)^4)"},
        "C_aproximacao_em_lote": {"p": f"Zipf(s = {C_ZIPF_S}) sobre {C_V} símbolos", "n": list(C_INV_TEMP),
                                  "N_amostras_por_passo": list(C_NS_LOTE), "sorteios_por_ponto": C_SORTEIOS,
                                  "algoritmo": "regra do temperature_sampling oficial: entre os valores com "
                                               "contagem >= n, escolhe com peso C(contagem, n); se nenhum, "
                                               "tenta n − 1, ..., 1",
                                  "piso_de_ruido": "variação total de C_SORTEIOS amostras exatas de p^2/Σp^2"},
    }
    meta = metadados("E0.3: temperatura por amostragem com rejeição", segundos_total=time.time() - inicio)
    salvar_json(SAIDA / "temperatura_rejeicao.json", {"meta": meta, "config": config, **resumo})
    print(json.dumps(resumo, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
