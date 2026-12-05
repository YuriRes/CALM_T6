"""E0.1: colapso para a média, ou por que o CALM precisa de uma cabeça GERADORA.

Bishop & Bishop (2024):
  * §4.2, eq. (4.37): quem minimiza a perda quadrática é a média condicional E[t|x].
  * §6.5.1, Fig. 6.17: no problema INVERSO (multimodal), a rede treinada com soma de
    quadrados passa "entre" os ramos e prevê valores que nunca acontecem.
  * §6.5.2: a solução do livro é a rede de densidade de mistura (MDN), por máxima
    verossimilhança.
O CALM enfrenta o mesmo problema ao prever o próximo vetor z ∈ R^128: a média de vários
vetores plausíveis decodifica para lixo. A solução dele dispensa verossimilhança: um
gerador implícito x = f(h, ε) treinado com o energy score, estritamente próprio para
0 < β < 2 (src/calm_t6/scoring_rules.py).

Este script usa os MESMOS dados do livro (x ~ U(0,1), t = x + 0,3 sen(2πx) + U(−0,1; 0,1),
trocando os papéis de x e t) e treina, com a mesma rede (3 camadas ocultas de 128, tanh) e o
mesmo número de passos:
  (a) regressão por MSE            -> média condicional
  (a') a mesma + σ_ML              -> gaussiana (MSE = verossimilhança gaussiana, §4.1.2)
  (b) MDN com 3 gaussianas (NLL)   -> solução do Bishop
  (c) gerador + energy score β = 1 -> solução do CALM
  (d) gerador + energy score β = 2 -> regra NÃO estritamente própria: só aprende a média
  (+) β = 0,5 e 1,5 para a varredura
Métricas no teste: energy score com β = 1 (régua comum; menor é melhor) e taxa de amostras
VÁLIDAS (dentro do suporte verdadeiro de p(x|t), o análogo de "o vetor decodifica para um
texto possível?"). NLL só existe para quem tem densidade explícita.

Uso: python experiments/e00_brinquedos/colapso_media.py [--passos 8000] [--sementes 0 1 2]
(cerca de 20 min em CPU com 3 sementes; a varredura de β é a parte cara)
"""

from __future__ import annotations

import argparse
import json
import math
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

from calm_t6.paths import RESULTADOS
from calm_t6.plot_style import CORES, DADOS, TINTA_2, aplicar_estilo
from calm_t6.scoring_rules import energy_score

SAIDA = RESULTADOS / "e00_brinquedos"


def g(x: torch.Tensor) -> torch.Tensor:
    return x + 0.3 * torch.sin(2 * math.pi * x)


def gerar_dados(n: int, semente: int):
    ger = torch.Generator().manual_seed(semente)
    x = torch.rand(n, 1, generator=ger)
    t = g(x) + (torch.rand(n, 1, generator=ger) * 0.2 - 0.1)
    return t, x  # problema inverso: entrada t, alvo x


def valido(entrada: torch.Tensor, alvo: torch.Tensor) -> torch.Tensor:
    """O ruído do livro é uniforme em ±0,1, então o suporte de p(x|t) é conhecido exatamente."""
    return (alvo >= 0) & (alvo <= 1) & ((entrada - g(alvo)).abs() <= 0.1)


def mlp(n_entrada: int, n_saida: int, largura: int = 128, ocultas: int = 3) -> nn.Sequential:
    camadas, n = [], n_entrada
    for _ in range(ocultas):
        camadas += [nn.Linear(n, largura), nn.Tanh()]
        n = largura
    return nn.Sequential(*camadas, nn.Linear(n, n_saida))


class Regressao(nn.Module):
    """(a) MSE. Amostrar devolve n cópias do mesmo ponto: não há incerteza."""

    def __init__(self):
        super().__init__()
        self.f = mlp(1, 1)
        self.sigma_ml = None  # preenchido depois do treino para a versão gaussiana

    def perda(self, u, v):
        return (self.f(u) - v).pow(2).mean()

    def amostrar(self, u, n):
        return self.f(u).unsqueeze(0).expand(n, -1, -1)


class RegressaoGaussiana(nn.Module):
    """(a') N(f(u), σ²_ML): a leitura probabilística da mesma rede (Bishop §4.1.2–4.1.3)."""

    def __init__(self, base: Regressao, sigma: float):
        super().__init__()
        self.base, self.sigma = base, sigma

    def amostrar(self, u, n):
        media = self.base.f(u).unsqueeze(0).expand(n, -1, -1)
        return media + self.sigma * torch.randn_like(media)

    def nll(self, u, v):
        return 0.5 * ((v - self.base.f(u)) / self.sigma).pow(2) + math.log(self.sigma) + 0.5 * math.log(2 * math.pi)


class MDN(nn.Module):
    """(b) Rede de densidade de mistura com k gaussianas (Bishop §6.5.2–6.5.3)."""

    def __init__(self, k: int = 3):
        super().__init__()
        self.k = k
        self.f = mlp(1, 3 * k)

    def _parametros(self, u):
        logit_pi, mu, log_s = self.f(u).split(self.k, dim=-1)
        return torch.log_softmax(logit_pi, dim=-1), mu, log_s.clamp(-6, 1)

    def nll(self, u, v):
        log_pi, mu, log_s = self._parametros(u)
        log_normal = -0.5 * ((v - mu) / log_s.exp()).pow(2) - log_s - 0.5 * math.log(2 * math.pi)
        return -torch.logsumexp(log_pi + log_normal, dim=-1)

    def perda(self, u, v):
        return self.nll(u, v).mean()

    def amostrar(self, u, n):
        log_pi, mu, log_s = self._parametros(u)
        comp = torch.distributions.Categorical(logits=log_pi).sample((n,)).unsqueeze(-1)  # (n, B, 1)
        mu_c = mu.unsqueeze(0).expand(n, -1, -1).gather(-1, comp)
        s_c = log_s.exp().unsqueeze(0).expand(n, -1, -1).gather(-1, comp)
        return mu_c + s_c * torch.randn_like(mu_c)


class GeradorEnergia(nn.Module):
    """(c, d) Como a cabeça do CALM: ruído uniforme em (−½, ½) + contexto -> amostra."""

    def __init__(self, beta: float, d_ruido: int = 8, n_amostras: int = 16):
        super().__init__()
        self.beta, self.d_ruido, self.n_amostras = beta, d_ruido, n_amostras
        self.f = mlp(1 + d_ruido, 1)

    def amostrar(self, u, n):
        ruido = torch.rand(n, u.shape[0], self.d_ruido) - 0.5
        return self.f(torch.cat([u.unsqueeze(0).expand(n, -1, -1), ruido], dim=-1))

    def perda(self, u, v):
        return energy_score(self.amostrar(u, self.n_amostras), v, self.beta).mean()


def treinar(modelo: nn.Module, u, v, passos: int, lote: int = 256, lr: float = 2e-3) -> nn.Module:
    otim = torch.optim.Adam(modelo.parameters(), lr=lr)            # Bishop §7.3.3
    agenda = torch.optim.lr_scheduler.CosineAnnealingLR(otim, passos)  # Bishop §7.3.2
    for _ in range(passos):
        idx = torch.randint(0, u.shape[0], (lote,))
        perda = modelo.perda(u[idx], v[idx])
        otim.zero_grad()
        perda.backward()
        otim.step()
        agenda.step()
    return modelo


@torch.no_grad()
def avaliar(modelo, u, v, n: int = 64) -> dict:
    amostras = modelo.amostrar(u, n)
    es = energy_score(amostras, v, beta=1.0)
    validade = valido(u.unsqueeze(0).expand_as(amostras), amostras).float().mean()
    saida = {"energy_score": float(es.mean()), "amostras_validas": float(validade)}
    saida["nll"] = float(modelo.nll(u, v).mean()) if hasattr(modelo, "nll") else None
    return saida


NOMES = {
    "mse": "(a) Regressão por MSE",
    "mse_gauss": "(a') MSE + σ_ML (gaussiana)",
    "mdn": "(b) MDN, 3 gaussianas (Bishop §6.5)",
    "energia_b0.5": "Gerador + energy score, β = 0,5",
    "energia_b1": "(c) Gerador + energy score, β = 1 (CALM)",
    "energia_b1.5": "Gerador + energy score, β = 1,5",
    "energia_b2": "(d) Gerador + energy score, β = 2",
}


def rodar_semente(semente: int, passos: int, u_tr, v_tr, u_te, v_te) -> tuple[dict, dict]:
    modelos = {}
    torch.manual_seed(semente)
    reg = treinar(Regressao(), u_tr, v_tr, passos)
    with torch.no_grad():
        sigma = float((reg.f(u_tr) - v_tr).pow(2).mean().sqrt())
    modelos["mse"] = reg
    modelos["mse_gauss"] = RegressaoGaussiana(reg, sigma)
    torch.manual_seed(semente)
    modelos["mdn"] = treinar(MDN(), u_tr, v_tr, passos)
    for beta in (0.5, 1.0, 1.5, 2.0):
        torch.manual_seed(semente)
        chave = f"energia_b{beta:g}"
        modelos[chave] = treinar(GeradorEnergia(beta), u_tr, v_tr, passos)
    torch.manual_seed(1000 + semente)
    metricas = {k: avaliar(m, u_te, v_te) for k, m in modelos.items()}
    return metricas, modelos


def figura(modelos: dict, u_tr, v_tr, metricas: dict, caminho) -> None:
    aplicar_estilo()
    fig, eixos = plt.subplots(2, 2, figsize=(10, 8.2), sharex=True, sharey=True)
    grade = torch.linspace(-0.1, 1.1, 500).unsqueeze(-1)
    paineis = [("mse", CORES["azul"]), ("mdn", CORES["laranja"]), ("energia_b1", CORES["agua"]),
               ("energia_b2", CORES["amarelo"])]
    torch.manual_seed(7)
    for ax, (chave, cor) in zip(eixos.flat, paineis):
        ax.scatter(u_tr[:, 0], v_tr[:, 0], s=4, color=DADOS, alpha=0.6, linewidths=0, label="dados de treino")
        with torch.no_grad():
            if chave == "mse":
                media = modelos["mse"].f(grade)[:, 0]
                sigma = modelos["mse_gauss"].sigma
                ax.fill_between(grade[:, 0], media - 2 * sigma, media + 2 * sigma, color=cor, alpha=0.12,
                                linewidth=0, label="± 2σ_ML (leitura gaussiana)")
                ax.plot(grade[:, 0], media, color=cor, linewidth=2, label="previsão = média condicional")
            else:
                amostras = modelos[chave].amostrar(grade, 6)[..., 0]
                ax.scatter(grade[:, 0].repeat(6), amostras.reshape(-1), s=5, color=cor, alpha=0.55, linewidths=0,
                           label="amostras do modelo")
        m = metricas[chave]
        ax.set_title(NOMES[chave], loc="left")
        ax.text(0.02, 0.97, f"amostras válidas: {100 * m['amostras_validas']:.0f}%\n"
                            f"energy score (β=1): {m['energy_score']:.3f}",
                transform=ax.transAxes, va="top", fontsize=9, color=TINTA_2)
        ax.legend(loc="lower right", markerscale=2.5)
        ax.set_xlim(-0.12, 1.12)
        ax.set_ylim(-0.15, 1.15)
    for ax in eixos[1]:
        ax.set_xlabel("entrada t")
    for ax in eixos[:, 0]:
        ax.set_ylabel("alvo x")
    fig.suptitle("Problema inverso do Bishop (§6.5.1): perda quadrática colapsa para a média; "
                 "regras estritamente próprias não", fontsize=11.5, x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(caminho)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--passos", type=int, default=8000)
    parser.add_argument("--sementes", type=int, nargs="+", default=[0, 1, 2])
    args = parser.parse_args()
    torch.set_num_threads(4)
    SAIDA.mkdir(parents=True, exist_ok=True)

    u_tr, v_tr = gerar_dados(2000, semente=2024)
    u_te, v_te = gerar_dados(2000, semente=2025)

    t0 = time.time()
    por_semente, modelos_0 = [], None
    for semente in args.sementes:
        metricas, modelos = rodar_semente(semente, args.passos, u_tr, v_tr, u_te, v_te)
        por_semente.append(metricas)
        modelos_0 = modelos_0 or modelos
        print(f"semente {semente}: " + ", ".join(f"{k}: válidas {100 * m['amostras_validas']:.0f}%"
                                                 for k, m in metricas.items()))

    resumo = {}
    for chave in NOMES:
        resumo[chave] = {}
        for metrica in ("energy_score", "amostras_validas", "nll"):
            valores = [s[chave][metrica] for s in por_semente if s[chave][metrica] is not None]
            if valores:
                resumo[chave][metrica] = {"media": float(np.mean(valores)),
                                          "dp": float(np.std(valores, ddof=1)) if len(valores) > 1 else None}

    figura(modelos_0, u_tr, v_tr, por_semente[0], SAIDA / "colapso_media.png")

    linhas = ["| Modelo | Energy score β=1 (↓) | Amostras válidas (↑) | NLL (↓) |", "|---|---|---|---|"]
    for chave, nome in NOMES.items():
        r = resumo[chave]

        def fmt(m, escala=1.0, casas=3):
            if m not in r:
                return "não existe (sem densidade)"
            dp = r[m]["dp"]
            return f"{escala * r[m]['media']:.{casas}f}" + (f" ± {escala * dp:.{casas}f}" if dp is not None else "")

        linhas.append(f"| {nome} | {fmt('energy_score')} | {fmt('amostras_validas', 100, 1)}% | {fmt('nll')} |")
    tabela = "\n".join(linhas)
    (SAIDA / "colapso_media.md").write_text(
        f"# E0.1: colapso para a média\n\nMédia ± desvio-padrão em {len(args.sementes)} sementes, "
        f"{args.passos} passos de Adam, 2000 pontos de treino e 2000 de teste.\n\n{tabela}\n", encoding="utf-8")
    (SAIDA / "colapso_media.json").write_text(json.dumps(
        {"config": vars(args), "resumo": resumo, "por_semente": por_semente}, indent=2, ensure_ascii=False),
        encoding="utf-8")
    print(f"\n{tabela}\n\n({time.time() - t0:.0f}s) figura e tabelas em {SAIDA}")


if __name__ == "__main__":
    main()
