"""Estilo único dos gráficos do projeto.

Paleta categórica de referência, em ordem fixa (nunca reordenar nem ciclar). As três
primeiras cores passam no validador de daltonismo para todos os pares; laranja e verde-água
têm contraste < 3:1 com o fundo branco, então toda figura leva rótulos diretos ou tabela.
"""

import matplotlib as mpl

CORES = {
    "azul": "#257de0",
    "laranja": "#f47230",
    "agua": "#00b894",
    "amarelo": "#f2a600",
    "magenta": "#ee7fac",
    "verde": "#008a17",
    "violeta": "#6a4ce2",
    "vermelho": "#ec4647",
}
SERIES = list(CORES.values())

TINTA = "#191919"      # texto principal
TINTA_2 = "#666666"    # eixos, legendas, subtítulos
GRADE = "#e7e7e7"
EIXO = "#c2c2c2"
DADOS = "#b8b8b8"      # pontos de dados "de fundo"


def aplicar_estilo() -> None:
    mpl.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "axes.edgecolor": EIXO,
        "axes.labelcolor": TINTA_2,
        "axes.titlecolor": TINTA,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.grid": True,
        "grid.color": GRADE,
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": TINTA_2,
        "ytick.color": TINTA_2,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "lines.linewidth": 1.6,
        "legend.frameon": False,
        "legend.fontsize": 9,
        "legend.labelcolor": TINTA,
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
        "axes.prop_cycle": mpl.cycler(color=SERIES),
        "figure.dpi": 110,
        "savefig.dpi": 160,
        "savefig.bbox": "tight",
    })
