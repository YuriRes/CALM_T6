"""r5_F-beta-pequeno-16k — parte N0 (a): o es_val explica a qualidade MARGINAL e não a CONJUNTA entre as cabeças já treinadas?

Unidade = cabeça (braço × semente) já treinada no brinquedo (R3: F-objetivo-conjunta e F-receita-posto-brinquedo, 3 sementes;
R4: F-convergencia-brinquedo, semente 0). Todas com o MESMO AE (md5 b52076…) e os mesmos 64 contextos. Métricas por cabeça =
média nos 64 contextos de: es_val (ES β=1 de validação, maior é melhor → usamos perda_es = −es_val), tv_marginal, tv_conjunta,
frac_moldes, exc_mi_diag.
Previsão (3): Spearman(perda_es, tv_marginal) ≥ 0,6 e ρ parcial(perda_es, tv_conjunta | tv_marginal) com |ρ| ≤ 0,15 e IC
contendo 0. ρ parcial de Spearman = Pearson dos resíduos dos postos (regressão linear de cada posto no posto de tv_marginal).
IC: bootstrap de contextos (mesmos índices para todas as cabeças; refaz médias e postos). Nulo: permutação dos rótulos de
cabeça DENTRO de cada contexto, só na coluna es_val (destrói a ligação es_val↔cabeça, mantém a distribuição por contexto).
Robustez: tv_conjunta trocada por −frac_moldes e por exc_mi_diag; também excluindo a cabeça AR (objetivo diferente).
Uso: $PY n0_es_entre_bracos.py --saida resultado_n0_es_entre_bracos.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
LACO = AQUI.parents[1]
DIRS = {"r3_obj": LACO / "fila3050/saidas/r3_F-objetivo-conjunta_bracos",
        "r3_rec": LACO / "fila3050/saidas/r3_F-receita-posto-brinquedo_bracos",
        "r4_conv": LACO / "fila3050/saidas/r4_F-convergencia-brinquedo_bracos"}
M = ("es_val", "tv_marginal", "tv_conjunta", "frac_moldes", "exc_mi_diag")


def postos(x):
    o = np.argsort(np.argsort(x, kind="stable"), kind="stable").astype(float)
    # empates: média dos postos
    _, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    soma = np.zeros(len(cnt)); np.add.at(soma, inv, o)
    return (soma / cnt)[inv]


def spearman(a, b):
    ra, rb = postos(a), postos(b)
    return float(np.corrcoef(ra, rb)[0, 1])


def parcial(a, b, c):
    ra, rb, rc = postos(a), postos(b), postos(c)
    X = np.c_[np.ones_like(rc), rc]
    ea = ra - X @ np.linalg.lstsq(X, ra, rcond=None)[0]
    eb = rb - X @ np.linalg.lstsq(X, rb, rcond=None)[0]
    return float(np.corrcoef(ea, eb)[0, 1])


def ic(v):
    v = np.asarray(v); v = v[np.isfinite(v)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--saida", required=True)
    ap.add_argument("--B", type=int, default=5000)
    a = ap.parse_args()
    cab, arr = [], []
    for rot, d in DIRS.items():
        for f in sorted(d.glob("*_s[0-9].json")):
            j = json.loads(f.read_text())
            pc = j.get("por_contexto")
            if not pc or len(pc) != 64 or "es_val" not in pc[0]:
                continue
            if j["config"].get("rapido"):
                continue
            br = j["config"]["braco"]
            # duplicatas: o controle es da receita = es do objetivo (mesmo código/semente); na R4, es/es_b0.25/es_vs/ar s0
            # são reproduções da R3 (mesmo código/semente) -> ficam só as cabeças distintas
            if (rot == "r3_rec" and br == "es") or (rot == "r4_conv" and br in ("es", "es_b0.25", "es_vs", "ar")):
                continue
            nome = f"{rot}:{f.stem}"
            cab.append({"cabeca": nome, "braco": j["config"]["braco"], "semente": j["config"]["semente"], "dir": rot,
                        "ae": j["config"].get("ae"), **{m: float(np.mean([l[m] for l in pc])) for m in M}})
            arr.append(np.array([[l[m] for m in M] for l in sorted(pc, key=lambda l: l["ctx"])], float))
    X = np.stack(arr)                 # (cabeças, 64, métricas)
    H, C, _ = X.shape
    idx = {m: i for i, m in enumerate(M)}
    rng = np.random.default_rng(2026)

    def stats(Y, sel=None):
        mu = Y.mean(1) if sel is None else Y[:, sel].mean(1)
        pe = -mu[:, idx["es_val"]]
        out = {"rho_es_tvmarg": spearman(pe, mu[:, idx["tv_marginal"]]),
               "rho_es_tvconj": spearman(pe, mu[:, idx["tv_conjunta"]]),
               "rho_tvmarg_tvconj": spearman(mu[:, idx["tv_marginal"]], mu[:, idx["tv_conjunta"]]),
               "parcial_es_tvconj_dado_tvmarg": parcial(pe, mu[:, idx["tv_conjunta"]], mu[:, idx["tv_marginal"]]),
               "parcial_es_moldes_dado_tvmarg": parcial(pe, -mu[:, idx["frac_moldes"]], mu[:, idx["tv_marginal"]]),
               "parcial_es_excmi_dado_tvmarg": parcial(pe, mu[:, idx["exc_mi_diag"]], mu[:, idx["tv_marginal"]]),
               "parcial_es_tvmarg_dado_tvconj": parcial(pe, mu[:, idx["tv_marginal"]], mu[:, idx["tv_conjunta"]])}
        return out

    def bloco(mask_cab, rotulo):
        Y = X[mask_cab]
        obs = stats(Y)
        boots = [stats(Y, rng.integers(0, C, C)) for _ in range(a.B)]
        icb = {k: ic([b[k] for b in boots]) for k in obs}
        # nulo: permuta es_val entre cabeças dentro de cada contexto
        nulos = []
        for _ in range(2000):
            Z = Y.copy()
            for c in range(C):
                Z[:, c, idx["es_val"]] = Z[rng.permutation(Z.shape[0]), c, idx["es_val"]]
            nulos.append(stats(Z))
        pnull = {k: float(np.mean([abs(n[k]) >= abs(obs[k]) for n in nulos])) for k in obs}
        q95 = {k: float(np.percentile([abs(n[k]) for n in nulos], 95)) for k in obs}
        p = obs
        prev = {"P3a_rho_es_tvmarg_ge_0_6": bool(p["rho_es_tvmarg"] >= 0.6),
                "P3b_parcial_abs_le_0_15": bool(abs(p["parcial_es_tvconj_dado_tvmarg"]) <= 0.15),
                "P3b_parcial_ic_contem_0": bool(icb["parcial_es_tvconj_dado_tvmarg"][0] <= 0 <= icb["parcial_es_tvconj_dado_tvmarg"][1])}
        prev["P3_passa"] = bool(all(prev.values()))
        return {"rotulo": rotulo, "n_cabecas": int(Y.shape[0]), "observado": obs, "ic95_bootstrap_contextos": icb,
                "nulo_permutacao_p_bilateral": pnull, "nulo_q95_abs": q95, "previsoes": prev}

    todos = np.ones(H, bool)
    sem_ar = np.array([not c["braco"].startswith("ar") for c in cab])
    so_r3 = np.array([c["dir"] != "r4_conv" for c in cab])
    so_es1 = np.array([c["braco"] in ("es", "alvo_mu", "nx32", "passos16k", "ruido4", "ruido8", "ruido16", "es_rep8") for c in cab])
    res = {"todas": bloco(todos, "todas as cabeças"), "sem_ar": bloco(sem_ar, "sem cabeças AR"),
           "so_objetivo_es_beta1": bloco(so_es1, "só cabeças treinadas com ES β=1 puro (sem β<1, VS, LSE, AR) — robustez pós-hoc"),
           "so_r3_3_sementes": bloco(so_r3, "só R3 (braços com 3 sementes)")}
    sys.path.insert(0, str(LACO.parent / "CALM_T6/src"))
    from calm_t6.registro import metadados, salvar_json
    salvar_json(Path(a.saida), {"meta": metadados("r5 F-beta-pequeno-16k N0(a): es_val × qualidade marginal/conjunta entre cabeças do brinquedo",
                                                  dispositivo="cpu"),
                                "config": {"dirs": {k: str(v) for k, v in DIRS.items()}, "metricas": M, "B": a.B, "nulo_perm": 2000,
                                           "perda_es": "−es_val (menor é melhor)", "postos_empates": "média"},
                                "cabecas": cab, "resultados": res,
                                "aes_distintos": sorted({c["ae"] for c in cab if c["ae"]})})
    for k, v in res.items():
        print(k, v["n_cabecas"], {kk: round(vv, 3) for kk, vv in v["observado"].items()})
        print("   IC", {kk: [round(x, 3) for x in vv] for kk, vv in v["ic95_bootstrap_contextos"].items()})
        print("   p", v["nulo_permutacao_p_bilateral"], v["previsoes"])


if __name__ == "__main__":
    main()
