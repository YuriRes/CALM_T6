"""r4_F-convergencia-brinquedo, etapa 0 (N0, CPU): resíduo de frac_moldes sobre a reta dos braços ES triviais (R3).
Eixos: nll_gerador (registrado; é PRECISÃO, ver PLANO), dist_sigma_mediana e distintos. Bootstrap de contextos com refit.
Também é usado pela etapa 2 (função reta_semente) para o resíduo a 16k.
Uso: python etapa0.py --saida resultado_etapa0.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
LACO = AQUI.parents[1]
D_OBJ = LACO / "fila3050/saidas/r3_F-objetivo-conjunta_bracos"
D_REC = LACO / "fila3050/saidas/r3_F-receita-posto-brinquedo_bracos"
TRIVIAIS = [("es", D_OBJ, "es_obj"), ("es", D_REC, "es_rec"), ("es_b0.5", D_OBJ, None), ("alvo_mu", D_REC, None),
            ("nx32", D_REC, None), ("ruido4", D_REC, None), ("ruido8", D_REC, None), ("ruido16", D_REC, None)]
TESTADOS = [("ar", D_OBJ), ("es_b0.25", D_OBJ), ("es_vs", D_OBJ), ("es_lse", D_OBJ), ("passos16k", D_REC)]
EIXOS = ["nll_gerador", "dist_sigma_mediana", "distintos"]
SEM = (0, 1, 2)


def carregar(b, d, s):
    return json.loads((d / f"{b}_s{s}.json").read_text())


def matriz(j, m):
    return np.array([l[m] for l in j["por_contexto"]], dtype=float)


def reta_residuo(xs_triv, ys_triv, x, y):
    b, a = np.polyfit(xs_triv, ys_triv, 1)
    return y - (a + b * x), (a, b), float(np.corrcoef(xs_triv, ys_triv)[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--saida", required=True)
    ap.add_argument("--B", type=int, default=5000)
    a = ap.parse_args()
    sys.path.insert(0, str(LACO.parent / "CALM_T6/src"))
    from calm_t6.registro import metadados, salvar_json
    # dados[(nome, s)][metrica] = vetor (64,)
    dados = {}
    for b, d, alias in TRIVIAIS + [(b, d, None) for b, d in TESTADOS]:
        nome = alias or b
        for s in SEM:
            j = carregar(b, d, s)
            dados[(nome, s)] = {m: matriz(j, m) for m in EIXOS + ["frac_moldes", "tv_conjunta", "es_val"]}
            if nome == "es_obj":
                dados[("gerador", s)] = {"frac_moldes": np.array([q["frac_moldes"] for q in j["referencia_gerador"]])}
    triv = [alias or b for b, d, alias in TRIVIAIS]
    test = [b for b, d in TESTADOS]
    C = len(dados[("es_obj", 0)]["frac_moldes"])
    rng = np.random.default_rng(12345)
    boots = [rng.integers(0, C, C) for _ in range(a.B)]
    res = {"n_contextos": C, "bracos_triviais": triv, "bracos_testados": test,
           "definicao_nll_gerador": "mean_i −log p_gerador(b_i|c) nas amostras do MODELO = H(q,p): precisão, não cobertura"}

    def estat(ix, eixo):
        out = {b: [] for b in test}
        rs, coefs = [], []
        for s in SEM:
            xt = [dados[(t, s)][eixo][ix].mean() for t in triv]
            yt = [dados[(t, s)]["frac_moldes"][ix].mean() for t in triv]
            for b in test:
                r, ab, rr = reta_residuo(xt, yt, dados[(b, s)][eixo][ix].mean(), dados[(b, s)]["frac_moldes"][ix].mean())
                out[b].append(r)
            rs.append(rr); coefs.append(ab)
        return {b: float(np.mean(v)) for b, v in out.items()}, {b: [float(x) for x in v] for b, v in out.items()}, rs, coefs

    tudo = np.arange(C)
    for eixo in EIXOS:
        pt, por_sem, rs, coefs = estat(tudo, eixo)
        bs = [estat(ix, eixo)[0] for ix in boots]
        res[eixo] = {
            "residuo_medio_sementes": pt, "residuo_por_semente": por_sem,
            "ic95_ctx": {b: [float(np.percentile([x[b] for x in bs], 2.5)), float(np.percentile([x[b] for x in bs], 97.5))] for b in test},
            "pearson_r_triviais_por_semente": [float(r) for r in rs], "reta_a_b_por_semente": [[float(x) for x in c] for c in coefs]}
        print(eixo, json.dumps(pt), json.dumps(res[eixo]["ic95_ctx"]), "r", np.round(rs, 3), flush=True)
    # CV entre contextos
    def cv(v):
        return v.std(ddof=1) / v.mean()

    def cv_razao(ix):
        ces = np.mean([cv(dados[(t, s)]["frac_moldes"][ix]) for t in ("es_obj", "es_rec") for s in SEM])
        cg = cv(dados[("gerador", 0)]["frac_moldes"][ix])
        return ces, cg, ces / cg
    ces, cg, rz = cv_razao(tudo)
    bsr = [cv_razao(ix)[2] for ix in boots]
    res["cv_contextos"] = {"cv_es": float(ces), "cv_gerador": float(cg), "razao": float(rz),
                           "ic95_ctx": [float(np.percentile(bsr, 2.5)), float(np.percentile(bsr, 97.5))]}
    # descritivos dos testados
    res["descritivos"] = {b: {m: float(np.mean([dados[(b, s)][m].mean() for s in SEM])) for m in ["frac_moldes", "tv_conjunta", "es_val"] + EIXOS}
                          for b in test + triv}
    P = res["nll_gerador"]
    prev = {"E0_1_ar_residuo_ge_0_05_ic_exclui_0": bool(P["residuo_medio_sementes"]["ar"] >= 0.05 and P["ic95_ctx"]["ar"][0] > 0),
            "E0_2_passos16k_sobre_reta": bool(P["ic95_ctx"]["passos16k"][0] <= 0 <= P["ic95_ctx"]["passos16k"][1]
                                              or abs(P["residuo_medio_sementes"]["passos16k"]) < 0.02),
            "E0_3_cv_es_ge_1_5x_gerador": bool(rz >= 1.5),
            "ar_ic_contem_0_em_todos_os_eixos": bool(all(res[e]["ic95_ctx"]["ar"][0] <= 0 <= res[e]["ic95_ctx"]["ar"][1] for e in EIXOS)),
            "ar_ic_exclui_0_positivo_em_todos_os_eixos": bool(all(res[e]["ic95_ctx"]["ar"][0] > 0 for e in EIXOS))}
    res["previsoes"] = prev
    print(json.dumps(prev), json.dumps(res["cv_contextos"]), flush=True)
    salvar_json(Path(a.saida), {"meta": metadados("r4 F-convergencia-brinquedo etapa 0: resíduo sobre a reta dos braços ES triviais (N0)", dispositivo="cpu"),
                                "config": {"fontes": [str(D_OBJ), str(D_REC)], "B": a.B, "bootstrap": "contextos (mesmos índices em braços e sementes), refit por réplica, semente 12345",
                                           "y": "frac_moldes", "eixos": EIXOS, "sementes": SEM}, "resultados": res})
    print("salvo em", a.saida)


if __name__ == "__main__":
    main()
