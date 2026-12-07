"""[backlog bk_cobertura-escala-3000] Cópia de rodada4/r4_E-cobertura-escala-holdout/analisar.py. Mudanças: --lm aceita as
3 partes (junta por (doc, j), confere sha256); acrescenta a curva de cobertura em n ∈ {2, 8, 32, 64, 128, 512, 2000}
(CALM: hipergeométrica a partir de K/2000 e prefixo empírico; LMs: prefixo das válidas, n ≤ 128), κ4 = Σ p_true / Σ c4
por modelo, e o lift com controle e o XL/L (e L/M, XL/M) pelas 3 agregações — razão de somas (Σ c4 / Σ c4_embaralhado
no estrato), geométrica (exp da média do log-lift, a do r4) e mediana do lift por posição — com bootstrap por documento.

r4_E-cobertura-escala-holdout — análise (CPU) das saídas da Spark (CALM M/L/XL) e da 3050 (Pythia-410m, GPT-2-medium).
Métricas e estratos fixados no PLANO.md antes da fila.
Uso: python3 analisar.py --calm _spark/calm-fila/r4_E-cobertura-escala-holdout.json
                         --lm _laco/fila3050/saidas/r4_E-cobertura-escala-holdout_lm.json --saida resultado.json [--B 5000]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.special import gammaln

N_CALM = 2000


def p_cobre_hiper(K, n, N=N_CALM):
    K = np.asarray(K, dtype=np.float64)
    n = np.asarray(n, dtype=np.float64)
    ok = (N - K) >= n
    lz = np.where(ok, gammaln(N - K + 1) - gammaln(np.maximum(N - K - n + 1, 1)) - gammaln(N + 1) + gammaln(N - n + 1), -np.inf)
    return np.where(K <= 0, 0.0, 1.0 - np.exp(lz))


def bootstrap(docs, f, B, semente=0):
    ud = np.unique(docs)
    idx = {d: np.where(docs == d)[0] for d in ud}
    rng = np.random.default_rng(semente)
    reps = []
    for _ in range(B):
        s = rng.choice(ud, len(ud), replace=True)
        w = np.zeros(len(docs))
        for d, c in zip(*np.unique(s, return_counts=True)):
            w[idx[d]] = c
        reps.append(f(w))
    reps = np.asarray(reps, dtype=np.float64)
    r = reps[np.isfinite(reps)]
    icv = [float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))] if len(r) else [float("nan")] * 2
    return {"ponto": f(np.ones(len(docs))), "ic95": icv,
            "replicas_invalidas": int((~np.isfinite(reps)).sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calm", required=True)
    ap.add_argument("--lm", required=True, nargs="+")
    ap.add_argument("--saida", required=True)
    ap.add_argument("--B", type=int, default=5000)
    a = ap.parse_args()
    t0 = time.time()
    C = json.load(open(a.calm))
    Ls = [json.load(open(f)) for f in a.lm]
    assert len({x["config"]["sha256_posicoes"] for x in Ls}) == 1, "partes do LM com posições diferentes"
    L = {"config": Ls[0]["config"], "por_posicao": [l for x in Ls for l in x["por_posicao"]]}
    guardas = {"sha256_calm": C["config"]["sha256_posicoes"], "sha256_lm": L["config"]["sha256_posicoes"],
               "partes_lm": len(Ls), "posicoes_lm": len(L["por_posicao"])}
    guardas["hash_igual"] = guardas["sha256_calm"] == guardas["sha256_lm"]
    assert guardas["hash_igual"], "posições diferentes entre as máquinas"
    mods = [m for m in ("m", "l", "xl") if m in C["resultado"]["modelos"]]
    por = {m: {(l["doc"], l["j"]): l for l in C["resultado"]["modelos"][m]["por_posicao"]} for m in mods}
    lmp = {(l["doc"], l["j"]): l for l in L["por_posicao"]}
    chaves = sorted(set.intersection(*[set(por[m]) for m in mods]) & set(lmp))
    guardas["posicoes_intersecao"] = len(chaves)
    guardas["cortado_timebox"] = {m: C["resultado"]["modelos"][m]["cortado_timebox"] for m in mods}
    doc = np.array([k[0] for k in chaves])
    A = {}
    for m in mods:
        A[f"p_{m}"] = np.array([por[m][k]["acc_bloco"] for k in chaves])
        A[f"K_{m}"] = np.rint(A[f"p_{m}"] * N_CALM)
        A[f"Ktok_{m}"] = np.rint(np.array([por[m][k]["acc_tok_k"] for k in chaves]) * N_CALM)
        A[f"c4_{m}"] = np.array([por[m][k]["c4"] for k in chaves])
        A[f"pick_{m}"] = np.array([np.prod(por[m][k]["ck"]) for k in chaves])
        A[f"c4e_{m}"] = np.array([por[m][k]["c4_embaralhado"] for k in chaves])
    for nome, pre in (("pythia410m", "P"), ("gpt2medium", "G")):
        o = [lmp[k][nome] for k in chaves]
        A[f"n{pre}"] = np.array([x["n_validas"] for x in o], dtype=float)
        A[f"p{pre}"] = np.array([x.get("p_hat_bloco_verdadeiro", 0.0) if x["n_validas"] > 0 else 0.0 for x in o])
        A[f"ptok{pre}"] = np.array([x.get("p_hat_tok_k", [0.0] * 4) if x["n_validas"] > 0 else [0.0] * 4 for x in o])
    nP = A["nP"]
    hitsP = np.rint(A["pP"] * nP)
    base = nP >= 2
    guardas["frac_validas_pythia"] = float(nP.sum() / (L["config"]["n"] * len(chaves)))
    guardas["frac_validas_gpt2medium"] = float(A["nG"].sum() / (L["config"]["n"] * len(chaves)))
    guardas["frac_validas_ge_0_9"] = guardas["frac_validas_pythia"] >= 0.9
    cov = {"P": (hitsP >= 1).astype(float)}
    for m in mods:
        cov[m] = p_cobre_hiper(A[f"K_{m}"], nP)
    out = {"guardas": guardas, "n_docs": int(len(np.unique(doc)))}

    def razao(x, y, msk):
        mm = msk.astype(float)
        return lambda w: float((w * mm * x).sum() / (w * mm * y).sum()) if (w * mm * y).sum() > 0 else np.nan

    def bloco_cob(msk):
        r = {"n": int(msk.sum())}
        if msk.sum() == 0:
            return r
        r["cobertura_media"] = {k: float(v[msk].mean()) for k, v in cov.items()}
        pares = [("P", "xl"), ("P", "l"), ("P", "m"), ("xl", "l"), ("l", "m"), ("xl", "m")]
        for x, y in pares:
            if x in cov and y in cov:
                r[f"{x}/{y}"] = bootstrap(doc, razao(cov[x], cov[y], msk), a.B)
        return r

    lim_val = 0.875 * L["config"]["n"]          # = 56/64 da R3; 112 com n = 128
    out["cobertura"] = {"principal": bloco_cob(base), "nvalidas_ge_0875n": bloco_cob(nP >= lim_val)}
    out["cobertura"]["nvalidas_ge_0875n"]["limiar"] = lim_val
    # massa média
    mass = {"media": {"Pythia": float(A["pP"][base].mean()), "GPT2m": float(A["pG"][base].mean()),
                      **{m: float(A[f"p_{m}"][base].mean()) for m in mods}}}
    for x, y, nome in (("pP", "p_xl", "Pythia/XL"), ("pG", "p_xl", "GPT2m/XL"), ("p_xl", "p_m", "XL/M"),
                       ("p_l", "p_m", "L/M"), ("p_xl", "p_l", "XL/L")):
        if x in A and y in A:
            mass[nome] = bootstrap(doc, razao(A[x], A[y], base), a.B)
    out["massa_media"] = mass
    # lift geométrico com controle, por estrato de Πc_k
    aa = 1.0 / (N_CALM * (N_CALM - 1))
    lg = {m: np.log((A[f"c4_{m}"] + aa) / (A[f"pick_{m}"] + aa)) - np.log((A[f"c4e_{m}"] + aa) / (A[f"pick_{m}"] + aa)) for m in mods}
    estratos = {"baixo_le_1e-6": lambda pk: pk <= 1e-6, "medio_1e-6_1e-4": lambda pk: (pk > 1e-6) & (pk <= 1e-4),
                "baixo+medio_le_1e-4": lambda pk: pk <= 1e-4, "alto_gt_1e-4": lambda pk: pk > 1e-4, "todas": lambda pk: pk >= 0}

    def lift_ctrl(m, msk):
        mm = msk.astype(float)
        return lambda w: float(np.exp((w * mm * lg[m]).sum() / (w * mm).sum())) if (w * mm).sum() > 0 else np.nan

    def razao_lift(m1, m2, msk1, msk2):
        f1, f2 = lift_ctrl(m1, msk1), lift_ctrl(m2, msk2)
        return lambda w: f1(w) / f2(w)

    lift = {}
    for est, fn in estratos.items():
        r = {}
        for m in mods:
            msk = fn(A[f"pick_{m}"])
            r[f"lift_ctrl_{m}"] = bootstrap(doc, lift_ctrl(m, msk), a.B)
            r[f"n_{m}"] = int(msk.sum())
        for m1, m2 in (("l", "m"), ("xl", "l"), ("xl", "m")):
            if m1 in mods and m2 in mods:
                r[f"{m1}/{m2}_estrato_proprio"] = bootstrap(doc, razao_lift(m1, m2, fn(A[f"pick_{m1}"]), fn(A[f"pick_{m2}"])), a.B)
                if "m" in mods:
                    mskM = fn(A["pick_m"])
                    r[f"{m1}/{m2}_estrato_do_M"] = bootstrap(doc, razao_lift(m1, m2, mskM, mskM), a.B)
        lift[est] = r
    out["lift_geometrico_ctrl"] = lift
    # déficit de cobertura por token k (Pythia/XL)
    tokd = {}
    if "xl" in mods:
        covtokP = (np.rint(A["ptokP"] * nP[:, None]) >= 1).astype(float)
        covtokX = np.stack([p_cobre_hiper(A["Ktok_xl"][:, k], nP) for k in range(4)], 1)
        for k in range(4):
            tokd[f"Pythia/XL_k{k + 1}"] = bootstrap(doc, razao(covtokP[:, k], covtokX[:, k], base), a.B)

        def dif14(w):
            mm = base.astype(float) * w
            r1 = (mm * covtokP[:, 0]).sum() / (mm * covtokX[:, 0]).sum()
            r4 = (mm * covtokP[:, 3]).sum() / (mm * covtokX[:, 3]).sum()
            return float(np.log(r1) - np.log(r4))
        tokd["log_deficit_k1_menos_k4"] = bootstrap(doc, dif14, a.B)
    out["deficit_por_token"] = tokd
    # veredito pelas previsões registradas
    cp = out["cobertura"]["principal"]
    v = {}
    if "P/xl" in cp:
        x = cp["P/xl"]
        v["1_cob_Pythia/XL_ge_1_5_ic_gt_1"] = bool(x["ponto"] >= 1.5 and x["ic95"][0] > 1)
        v["falsifica_lt_1_3_ou_ic_contem_1"] = bool(x["ponto"] < 1.3 or x["ic95"][0] <= 1)
    if "Pythia/XL" in mass:
        y = mass["Pythia/XL"]
        v["2_massa_Pythia/XL_ic_contem_1"] = bool(y["ic95"][0] <= 1 <= y["ic95"][1])
    if all(k in cp for k in ("l/m", "xl/l", "xl/m")):
        v["3_cob_M<L<XL_ic"] = bool(cp["l/m"]["ic95"][0] > 1 and cp["xl/l"]["ic95"][0] > 1)
        v["3_cob_XL/M_ge_1_4"] = bool(cp["xl/m"]["ponto"] >= 1.4)
    lb = lift.get("baixo+medio_le_1e-4", {})
    if "l/m_estrato_proprio" in lb and "xl/l_estrato_proprio" in lb:
        v["4_lift_M<L<XL_Pick_le_1e-4_ic"] = bool(lb["l/m_estrato_proprio"]["ic95"][0] > 1 and lb["xl/l_estrato_proprio"]["ic95"][0] > 1)
    if "log_deficit_k1_menos_k4" in tokd:
        v["5_deficit_k1>k4_ic"] = bool(tokd["log_deficit_k1_menos_k4"]["ic95"][0] > 0)
    out["veredito"] = v
    # ---------------- backlog: curva de cobertura em n, κ4, lift pelas 3 agregações
    NS = (2, 8, 32, 64, 128, 512, 2000)
    curva = {}
    for n in NS:
        r = {"n": n}
        for m in mods:
            r[f"calm_{m}_hiper"] = float(p_cobre_hiper(A[f"K_{m}"], np.full(len(chaves), n)).mean())
            emp = [por[m][k].get("cob_prefixo", {}).get(str(n)) for k in chaves]
            if all(e is not None for e in emp):
                r[f"calm_{m}_prefixo"] = float(np.mean(emp))
        for nome in ("pythia410m", "gpt2medium"):
            hs = [lmp[k][nome].get("hit_prefixo", {}).get(str(n)) for k in chaves]
            ok = np.array([h is not None for h in hs])
            if ok.sum():
                hv = np.array([bool(h) if h is not None else False for h in hs], float)
                r[f"{nome}_prefixo"] = float(hv[ok].mean())
                r[f"{nome}_n_posicoes"] = int(ok.sum())
                if "xl" in mods:
                    cx = p_cobre_hiper(A["K_xl"], np.full(len(chaves), n))
                    r[f"{nome}/xl"] = bootstrap(doc, razao(hv, cx, ok), a.B)
        for x, y in (("xl", "l"), ("l", "m"), ("xl", "m")):
            if x in mods and y in mods:
                cx = p_cobre_hiper(A[f"K_{x}"], np.full(len(chaves), n))
                cy = p_cobre_hiper(A[f"K_{y}"], np.full(len(chaves), n))
                r[f"{x}/{y}"] = bootstrap(doc, razao(cx, cy, np.ones(len(chaves), bool)), a.B)
        curva[str(n)] = r
    out["curva_cobertura_n"] = curva
    out["kappa4"] = {m: bootstrap(doc, razao(A[f"p_{m}"], A[f"c4_{m}"], np.ones(len(chaves), bool)), a.B) for m in mods}

    def agreg(m, msk, tipo):
        mm = msk.astype(float)
        if tipo == "somas":
            return lambda w: float((w * mm * A[f"c4_{m}"]).sum() / (w * mm * A[f"c4e_{m}"]).sum()) if (w * mm * A[f"c4e_{m}"]).sum() > 0 else np.nan
        if tipo == "geometrica":
            return lift_ctrl(m, msk)
        lv = np.exp(lg[m])
        return lambda w: float(np.median(np.repeat(lv[msk], w[msk].astype(int)))) if w[msk].sum() > 0 else np.nan

    tres = {}
    for est, fn in estratos.items():
        r = {}
        for tipo in ("somas", "geometrica", "mediana"):
            for m in mods:
                r[f"{tipo}_lift_{m}"] = bootstrap(doc, agreg(m, fn(A[f"pick_{m}"]), tipo), min(a.B, 2000) if tipo == "mediana" else a.B)
            for m1, m2 in (("xl", "l"), ("l", "m"), ("xl", "m")):
                if m1 in mods and m2 in mods:
                    f1, f2 = agreg(m1, fn(A[f"pick_{m1}"]), tipo), agreg(m2, fn(A[f"pick_{m2}"]), tipo)
                    r[f"{tipo}_{m1}/{m2}"] = bootstrap(doc, lambda w, f1=f1, f2=f2: f1(w) / f2(w), min(a.B, 2000) if tipo == "mediana" else a.B)
        tres[est] = r
    out["lift_3_agregacoes"] = tres
    rec = {"meta": {"descricao": "bk_cobertura-escala-3000: análise (base r4_E)", "segundos": time.time() - t0,
                    "fontes": {"calm": a.calm, "lm": a.lm}, "data": time.strftime("%Y-%m-%d %H:%M")},
           "config": {"B": a.B, "semente_bootstrap": 0, "pseudo_contagem_lift": aa,
                      "cobertura_calm": "1 − C(2000−K, n)/C(2000, n), n = n_validas Pythia"},
           "resultado": out}
    Path(a.saida).write_text(json.dumps(rec, indent=1, ensure_ascii=False))
    print(json.dumps({"guardas": guardas, "veredito": v}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
