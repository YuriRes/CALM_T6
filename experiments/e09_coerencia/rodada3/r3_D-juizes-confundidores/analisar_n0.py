"""r3_D-juizes-confundidores (N0, CPU): os confundidores superficiais explicam a escolha do juiz da rodada 2?
Logística ponderada (empate = meia observação de cada lado), interceptos por conjunto + efeito fixo de juiz + Δconfundidores
(braço − referência, padronizados); preferência ajustada = σ(intercepto) médio entre juízes; IC por bootstrap por prompt.
Ver PLANO.md.  Uso: CALM_T6/.venv/bin/python analisar_n0.py [--saida resultado_n0.json] [--nb 1000]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

AQUI = Path(__file__).resolve().parent
EXP = AQUI.parents[2]
sys.path.insert(0, str(AQUI))

import numpy as np  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

from confund import NOMES, feats  # noqa: E402
from calm_t6.registro import metadados, salvar_json  # noqa: E402

J = EXP / "_laco/rodada2/julgamento"
BRACO = {"H-P": ("humano", "pythia_p09"), "P-XL": ("pythia_p09", "calm_xl"), "P-M": ("pythia_p09", "calm_m_oficial"),
         "XL-M": ("calm_xl", "calm_m_oficial"), "D-centroide-oficial": ("centroide", "calm_m_oficial"),
         "D-medoide-oficial": ("medoide", "calm_m_oficial"), "D-pen0.5-oficial": ("pen_0.5", "calm_m_oficial"),
         "D-pen1-oficial": ("pen_1", "calm_m_oficial"), "CTRL-humano-loop": ("humano", "loop_sintetico")}


def wilson(k, n, z=1.96):
    if n == 0:
        return [float("nan")] * 2
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [float(c - h), float(c + h)]


def sig(x):
    return 1 / (1 + np.exp(-np.clip(x, -50, 50)))


def ajustar(X, y, w, l2=1e-2, sem_pen=()):
    def f(b):
        z = X @ b
        ll = w * (y * z - np.logaddexp(0, z))
        pen = l2 * np.sum(np.delete(b, list(sem_pen)) ** 2) if l2 else 0
        return -ll.sum() + pen

    def g(b):
        z = X @ b
        gr = -(X.T @ (w * (y - sig(z))))
        pb = 2 * l2 * b
        pb[list(sem_pen)] = 0
        return gr + pb
    return minimize(f, np.zeros(X.shape[1]), jac=g, method="L-BFGS-B").x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--saida", default=str(AQUI / "resultado_n0.json"))
    ap.add_argument("--nb", type=int, default=1000)
    args = ap.parse_args()
    t0 = time.time()
    textos = {json.loads(l)["id"]: json.loads(l) for l in (J / "textos.jsonl").read_text().splitlines()}
    gab = json.loads((J / "_chave/gabarito.json").read_text())["gabarito"]
    notas = json.loads((J / "notas_juizes.json").read_text())
    rows = []
    for jz, nj in enumerate(notas):
        for x in nj["julgamentos"]:
            g, t = gab[x["id"]], textos[x["id"]]
            if g["conjunto"] == "CTRL-identico":
                rows.append({"id": x["id"], "conjunto": g["conjunto"], "juiz": jz, "escolha": x["escolha"], "coerencia": x["coerencia"],
                             "pid": g["prompt_id"], "y": None, "d": np.zeros(len(NOMES))})
                continue
            braco, ref = BRACO[g["conjunto"]]
            lado_braco = "A" if g["A"] == braco else "B"
            assert g["A" if lado_braco == "B" else "B"] == ref, (g, braco, ref)
            fa, fb = feats(t["texto_A"]), feats(t["texto_B"])
            fbr, fre = (fa, fb) if lado_braco == "A" else (fb, fa)
            y = 0.5 if x["escolha"] == "empate" else float(x["escolha"] == lado_braco)
            rows.append({"id": x["id"], "conjunto": g["conjunto"], "juiz": jz, "escolha": x["escolha"], "coerencia": x["coerencia"],
                         "pid": g["prompt_id"], "y": y, "d": np.array([fbr[k] - fre[k] for k in NOMES]),
                         "f_braco": fbr, "f_ref": fre})
    exp = [r for r in rows if r["y"] is not None and not r["conjunto"].startswith("CTRL")]
    D = np.array([r["d"] for r in exp])
    sd = D.std(0); sd[sd == 0] = 1
    conj = sorted({r["conjunto"] for r in exp})

    def matriz(rs, com_conj=True):
        Z = np.array([r["d"] for r in rs]) / sd
        cols = []
        if com_conj:
            cols.append(np.array([[r["conjunto"] == c for c in conj] for r in rs], float))
        cols.append(np.array([[r["juiz"] == 1] for r in rs], float))
        cols.append(Z)
        return np.hstack(cols)

    def expandir(rs):
        X = matriz(rs)
        y = np.array([r["y"] for r in rs])
        # empate -> duas linhas (y=1, y=0) com peso 0,5
        Xe = np.vstack([X, X]); ye = np.concatenate([np.where(y == 0.5, 1, y), np.where(y == 0.5, 0, y)])
        we = np.concatenate([np.where(y == 0.5, 0.5, 1.0), np.where(y == 0.5, 0.5, 0.0)])
        return Xe, ye, we

    def pref_ajustada(rs):
        Xe, ye, we = expandir(rs)
        b = ajustar(Xe, ye, we, sem_pen=range(len(conj) + 1))
        out = {}
        for i, c in enumerate(conj):
            if any(r["conjunto"] == c for r in rs):
                out[c] = float(0.5 * (sig(b[i]) + sig(b[i] + b[len(conj)])))
        return out, b

    def pref_bruta(rs):
        out = {}
        for c in conj:
            ys = [r["y"] for r in rs if r["conjunto"] == c]
            if ys:
                out[c] = float(np.mean(ys))
        return out

    estratos = {"todos": exp, "coerencia_le_1": [r for r in exp if r["coerencia"] <= 1],
                "coerencia_ge_2": [r for r in exp if r["coerencia"] >= 2]}
    pids = sorted({r["pid"] for r in exp})
    rng = np.random.default_rng(0)
    res = {}
    for nome, rs in estratos.items():
        pa, b = pref_ajustada(rs)
        pb = pref_bruta(rs)
        boots_a, boots_b = {c: [] for c in conj}, {c: [] for c in conj}
        por_pid = {p: [r for r in rs if r["pid"] == p] for p in pids}
        for _ in range(args.nb):
            amostra = []
            for p in rng.choice(pids, len(pids)):
                amostra += por_pid[p]
            if not amostra:
                continue
            a_, _ = pref_ajustada(amostra)
            b_ = pref_bruta(amostra)
            for c in conj:
                if c in a_:
                    boots_a[c].append(a_[c]); boots_b[c].append(b_[c])
        res[nome] = {"n_julgamentos": len(rs),
                     "coef_confundidores_padronizados": dict(zip(NOMES, b[len(conj) + 1:].round(4).tolist())),
                     "efeito_juiz2": float(b[len(conj)]),
                     "por_conjunto": {c: {"n": sum(r["conjunto"] == c for r in rs), "pref_bruta": pb.get(c),
                                          "ic95_bruta": [float(np.percentile(boots_b[c], 2.5)), float(np.percentile(boots_b[c], 97.5))] if len(boots_b[c]) > 20 else None,
                                          "pref_ajustada": pa.get(c),
                                          "ic95_ajustada": [float(np.percentile(boots_a[c], 2.5)), float(np.percentile(boots_a[c], 97.5))] if len(boots_a[c]) > 20 else None}
                                      for c in conj}}
        print(nome, {c: (round(v["pref_bruta"] or -1, 3), round(v["pref_ajustada"] or -1, 3), v["ic95_ajustada"] and np.round(v["ic95_ajustada"], 3).tolist())
                     for c, v in res[nome]["por_conjunto"].items()}, flush=True)

    # Δrep4 prevê a escolha (sem empates, |Δrep4| > 0)
    def acerto_rep4(rs):
        ok = [r for r in rs if r["y"] in (0.0, 1.0) and abs(r["d"][0]) > 0]
        k = sum((r["y"] == 1.0) == (r["d"][0] < 0) for r in ok)
        return {"n": len(ok), "frac_escolhe_menos_repetitivo": k / max(len(ok), 1), "wilson": wilson(k, len(ok))}
    rep4_prev = {nome: acerto_rep4(rs) for nome, rs in estratos.items()}
    rep4_prev["por_conjunto_coerencia_le_1"] = {c: acerto_rep4([r for r in estratos["coerencia_le_1"] if r["conjunto"] == c]) for c in conj}

    # validação cruzada deixando um conjunto fora: só confundidores (sem interceptos de conjunto, sem intercepto: simétrico)
    def cv(rs):
        out = {}
        tot_k = tot_n = 0
        for c in conj:
            tr = [r for r in rs if r["conjunto"] != c]
            te = [r for r in rs if r["conjunto"] == c and r["y"] in (0.0, 1.0)]
            if not te:
                continue
            Xtr = np.array([r["d"] for r in tr]) / sd
            ytr = np.array([r["y"] for r in tr])
            Xe = np.vstack([Xtr, Xtr]); ye = np.concatenate([np.where(ytr == 0.5, 1, ytr), np.where(ytr == 0.5, 0, ytr)])
            we = np.concatenate([np.where(ytr == 0.5, 0.5, 1.0), np.where(ytr == 0.5, 0.5, 0.0)])
            b = ajustar(Xe, ye, we)
            z = (np.array([r["d"] for r in te]) / sd) @ b
            # previsão: escolhe braço se z > 0; empate de z (=0) conta meio acerto
            acc = [(1.0 if (zz > 0) == (r["y"] == 1.0) else 0.0) if zz != 0 else 0.5 for zz, r in zip(z, te)]
            out[c] = {"n": len(te), "acuracia": float(np.mean(acc))}
            tot_k += sum(acc); tot_n += len(te)
        out["agregado"] = {"n": tot_n, "acuracia": tot_k / max(tot_n, 1), "wilson": wilson(round(tot_k), tot_n)}
        return out
    cvres = {nome: cv(rs) for nome, rs in estratos.items()}

    # âncoras: idênticos (empates?) e humano x loop previsto pelo modelo de confundidores (ajustado nos experimentais)
    Xe, ye, we = expandir(exp)
    bfull = ajustar(Xe, ye, we, sem_pen=range(len(conj) + 1))
    loops = [r for r in rows if r["conjunto"] == "CTRL-humano-loop"]
    zl = (np.array([r["d"] for r in loops]) / sd) @ bfull[len(conj) + 1:]
    ident = [r for r in rows if r["conjunto"] == "CTRL-identico"]
    ancoras = {"identicos_empate": f"{sum(r['escolha'] == 'empate' for r in ident)}/{len(ident)}",
               "humano_loop_juiz_escolhe_humano": f"{sum(r['y'] == 1.0 for r in loops)}/{len(loops)}",
               "humano_loop_modelo_confundidores_preve_humano": f"{int((zl > 0).sum())}/{len(loops)}"}

    pen = res["todos"]["por_conjunto"]["D-pen0.5-oficial"]; xlm = res["todos"]["por_conjunto"]["XL-M"]
    pxl = res["todos"]["por_conjunto"]["P-XL"]
    prev = {"rep4_preve_ge_75pc_coerencia_le_1": {**rep4_prev["coerencia_le_1"], "cumpre": rep4_prev["coerencia_le_1"]["frac_escolhe_menos_repetitivo"] >= 0.75},
            "pen0.5_ajustada_ic_contem_0_5": {"pref": pen["pref_ajustada"], "ic95": pen["ic95_ajustada"],
                                              "cumpre": pen["ic95_ajustada"][0] <= 0.5 <= pen["ic95_ajustada"][1]},
            "XL_M_ajustada_ic_exclui_0_5": {"pref": xlm["pref_ajustada"], "ic95": xlm["ic95_ajustada"], "cumpre": xlm["ic95_ajustada"][0] > 0.5},
            "coerencia_ge_2_confundidores_explicam_lt_55pc": {**cvres["coerencia_ge_2"]["agregado"],
                                                             "cumpre": cvres["coerencia_ge_2"]["agregado"]["acuracia"] < 0.55},
            "pythia_xl_sobrevive": {"pref": pxl["pref_ajustada"], "ic95": pxl["ic95_ajustada"]}}
    def _c(o):
        return o.item() if hasattr(o, "item") else o.tolist() if hasattr(o, "tolist") else str(o)
    limpa = lambda x: json.loads(json.dumps(x, default=_c))
    salvar_json(Path(args.saida), limpa({
        "meta": metadados("r3 D-juizes-confundidores N0: confundidores superficiais × escolha do juiz (julgamento r2)",
                          id="r3_D-juizes-confundidores", segundos=time.time() - t0),
        "config": {"fontes": [str(p.relative_to(EXP)) for p in (J / "textos.jsonl", J / "notas_juizes.json", J / "_chave/gabarito.json")],
                   "confundidores": NOMES, "padronizacao_sd": dict(zip(NOMES, sd.tolist())),
                   "modelo": "logística ponderada (empate = 0,5 em cada sentido), interceptos por conjunto + juiz2 + Δconf/sd; L2 1e-2 só nos Δ",
                   "aproximacao": "statsmodels ausente: efeito misto juiz/prompt aproximado por efeito fixo de juiz + bootstrap por prompt",
                   "bootstrap": f"por prompt, {args.nb}", "coerencia": "nota dada pelo juiz no item (estratos ≤1 e ≥2)"},
        "preferencias": res, "rep4_preve_escolha": rep4_prev, "validacao_cruzada_deixa_conjunto_fora": cvres,
        "ancoras": ancoras, "previsoes": prev}))
    print(json.dumps({"rep4": rep4_prev["coerencia_le_1"], "cv": {k: v["agregado"] for k, v in cvres.items()}, "ancoras": ancoras,
                      "previsoes": prev}, indent=1, ensure_ascii=False, default=float))


if __name__ == "__main__":
    main()
