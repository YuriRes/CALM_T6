"""r4_A-fronteira-palavra (N0, CPU): p_true e cobertura por fronteira de palavra, artefato e dígito. Ver PLANO.md.
Uso: <python do CALM_T6> analisar.py --saida resultado_n0.json [--B 5000]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
from dados_r3 import bootstrap_docs, carregar, ic, p_cobre_hiper  # noqa: E402


def S(w, x, m):
    return (w * m * x).sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--saida", required=True)
    ap.add_argument("--B", type=int, default=5000)
    a = ap.parse_args()
    t0 = time.time()
    D = carregar()
    doc, B = D["doc"], a.B
    nP = D["nP"].astype(float)
    pP = np.nan_to_num(D["pP"])
    pG = np.nan_to_num(D["pG"])
    cov = {"P": (D["hitsP"] >= 1).astype(float), "XL": p_cobre_hiper(D["KXL"], nP), "M": p_cobre_hiper(D["KM"], nP)}
    pt = {"P": pP, "XL": D["pXL"], "M": D["pM"], "G": pG}
    out = {"guardas": {"ids_conferem": f"{int(D['ids_conferem'].sum())}/{len(doc)}"}}

    def R(x1, m1, x2, m2):
        """razão de (Σx1 em m1 / n m1) sobre (Σx2 em m2 / n m2) — médias por estrato."""
        def f(w):
            a1, n1, a2, n2 = S(w, x1, m1), (w * m1).sum(), S(w, x2, m2), (w * m2).sum()
            if n1 == 0 or n2 == 0 or a2 == 0:
                return np.nan
            return float((a1 / n1) / (a2 / n2))
        return f

    def RR(xa, xb, m1, m2):
        """razão de razões [Σxa/Σxb | m1] / [Σxa/Σxb | m2]."""
        def f(w):
            d1, d2 = S(w, xb, m1), S(w, xb, m2)
            n2 = S(w, xa, m2)
            if d1 == 0 or d2 == 0 or n2 == 0:
                return np.nan
            return float((S(w, xa, m1) / d1) / (n2 / d2))
        return f

    def caixa(f):
        p, reps = bootstrap_docs(doc, f, B)
        return {"ponto": p, "ic95": ic(reps), "replicas_nan": int(np.isnan(reps).sum())}

    def analise(base, rot):
        mi = (base & D["meio_inicio"]).astype(float)
        fr = (base & ~D["meio_inicio"]).astype(float)
        o = {"n_meio_inicio": int(mi.sum()), "n_fronteira_inicio": int(fr.sum()),
             "frac_validas_pythia": {"meio": float((nP * mi).sum() / (64 * mi.sum())), "fronteira": float((nP * fr).sum() / (64 * fr.sum()))},
             "medias": {}}
        for nome, x in pt.items():
            o["medias"][f"p_true_{nome}"] = {"meio": float((x * mi).sum() / mi.sum()), "fronteira": float((x * fr).sum() / fr.sum())}
        for nome, x in cov.items():
            o["medias"][f"cob_{nome}"] = {"meio": float((x * mi).sum() / mi.sum()), "fronteira": float((x * fr).sum() / fr.sum())}
        # P1 / P2-literal: acc meio/fronteira
        for nome in ("XL", "M", "P", "G"):
            o[f"P1_acc_meio_sobre_fronteira_{nome}"] = caixa(R(pt[nome], mi, pt[nome], fr))
        # P3: razão de razões cobertura Pythia/XL (e Pythia/M)
        o["P3_RR_cob_Pythia/XL_meio_sobre_fronteira"] = caixa(RR(cov["P"], cov["XL"], mi, fr))
        o["P3_RR_cob_Pythia/M_meio_sobre_fronteira"] = caixa(RR(cov["P"], cov["M"], mi, fr))
        o["RR_ptrue_Pythia/XL_meio_sobre_fronteira"] = caixa(RR(pt["P"], pt["XL"], mi, fr))
        # P4: XL/M no estrato meio
        o["P4_cob_XL/M_meio"] = caixa(
            lambda w: float(S(w, cov["XL"], mi) / S(w, cov["M"], mi)) if S(w, cov["M"], mi) > 0 else np.nan)
        o["P4_ptrue_XL/M_meio"] = caixa(lambda w: float(S(w, pt["XL"], mi) / S(w, pt["M"], mi)) if S(w, pt["M"], mi) > 0 else np.nan)
        o["cob_XL/M_fronteira"] = caixa(lambda w: float(S(w, cov["XL"], fr) / S(w, cov["M"], fr)))
        # P2-próprio: o próprio bloco termina no meio × na fronteira
        mf = (base & D["fim_def"] & D["meio_fim"]).astype(float)
        ff = (base & D["fim_def"] & ~D["meio_fim"]).astype(float)
        o["n_meio_fim"], o["n_fronteira_fim"] = int(mf.sum()), int(ff.sum())
        for nome in ("XL", "M", "P"):
            o[f"P2_proprio_acc_fim_meio_sobre_fronteira_{nome}"] = caixa(R(pt[nome], mf, pt[nome], ff))
        o["RR_cob_Pythia/XL_fim_meio_sobre_fronteira"] = caixa(RR(cov["P"], cov["XL"], mf, ff))
        # estratos à parte: artefato, dígito
        for est in ("artefato", "digito_inicio", "digito_fim"):
            me = (base & D[est]).astype(float)
            mo = (base & ~D[est]).astype(float)
            o[est] = {"n": int(me.sum()),
                      "p_true": {k: float((x * me).sum() / max(me.sum(), 1)) for k, x in pt.items()},
                      "cob": {k: float((x * me).sum() / max(me.sum(), 1)) for k, x in cov.items()},
                      "RR_cob_Pythia/XL_estrato_sobre_resto": caixa(RR(cov["P"], cov["XL"], me, mo)),
                      "acc_XL_estrato_sobre_resto": caixa(R(pt["XL"], me, pt["XL"], mo))}
        return o

    base = D["nP"] >= 2
    out["principal_nvalidas_ge2"] = analise(base, "principal")
    out["guarda_nvalidas_ge56"] = analise(D["nP"] >= 56, "ge56")
    p = out["principal_nvalidas_ge2"]
    q = out["guarda_nvalidas_ge56"]
    rr = p["P3_RR_cob_Pythia/XL_meio_sobre_fronteira"]
    p1 = p["P1_acc_meio_sobre_fronteira_XL"]
    p2p = p["P2_proprio_acc_fim_meio_sobre_fronteira_XL"]
    out["veredito"] = {
        "P1_acc_meio/fronteira_XL_ge_1_5": bool(p1["ponto"] >= 1.5), "P1_valor": p1,
        "P2_literal_le_0_8_ic_lt_1": bool(p1["ponto"] <= 0.8 and p1["ic95"][1] < 1),
        "P2_proprio_le_0_8_ic_lt_1": bool(p2p["ponto"] <= 0.8 and p2p["ic95"][1] < 1), "P2_proprio_valor": p2p,
        "P3_RR_ge_1_5_ic_gt_1": bool(rr["ponto"] >= 1.5 and rr["ic95"][0] > 1), "P3_valor": rr,
        "P3_guarda_ge56": q["P3_RR_cob_Pythia/XL_meio_sobre_fronteira"],
        "P4_cob_XL/M_meio_ge_0_9": bool(p["P4_cob_XL/M_meio"]["ponto"] >= 0.9), "P4_valor": p["P4_cob_XL/M_meio"],
    }
    pos = out["veredito"]["P3_RR_ge_1_5_ic_gt_1"] and out["veredito"]["P4_cob_XL/M_meio_ge_0_9"]
    out["veredito"]["leitura"] = ("positivo → N1 de prompt/corte alinhados à palavra na R5" if pos
                                  else "negativo → ramo A sai da carteira com evidência (salvo leitura dos estratos à parte)")
    from calm_t6.registro import metadados, salvar_json
    salvar_json(Path(a.saida), {
        "meta": metadados("r4 A-fronteira-palavra (N0): p_true e cobertura por fronteira de palavra/artefato/dígito",
                          segundos_total=time.time() - t0),
        "config": {"B": B, "semente_bootstrap": 0, "estratos": "ver PLANO.md (só texto verdadeiro)",
                   "cobertura_calm": "1 − C(2000−K, n)/C(2000, n), n = n_validas Pythia"},
        "resultado": out})
    print(json.dumps(out["veredito"], indent=1, ensure_ascii=False))
    print("salvo", a.saida, f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
