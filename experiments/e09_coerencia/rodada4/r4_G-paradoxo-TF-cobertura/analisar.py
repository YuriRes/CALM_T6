"""r4_G-paradoxo-TF-cobertura (N0, CPU): cobertura com n igualado × massa média, κ4, e déficit × H2_Pythia. Ver PLANO.md.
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


def razao(num, den):
    return lambda w: float((w * num).sum() / (w * den).sum()) if (w * den).sum() > 0 else np.nan


def resumo(nome, ponto, reps, alvo=None):
    o = {"ponto": ponto, "ic95": ic(reps)}
    if alvo is not None:
        o["previsto"] = alvo
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--saida", required=True)
    ap.add_argument("--B", type=int, default=5000)
    a = ap.parse_args()
    t0 = time.time()
    D = carregar()
    B = a.B
    doc = D["doc"]
    out = {"guardas": {"ids_conferem": int(D["ids_conferem"].sum()), "posicoes": int(len(doc)),
                       "meio_inicio": int(D["meio_inicio"].sum())}}
    base = D["nP"] >= 2
    nP = D["nP"].astype(float)
    covP = (D["hitsP"] >= 1).astype(float)
    covXL = p_cobre_hiper(D["KXL"], nP)
    covM = p_cobre_hiper(D["KM"], nP)
    covG = (D["hitsG"] >= 1).astype(float)
    rng = np.random.default_rng(0)
    # V5: um sorteio hipergeométrico por posição (nº de acertos entre n sorteados) → hit empírico
    def hit_emp(K):
        return np.array([float(rng.hypergeometric(int(k), int(2000 - k), int(n)) >= 1) if n >= 1 else 0.0
                         for k, n in zip(K, nP)])
    hXL, hM = hit_emp(D["KXL"]), hit_emp(D["KM"])
    variantes = {
        "V1_principal": (base, np.ones(len(doc)), covXL, covM),
        "V2_pond_nvalidas": (base, nP, covXL, covM),
        "V3_nvalidas_ge48": (D["nP"] >= 48, np.ones(len(doc)), covXL, covM),
        "V4_sem_meio_palavra": (base & ~D["meio_inicio"], np.ones(len(doc)), covXL, covM),
        "V5_hit_empirico_subamostrado": (base, np.ones(len(doc)), hXL, hM),
        "V6_nvalidas_ge56": (D["nP"] >= 56, np.ones(len(doc)), covXL, covM),
    }
    cob = {}
    for nome, (m, peso, cX, cMm) in variantes.items():
        mm = m.astype(float) * peso
        r = {}
        for rot, num, den in (("Pythia/XL", covP, cX), ("Pythia/M", covP, cMm), ("XL/M", cX, cMm)):
            p, reps = bootstrap_docs(doc, razao(mm * num, mm * den), B)
            r[rot] = resumo(rot, p, reps)
        r["n_posicoes"] = int(m.sum())
        r["cobertura_media"] = {"Pythia": float((mm * covP).sum() / mm.sum()), "XL": float((mm * cX).sum() / mm.sum()),
                                "M": float((mm * cMm).sum() / mm.sum())}
        cob[nome] = r
    # GPT-2 (n próprio): descritivo
    cob["GPT2_n_proprio"] = {"cobertura_media_GPT2": float(covG[D["nG"] >= 2].mean()),
                             "n_validas_mediana": float(np.median(D["nG"]))}
    out["cobertura"] = cob
    out["cobertura_falsifica_lt_1_3_alguma_variante"] = bool(min(cob[v]["Pythia/XL"]["ponto"] for v in variantes) < 1.3)
    out["cobertura_todas_ge_1_5_ic_exclui_1"] = bool(all(cob[v]["Pythia/XL"]["ponto"] >= 1.5 and cob[v]["Pythia/XL"]["ic95"][0] > 1
                                                       for v in variantes))
    # massa média
    pP = np.nan_to_num(D["pP"])
    bm = base.astype(float)
    mass = {}
    for rot, num, den in (("Pythia/XL", pP, D["pXL"]), ("Pythia/M", pP, D["pM"]), ("XL/M", D["pXL"], D["pM"]),
                          ("GPT2/XL", np.nan_to_num(D["pG"]), D["pXL"])):
        p, reps = bootstrap_docs(doc, razao(bm * num, bm * den), B)
        mass[rot] = resumo(rot, p, reps)
    mass["media_p_true"] = {k: float((bm * v).sum() / bm.sum()) for k, v in
                            (("Pythia", pP), ("GPT2", np.nan_to_num(D["pG"])), ("XL", D["pXL"]), ("M", D["pM"]))}
    mass["frac_p_zero"] = {"Pythia(64)": float((pP[base] == 0).mean()), "XL(2000)": float((D["pXL"][base] == 0).mean()),
                           "M(2000)": float((D["pM"][base] == 0).mean())}
    out["massa_media"] = mass
    # κ4 = Σ p_true / Σ c4
    kap = {}
    for rot, p, c in (("M", D["pM"], D["c4M"]), ("XL", D["pXL"], D["c4XL"]),
                      ("GPT2", np.nan_to_num(D["pG"]), np.nan_to_num(D["c4G"])), ("Pythia", pP, np.nan_to_num(D["c4P"]))):
        mk = (base & np.isfinite(c)).astype(float)
        pt, reps = bootstrap_docs(doc, razao(mk * p, mk * c), B)
        kap[rot] = resumo(rot, pt, reps, [0.9, 1.05])
        kap[rot]["dentro_previsto"] = bool(0.9 <= pt <= 1.05)
    out["kappa4"] = kap
    # fora do decil topo (decil topo = 10% maior c4_Pythia)
    c4P = np.nan_to_num(D["c4P"])
    lim = np.percentile(c4P[base], 90)
    fora = base & (c4P < lim)
    # empates no limite: c4P ≥ lim é o topo
    ft = fora.astype(float)
    pt, reps = bootstrap_docs(doc, razao(ft * D["pXL"], ft * pP), B)
    dec = {"definicao": "decil topo = c4_Pythia ≥ percentil 90", "limite_c4": float(lim), "n_fora": int(fora.sum()),
           "XL/Pythia_fora_topo": resumo("", pt, reps, "≤0,6 com IC<1")}
    pt2, reps2 = bootstrap_docs(doc, razao(ft * D["pM"], ft * pP), B)
    dec["M/Pythia_fora_topo"] = resumo("", pt2, reps2)
    topo = (base & ~fora).astype(float)
    pt3, reps3 = bootstrap_docs(doc, razao(topo * D["pXL"], topo * pP), B)
    dec["XL/Pythia_no_topo"] = resumo("", pt3, reps3)
    # sensibilidade: topo por max(pP, pXL) (seleciona pelo desfecho; descritivo)
    mx = np.maximum(pP, D["pXL"])
    l2 = np.percentile(mx[base], 90)
    f2 = (base & (mx < l2)).astype(float)
    pt4, reps4 = bootstrap_docs(doc, razao(f2 * D["pXL"], f2 * pP), B)
    dec["sens_topo_por_max_p_XL/Pythia_fora"] = resumo("", pt4, reps4)
    out["decil_topo"] = dec
    # (b) déficit × H2_Pythia
    fin = base & (c4P > 0)
    H2 = np.where(c4P > 0, -np.log(np.where(c4P > 0, c4P, 1)), np.nan)
    qs = np.percentile(H2[fin], [20, 40, 60, 80])
    bin_ = np.full(len(doc), -1)
    bin_[fin] = np.digitize(H2[fin], qs)                    # 0..4
    cens = base & (c4P == 0)
    bin_[cens] = 5
    H2c = np.log(np.maximum(nP * (nP - 1), 2))                           # limite inferior da H2 censurada
    eps = 1 / (2 * 2000)
    n_eps = {"XL": 0, "M": 0}

    def incl(pmod, rot, com_cens=False):
        def f(w):
            xs, ys = [], []
            for b in range(6 if com_cens else 5):
                mb = w * (bin_ == b)
                if mb.sum() == 0:
                    return np.nan
                sp, sm = (mb * pP).sum(), (mb * pmod).sum()
                if sm == 0:
                    n_eps[rot] = n_eps.get(rot, 0) + 1
                    sm = (mb * (pmod + eps)).sum()
                if sp == 0:
                    return np.nan
                ys.append(np.log(sp / sm))
                xs.append((mb * (H2c if b == 5 else np.nan_to_num(H2))).sum() / mb.sum())
            return float(np.polyfit(xs, ys, 1)[0])
        return f

    defi = {"bins_H2_quintis_limites": [float(q) for q in qs], "n_por_bin": [int((bin_ == b).sum()) for b in range(6)],
            "H2_media_por_bin": [float(np.nanmean(np.where(bin_ == b, H2 if b < 5 else H2c, np.nan))) for b in range(6)]}
    for rot, pm in (("XL", D["pXL"]), ("M", D["pM"]), ("GPT2", np.nan_to_num(D["pG"]))):
        pt, reps = bootstrap_docs(doc, incl(pm, rot), B)
        defi[f"inclinacao_{rot}_5bins"] = resumo("", pt, reps)
        pt, reps = bootstrap_docs(doc, incl(pm, rot, True), B)
        defi[f"inclinacao_{rot}_com_censurado"] = resumo("", pt, reps)
        defi[f"deficit_por_bin_{rot}"] = [float(np.log((pP * (bin_ == b)).sum() / max((pm * (bin_ == b)).sum(), 1e-12)))
                                          if (pP * (bin_ == b)).sum() > 0 else None for b in range(6)]
    defi["replicas_com_eps"] = n_eps
    x = defi["inclinacao_XL_5bins"]
    defi["leitura"] = ("cabeça/ES em multimodais" if x["ic95"][0] > 0 else "falta informação em h" if x["ic95"][1] < 0
                       else "nulo registrado (IC contém 0)")
    out["deficit_x_H2"] = defi
    # leitura resumida
    v1 = cob["V1_principal"]["Pythia/XL"]
    out["veredito"] = {
        "a_cobertura_V1": v1, "a_todas_variantes_ge_1_5_ic_gt_1": out["cobertura_todas_ge_1_5_ic_exclui_1"],
        "a_falsifica_lt_1_3": out["cobertura_falsifica_lt_1_3_alguma_variante"],
        "a_massa_Pythia/XL_ic_contem_1": bool(mass["Pythia/XL"]["ic95"][0] <= 1 <= mass["Pythia/XL"]["ic95"][1]),
        "a_kappa4_dentro": {k: kap[k]["dentro_previsto"] for k in ("M", "XL", "GPT2")},
        "a_fora_topo_XL/Pythia_le_0_6_ic_lt_1": bool(dec["XL/Pythia_fora_topo"]["ponto"] <= 0.6 and dec["XL/Pythia_fora_topo"]["ic95"][1] < 1),
        "b_leitura": defi["leitura"],
        "status": "exploratório (espiada declarada); não promove sem r4_E-cobertura-escala-holdout"}
    from calm_t6.registro import metadados, salvar_json
    salvar_json(Path(a.saida), {
        "meta": metadados("r4 G-paradoxo-TF-cobertura (N0): cobertura n-igualado × massa média; κ4; déficit × H2_Pythia",
                          segundos_total=time.time() - t0),
        "config": {"B": B, "semente_bootstrap": 0, "fontes": ["r3_C-calibracao-orcamento-M.json", "r3_E-escala-cabeca-XL.json",
                                                             "r3_E-escala-cabeca-XL_lm.json"],
                   "cobertura_calm": "1 − C(2000−K, n)/C(2000, n), n = n_validas Pythia", "eps_bin_vazio": eps},
        "resultado": out})
    print(json.dumps(out["veredito"], indent=1, ensure_ascii=False))
    print("salvo", a.saida, f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
