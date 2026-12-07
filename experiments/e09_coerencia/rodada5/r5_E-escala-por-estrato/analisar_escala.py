"""r5_E-escala-por-estrato — análise (N0 com M/XL do r4; final com M/L/XL re-pontuados).

Uso N0:    python analisar_escala.py --saida resultado_n0.json
Uso final: chamado por pontuar_escala.py com med (dict gerador -> {(doc,j): mediana}).
Estratos: S1 (p_Pythia-1b do bloco verdadeiro), S2 (p̂ Pythia-410m/GPT-2 em 64 amostras), S0 (c4 do XL, só reprodução).
Pesos IPW pelo sorteio estratificado por c4 do XL (população em r3_E-escala-cabeca-XL.json).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
EXP = AQUI.parents[2]
R4_3050 = EXP / "_laco/fila3050/saidas/r4_C-vazamento-reverso.json"
R3_LM = EXP / "_laco/fila3050/saidas/r3_E-escala-cabeca-XL_lm.json"
R3_XL = EXP / "_spark/calm-fila/r3_E-escala-cabeca-XL.json"
ESTR_XL = (("aberta", 0.0, 1e-3), ("intermediaria", 1e-3, 0.05), ("topo", 0.05, 2.0))
NOMES = ("aberta", "intermediaria", "topo")


def estrato_p(p):
    if not np.isfinite(p):
        return None
    return "aberta" if p < 1e-3 else ("intermediaria" if p < 0.05 else "topo")


def carregar_base():
    r4 = json.load(open(R4_3050))["por_posicao"]
    lm = {(l["doc"], l["j"]): l for l in json.load(open(R3_LM))["por_posicao"]}
    xl = json.load(open(R3_XL))["por_posicao"]
    pop = {n: sum(lo <= l["c4"] < hi for l in xl) for n, lo, hi in ESTR_XL}
    amostra = {n: sum(l["estrato"] == n for l in r4) for n in NOMES}
    linhas = []
    for l in r4:
        k = (l["doc"], l["j"])
        p1 = math.exp(l["med_verdadeiro"]) if l["med_verdadeiro"] is not None else float("nan")
        a = lm[k]
        p2 = 0.5 * (a["pythia410m"]["p_hat_bloco_verdadeiro"] + a["gpt2"]["p_hat_bloco_verdadeiro"])
        s2 = "aberta" if p2 == 0 else ("topo" if p2 >= 0.05 else "intermediaria")
        linhas.append({"doc": l["doc"], "j": l["j"], "S0": l["estrato"], "S1": estrato_p(p1), "S2": s2,
                       "p_ref_pythia1b": p1, "p_hat_lm": p2, "w": pop[l["estrato"]] / amostra[l["estrato"]],
                       "med": {g: l[f"med_{g}"] for g in ("m", "xl", "pythia410m", "gpt2medium", "verdadeiro")},
                       "oov": {g: l[f"oov_{g}"] for g in ("m", "xl", "pythia410m", "gpt2medium")}})
    return linhas, {"populacao_c4_xl": pop, "amostra_c4_xl": amostra}


class Boot:
    def __init__(self, docs, B, semente=0):
        u, inv = np.unique(docs, return_inverse=True)
        rng = np.random.default_rng(semente)
        self.W = np.zeros((B, len(u)))
        for r in range(B):
            np.add.at(self.W[r], rng.integers(0, len(u), len(u)), 1)
        self.inv, self.nu = inv, len(u)

    def somas(self, x):
        return self.W @ np.bincount(self.inv, weights=x, minlength=self.nu)


def analisar(linhas, med, geradores, B=5000, oov=None):
    """med: gerador -> array alinhado com linhas (nan = fora). Devolve dict por esquema × pesos."""
    docs = np.array([l["doc"] for l in linhas])
    bt = Boot(docs, B)
    w_ipw = np.array([l["w"] for l in linhas])
    pares = [(a, b) for i, a in enumerate(geradores) for b in geradores[i + 1:]]
    for g in ("pythia410m", "verdadeiro"):
        if g in med:
            pares += [(x, g) for x in geradores]
    out = {}
    for esq in ("S1", "S2", "S0"):
        est = np.array([l[esq] for l in linhas], dtype=object)
        for nome_w, w in (("ipw", w_ipw), ("sem_pesos", np.ones(len(linhas)))):
            r = {}
            difs = {}
            for e in NOMES:
                m = est == e
                re_ = {"n": int(m.sum()), "n_efetivo_kish": float(w[m].sum() ** 2 / max((w[m] ** 2).sum(), 1e-12))}
                for a, b in pares:
                    d = med[b if False else a] - med[b]
                    ok = m & np.isfinite(d)
                    ww = w * ok
                    dd = np.nan_to_num(d)
                    num, den = bt.somas(ww * dd), bt.somas(ww)
                    reps = num / den
                    pt = float((ww * dd).sum() / ww.sum()) if ww.sum() > 0 else float("nan")
                    re_[f"{a}-{b}"] = {"ponto": pt, "ic95": [float(np.nanpercentile(reps, 2.5)), float(np.nanpercentile(reps, 97.5))],
                                       "n": int(ok.sum())}
                    difs[(e, a, b)] = (num, den, pt)
                for g in geradores + [x for x in ("pythia410m", "verdadeiro") if x in med]:
                    ok = m & np.isfinite(med[g])
                    re_[f"media_{g}"] = float((w * ok * np.nan_to_num(med[g])).sum() / max((w * ok).sum(), 1e-12))
                r[e] = re_
            # interação I = (xl−m)_topo − (xl−m)_aberto  (e com L, quando houver)
            inter = {}
            for a, b in [(x, y) for x, y in pares if y in geradores]:
                if ("topo", a, b) in difs and ("aberta", a, b) in difs:
                    nt, dt, pt_t = difs[("topo", a, b)]
                    na, da, pt_a = difs[("aberta", a, b)]
                    reps = nt / dt - na / da
                    inter[f"({a}-{b})_topo-aberta"] = {"ponto": pt_t - pt_a,
                                                       "ic95": [float(np.nanpercentile(reps, 2.5)), float(np.nanpercentile(reps, 97.5))]}
            r["interacao"] = inter
            out[f"{esq}_{nome_w}"] = r
    return out


def tabela_estratos(linhas):
    t = {}
    for esq in ("S1", "S2"):
        t[esq] = {s0: {e: sum(1 for l in linhas if l["S0"] == s0 and l[esq] == e) for e in NOMES} for s0 in NOMES}
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--saida", required=True)
    ap.add_argument("--B", type=int, default=5000)
    args = ap.parse_args()
    linhas, info = carregar_base()
    med = {g: np.array([np.nan if l["med"][g] is None else l["med"][g] for l in linhas]) for g in
           ("m", "xl", "pythia410m", "gpt2medium", "verdadeiro")}
    res = analisar(linhas, med, ["xl", "m"], args.B)
    principal = res["S1_ipw"]
    I = principal["interacao"].get("(xl-m)_topo-aberta")
    vered = {"I_S1_ipw_ge_5_ic_gt_0": bool(I["ponto"] >= 5 and I["ic95"][0] > 0),
             "I_S1_ipw_ic_contem_0": bool(I["ic95"][0] <= 0 <= I["ic95"][1])}
    from datetime import datetime
    saida = {"meta": {"experimento": "r5_E-escala-por-estrato, etapa N0 (M e XL do r4_C-vazamento-reverso)",
                      "data_hora": datetime.now().isoformat(timespec="seconds"), "fontes": [str(R4_3050), str(R3_LM), str(R3_XL)]},
             "config": {"B": args.B, "semente_bootstrap": 0, "estratos": {"S1": "p_Pythia-1b(bloco verdadeiro) <1e-3 / <0,05 / ≥0,05",
                        "S2": "p̂ médio Pythia-410m+GPT-2 (64 amostras): 0 / <0,05 / ≥0,05", "S0": "c4 do XL (r4; só reprodução)"},
                        "pesos": "IPW = população do estrato c4_XL nas 1959 / sorteadas", **info},
             "tabela_S0_x_S": tabela_estratos(linhas), "analise": res, "veredito_n0": vered}
    Path(args.saida).write_text(json.dumps(saida, indent=1, ensure_ascii=False))
    for k in ("S0_sem_pesos", "S1_ipw", "S1_sem_pesos", "S2_ipw"):
        r = res[k]
        print(k, {e: (r[e]["n"], round(r[e]["xl-m"]["ponto"], 2), [round(x, 2) for x in r[e]["xl-m"]["ic95"]]) for e in NOMES},
              "I", {a: (round(b["ponto"], 2), [round(x, 2) for x in b["ic95"]]) for a, b in r["interacao"].items()})
    print(json.dumps(vered), json.dumps(tabela_estratos(linhas)))


if __name__ == "__main__":
    main()
