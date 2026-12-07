"""r4_B-intrabloco (b) N0: perfil de nitidez por posição (c_1/c_4) do CALM (M, XL) contra GPT-2 e Pythia-410m na grade Llama.
Fontes: r3_C-calibracao-orcamento-M.json, r3_E-escala-cabeca-XL.json (Spark) e r3_E-escala-cabeca-XL_lm.json (3050).
Uso: python perfil_n0.py --saida resultado_n0_perfil.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
LACO = AQUI.parents[1]
EXP = LACO.parent
F_M = EXP / "_spark/calm-fila/r3_C-calibracao-orcamento-M.json"
F_XL = EXP / "_spark/calm-fila/r3_E-escala-cabeca-XL.json"
F_LM = LACO / "fila3050/saidas/r3_E-escala-cabeca-XL_lm.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--saida", required=True)
    ap.add_argument("--B", type=int, default=5000)
    a = ap.parse_args()
    sys.path.insert(0, str(EXP / "CALM_T6/src"))
    from calm_t6.registro import metadados, salvar_json
    M = {(l["doc"], l["j"]): l for l in json.loads(F_M.read_text())["por_posicao"]}
    XL = {(l["doc"], l["j"]): l for l in json.loads(F_XL.read_text())["por_posicao"]}
    LM = {(l["doc"], l["j"]): l for l in json.loads(F_LM.read_text())["por_posicao"]}
    chaves = sorted(set(M) & set(XL) & set(LM))
    rng = np.random.default_rng(0)
    res = {"posicoes_comuns": len(chaves)}

    def ck(fonte, k, lm=None):
        if lm is None:
            return np.array([fonte[c]["ck"][k] for c in chaves_sel])
        return np.array([fonte[c][lm]["ck"][k] for c in chaves_sel])

    for limiar in (2, 56):
        for lm in ("gpt2", "pythia410m"):
            chaves_sel = [c for c in chaves if LM[c][lm]["n_validas"] >= limiar]
            docs = np.array([c[0] for c in chaves_sel])
            ud = np.unique(docs)
            idx_doc = {d: np.where(docs == d)[0] for d in ud}
            c1 = {"m": ck(M, 0), "xl": ck(XL, 0), lm: ck(LM, 0, lm)}
            c4 = {"m": ck(M, 3), "xl": ck(XL, 3), lm: ck(LM, 3, lm)}
            ck_all = {"m": np.array([[M[c]["ck"][k] for k in range(4)] for c in chaves_sel]),
                      "xl": np.array([[XL[c]["ck"][k] for k in range(4)] for c in chaves_sel]),
                      lm: np.array([[LM[c][lm]["ck"][k] for k in range(4)] for c in chaves_sel])}

            def estat(ix):
                P = {x: c1[x][ix].sum() / c4[x][ix].sum() for x in c1}
                return {"P_m": P["m"], "P_xl": P["xl"], "P_lm": P[lm], "razao_m": P["m"] / P[lm], "razao_xl": P["xl"] / P[lm],
                        "xl_sobre_m": P["xl"] / P["m"], "c1_m_menos_c1_lm": (c1["m"][ix] - c1[lm][ix]).mean()}
            tudo = np.arange(len(chaves_sel))
            pont = estat(tudo)
            bs = []
            for _ in range(a.B):
                ix = np.concatenate([idx_doc[d] for d in rng.choice(ud, len(ud))])
                bs.append(estat(ix))
            ic = {k: [float(np.percentile([b[k] for b in bs], 2.5)), float(np.percentile([b[k] for b in bs], 97.5))] for k in pont}
            # robustez: mediana por posição de log(c1/c4) com c4 > 0 nos dois lados
            rob = {}
            for x in ("m", "xl"):
                ok = (c4[x] > 0) & (c4[lm] > 0) & (c1[x] > 0) & (c1[lm] > 0)
                rob[x] = {"n": int(ok.sum()), "mediana_log_c1c4_calm": float(np.median(np.log(c1[x][ok] / c4[x][ok]))),
                          "mediana_log_c1c4_lm": float(np.median(np.log(c1[lm][ok] / c4[lm][ok]))),
                          "mediana_dif_log": float(np.median(np.log(c1[x][ok] / c4[x][ok]) - np.log(c1[lm][ok] / c4[lm][ok])))}
            perfil = {x: (ck_all[x].sum(0) / ck_all[x].sum(0)[3]).tolist() for x in ck_all}
            res[f"{lm}_nval_ge_{limiar}"] = {
                "posicoes": len(chaves_sel), "documentos": int(len(ud)), "pontual": {k: float(v) for k, v in pont.items()}, "ic95_doc": ic,
                "perfil_soma_ck_sobre_c4": perfil, "soma_ck": {x: ck_all[x].sum(0).tolist() for x in ck_all}, "robustez_mediana": rob,
                "previsao_razao_m_le_0_6_ic_exclui_1": bool(pont["razao_m"] <= 0.6 and ic["razao_m"][1] < 1),
                "previsao_razao_xl_le_0_6_ic_exclui_1": bool(pont["razao_xl"] <= 0.6 and ic["razao_xl"][1] < 1),
                "previsao_c1_m_lt_c1_lm": bool(pont["c1_m_menos_c1_lm"] < 0),
                "previsao_xl_sobre_m_em_0_9_1_3": bool(0.9 <= pont["xl_sobre_m"] <= 1.3)}
            print(lm, limiar, json.dumps(res[f"{lm}_nval_ge_{limiar}"]["pontual"]), json.dumps(ic["razao_m"]), json.dumps(ic["razao_xl"]), flush=True)
    salvar_json(Path(a.saida), {"meta": metadados("r4 B-intrabloco (b): perfil de nitidez c1/c4 CALM x LM (N0)", dispositivo="cpu"),
                                "config": {"fontes": [str(F_M), str(F_XL), str(F_LM)], "B": a.B, "bootstrap": "documentos (62)",
                                           "perfil": "Σc1/Σc4 (razão de somas), estimador U", "limiares_n_validas": [2, 56]},
                                "resultados": res})
    print("salvo em", a.saida)


if __name__ == "__main__":
    main()
