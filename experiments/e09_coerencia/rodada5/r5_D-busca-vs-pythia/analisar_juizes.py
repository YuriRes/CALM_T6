"""r5_D-busca-vs-pythia (a) — análise dos juízes (depois do W2). Ver PLANO.md.

Entradas: lote/notas_juizes.json (lista de 2 juízes: [{"julgamentos": [{id, escolha, coerencia_A, coerencia_B, loop, motivo}]}, ...])
          lote_juiz3/notas_juiz3.json ({"modelo": "...", "julgamentos": [...]}) — opcional
Saídas: resultado_juizes.json.
Uso: CALM_T6/.venv/bin/python analisar_juizes.py
"""
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
EXP = AQUI.parents[2]
R4J = EXP / "_laco/rodada4/julgamento"


def wilson(k, n, z=1.96):
    if n == 0:
        return [float("nan"), float("nan")]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [c - m, c + m]


def lado(gab, j, alvo):
    """'alvo' se o juiz escolheu a condição alvo, 'outro', ou 'empate'."""
    e = j["escolha"]
    if e == "empate":
        return "empate"
    return "alvo" if gab[e] == alvo else "outro"


def main():
    G = json.loads((AQUI / "lote/_chave/gabarito.json").read_text())["gabarito"]
    f = AQUI / "lote/notas_juizes.json"
    res = {}
    if f.exists():
        notas = json.loads(f.read_text())
        J = [{x["id"]: x for x in n["julgamentos"]} for n in notas]
        for conj in sorted({g["conjunto"] for g in G.values() if g["tipo"] == "experimental"}):
            ids = [i for i, g in G.items() if g["conjunto"] == conj]
            por_juiz = []
            for k, jj in enumerate(J):
                r = Counter(lado(G[i], jj[i], "pythia410m_T1") for i in ids if i in jj)
                n = r["alvo"] + r["outro"]
                # cluster por prompt: bootstrap dos prompts
                rng = np.random.default_rng(k)
                pids = sorted({G[i]["prompt_idx"] for i in ids})
                reps = []
                for _ in range(5000):
                    esc = rng.choice(pids, len(pids))
                    a = sum(lado(G[i], jj[i], "pythia410m_T1") == "alvo" for p in esc for i in ids if G[i]["prompt_idx"] == p and i in jj)
                    o = sum(lado(G[i], jj[i], "pythia410m_T1") == "outro" for p in esc for i in ids if G[i]["prompt_idx"] == p and i in jj)
                    reps.append(a / (a + o) if a + o else np.nan)
                notaA = [jj[i]["coerencia_A"] if G[i]["A"] == "pythia410m_T1" else jj[i]["coerencia_B"] for i in ids if i in jj]
                notaB = [jj[i]["coerencia_B"] if G[i]["A"] == "pythia410m_T1" else jj[i]["coerencia_A"] for i in ids if i in jj]
                por_juiz.append({"juiz": k, "pythia_vence": r["alvo"], "calm_vence": r["outro"], "empates": r["empate"],
                                 "frac_pythia": r["alvo"] / n if n else float("nan"), "wilson95": wilson(r["alvo"], n),
                                 "ic95_cluster_prompt": [float(x) for x in np.nanpercentile(reps, [2.5, 97.5])],
                                 "nota_media_pythia": float(np.mean(notaA)), "nota_media_calm": float(np.mean(notaB))})
            conc = None
            if len(J) >= 2:
                comuns = [i for i in ids if i in J[0] and i in J[1]]
                conc = float(np.mean([J[0][i]["escolha"] == J[1][i]["escolha"] for i in comuns])) if comuns else None
            pj = por_juiz
            res[conj] = {"por_juiz": pj, "concordancia_2_juizes": conc,
                         "promove_nao_esta_na_busca": bool(len(pj) >= 2 and all(p["frac_pythia"] >= 0.85 and p["wilson95"][0] > 0.7 for p in pj))}
        ctrl = {}
        for k, jj in enumerate(J):
            hl = [lado(G[i], jj[i], "humano") for i, g in G.items() if g["conjunto"] == "CTRL-humano-loop" and i in jj]
            idn = [jj[i]["escolha"] for i, g in G.items() if g["conjunto"] == "CTRL-identico" and i in jj]
            esc = [jj[i]["escolha"] for i, g in G.items() if g["tipo"] == "experimental" and i in jj and jj[i]["escolha"] != "empate"]
            ctrl[f"juiz{k}"] = {"humano_vence_loop": f"{hl.count('alvo')}/{len(hl)}", "identico_empate": f"{idn.count('empate')}/{len(idn)}",
                                "frac_A_nao_empates": esc.count("A") / len(esc) if esc else float("nan"),
                                "frac_A_ok_0_4_0_6": bool(esc and 0.4 <= esc.count("A") / len(esc) <= 0.6)}
        res["controles"] = ctrl
    # ---------------- juiz 3
    f3 = AQUI / "lote_juiz3/notas_juiz3.json"
    if f3.exists():
        G3 = json.loads((AQUI / "lote_juiz3/_chave/gabarito.json").read_text())["gabarito"]
        n3 = json.loads(f3.read_text())
        j3 = {x["id"]: x for x in n3["julgamentos"]}
        r4 = [{x["id"]: x for x in n["julgamentos"]} for n in json.loads((R4J / "notas_juizes.json").read_text())]
        out = {"modelo_juiz3": n3.get("modelo")}
        cats = ("A", "B", "empate")
        for conj in sorted({g["conjunto"] for g in G3.values()}):
            ids = [i for i, g in G3.items() if g["conjunto"] == conj and i in j3]
            o = {"n": len(ids)}
            for k, rj in enumerate(r4):
                par = [(j3[i]["escolha"], rj[G3[i]["id_r4"]]["escolha"]) for i in ids if G3[i]["id_r4"] in rj]
                if not par:
                    continue
                po = np.mean([a == b for a, b in par])
                pa = [np.mean([a == c for a, _ in par]) for c in cats]
                pb = [np.mean([b == c for _, b in par]) for c in cats]
                pe = sum(x * y for x, y in zip(pa, pb))
                o[f"concordancia_com_juiz{k}_r4"] = float(po)
                o[f"kappa_com_juiz{k}_r4"] = float((po - pe) / (1 - pe)) if pe < 1 else float("nan")
            o["nota_media_A"] = float(np.mean([j3[i].get("coerencia_A", np.nan) for i in ids]))
            o["nota_media_B"] = float(np.mean([j3[i].get("coerencia_B", np.nan) for i in ids]))
            out[conj] = o
        dif = [c for c in out if c in ("CRU:XL-MG", "G-P1puro-Pp09-N", "CRU:G-P1puro-Pp09")]
        out["previsao_concordancia_ge_0_7_nos_dificeis"] = {c: {k: v >= 0.7 for k, v in out[c].items() if k.startswith("concordancia")} for c in dif}
        res["juiz3"] = out
    sys.path.insert(0, str(EXP / "CALM_T6/src"))
    from calm_t6.registro import metadados, salvar_json
    salvar_json(AQUI / "resultado_juizes.json", {"meta": metadados("r5 D-busca-vs-pythia (a): juízes"), "resultados": res})
    print(json.dumps(res, indent=1, ensure_ascii=False, default=float)[:4000])


if __name__ == "__main__":
    main()
