"""r4_D-pares-e-voto (a), parte N0: preferência nos pares com |Δrep4| <= 0,05 nos julgamentos JÁ existentes (R2: 2 juízes; R3: juiz 1).

Conjuntos: R2 D-pen0.5-oficial (pen_0.5 × oficial, mesma semente), R2 XL-M, R3 XL-MG (calm_xl × M_G).
Δrep4 = rep4(texto mostrado do braço) − rep4(referência) (confund.rep4). Empates fora (taxa relatada). Wilson por juiz e
bootstrap por prompt (juízes empilhados). Com --notas-r4, faz o mesmo no lote da R4 (conjuntos D-*-rep e CRU:XL-MG).
Uso: CALM_T6/.venv/bin/python pares_n0.py [--notas-r4 X] [--saida resultado_pares_n0.json]
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
E = AQUI.parents[2]
sys.path.insert(0, str(AQUI.parent / "r4_G-juiz2-normalizado"))
from confund import rep4  # noqa: E402
from dedup import carregar_notas  # noqa: E402

LIM = 0.05


def wilson(k, n, z=1.96):
    if n == 0:
        return [float("nan"), float("nan")]
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); r = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [(c - r) / d, (c + r) / d]


def boot(v, g, n=4000, semente=0):
    v, g = np.asarray(v, float), np.asarray(g)
    if len(v) == 0:
        return [float("nan")] * 2
    ug = np.unique(g); idx = {x: np.where(g == x)[0] for x in ug}
    rng = np.random.default_rng(semente); out = []
    for _ in range(n):
        ii = np.concatenate([idx[x] for x in rng.choice(ug, len(ug))]); out.append(v[ii].mean())
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


def analisar(pasta_txt, gab, notas, regras):
    textos = {json.loads(l)["id"]: json.loads(l) for l in open(pasta_txt, encoding="utf-8")}
    res = {}
    for nome, (conjuntos, braco) in regras.items():
        linhas = []
        for iid, g in gab.items():
            if g["conjunto"] not in conjuntos:
                continue
            x = textos[iid]
            lado = "A" if g["A"] == braco else "B"
            outro = "B" if lado == "A" else "A"
            d = rep4(x["texto_" + lado]) - rep4(x["texto_" + outro])
            pr = str(g.get("prompt") or g.get("prompt_id"))
            for juiz, nj in notas:
                if iid in nj and nj[iid].get("escolha") in ("A", "B", "empate"):
                    linhas.append({"juiz": juiz, "id": iid, "prompt": pr, "delta_rep4": d, "escolha": nj[iid]["escolha"], "lado": lado})
        sub = [l for l in linhas if abs(l["delta_rep4"]) <= LIM]
        out = {"n_julgamentos_total": len(linhas), "n_pares_total": len({l["id"] for l in linhas}),
               "n_pares_rep_igual": len({l["id"] for l in sub}), "n_prompts_rep_igual": len({l["prompt"] for l in sub})}
        ne = [l for l in sub if l["escolha"] != "empate"]
        v = [1.0 if l["escolha"] == l["lado"] else 0.0 for l in ne]
        out.update({"vitorias": int(sum(v)), "derrotas": int(len(v) - sum(v)), "empates": len(sub) - len(ne),
                    "pref_braco": float(np.mean(v)) if v else None, "boot_prompt_ic95": boot(v, [l["prompt"] for l in ne]),
                    "por_juiz": {}})
        for juiz in sorted({l["juiz"] for l in ne}):
            vv = [1.0 if l["escolha"] == l["lado"] else 0.0 for l in ne if l["juiz"] == juiz]
            out["por_juiz"][juiz] = {"k": int(sum(vv)), "n": len(vv), "pref": float(np.mean(vv)), "wilson": wilson(sum(vv), len(vv))}
        out["baixo_poder"] = out["n_pares_rep_igual"] < 15
        out["pares"] = sub
        res[nome] = out
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--notas-r4", default=None)
    ap.add_argument("--saida", default=str(AQUI / "resultado_pares_n0.json"))
    args = ap.parse_args()
    out = {"descricao": "r4_D-pares-e-voto (a): preferência do braço nos pares com |Δrep4| <= 0,05 (empates fora)",
           "limite_rep4": LIM}
    J2 = E / "_laco/rodada2/julgamento"
    out["R2"] = analisar(J2 / "textos.jsonl", json.load(open(J2 / "_chave/gabarito.json"))["gabarito"], carregar_notas(J2 / "notas_juizes.json"),
                         {"pen0.5_x_oficial": (["D-pen0.5-oficial"], "pen_0.5"), "XL_x_M(R2)": (["XL-M"], "calm_xl")})
    J3 = E / "_laco/rodada3/julgamento"
    n3 = [n for n in carregar_notas(J3 / "notas_juizes.json") if len(n[1]) > 50]
    out["R3"] = analisar(J3 / "textos.jsonl", json.load(open(J3 / "_chave/gabarito.json"))["gabarito"], n3,
                         {"XL_x_M_G": (["XL-MG"], "calm_xl")})
    if args.notas_r4:
        L = AQUI.parent / "r4_G-juiz2-normalizado/lote"
        out["R4"] = analisar(L / "textos.jsonl", json.load(open(L / "_chave/gabarito.json"))["gabarito"], carregar_notas(args.notas_r4),
                             {"pen0.5_x_oficial": (["D-pen05-of-rep"], "pen_0.5"), "XL_x_M_G": (["D-XL-MG-x-rep", "CRU:XL-MG"], "calm_xl")})
    json.dump(out, open(args.saida, "w"), ensure_ascii=False, indent=1)
    for r in ("R2", "R3", "R4"):
        for k, v in out.get(r, {}).items():
            print(r, k, {kk: vv for kk, vv in v.items() if kk != "pares"})


if __name__ == "__main__":
    main()
