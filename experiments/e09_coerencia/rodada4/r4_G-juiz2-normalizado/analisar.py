"""r4_G-juiz2-normalizado: análise do lote r4 DEPOIS do W2 (2 juízes). Métricas pré-registradas no PLANO.md.

(a) concordância entre os 2 juízes da R4 (3 categorias, κ, só não-empates) e juiz1-R3 × cada juiz R4 nos 236 itens crus;
(b) preferência Pythia T=1 puro × CALM-XL T=1 normalizado vs cru (Wilson por juiz, bootstrap por prompt, diferença pareada);
guardas: âncoras, viés A/B, notas dos dois lados. (c) e D(a) rodam com dedup.py / ../r4_D-pares-e-voto/pares_n0.py --notas-r4.
Uso: CALM_T6/.venv/bin/python analisar.py --notas-r4 <notas.json> [--saida resultado_juizes.json]
"""
import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
E = AQUI.parents[2]
sys.path.insert(0, str(AQUI))


def carregar_notas(caminho):  # mesma lógica do dedup.py, sem importar torch
    d = json.load(open(caminho))
    if isinstance(d, dict) and "juizes" in d:
        d = d["juizes"]
    if isinstance(d, dict):
        d = [{"juiz": k, "julgamentos": v if isinstance(v, list) else v.get("julgamentos", [])} for k, v in d.items()]
    return [(str(j.get("juiz", i)), {x["id"]: x for x in j.get("julgamentos", []) if "id" in x}) for i, j in enumerate(d)]


def wilson(k, n, z=1.96):
    if n == 0:
        return [None, None]
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); r = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [(c - r) / d, (c + r) / d]


def boot(vals, grupos, f=np.mean, n=4000, semente=0):
    v, g = np.asarray(vals, float), np.asarray(grupos)
    if len(v) == 0:
        return [None, None]
    ug = np.unique(g); idx = {x: np.where(g == x)[0] for x in ug}; rng = np.random.default_rng(semente); out = []
    for _ in range(n):
        out.append(f(v[np.concatenate([idx[x] for x in rng.choice(ug, len(ug))])]))
    return [float(np.nanpercentile(out, 2.5)), float(np.nanpercentile(out, 97.5))]


def kappa(a, b):
    cats = ["A", "B", "empate"]; n = len(a)
    if n == 0:
        return None
    po = np.mean([x == y for x, y in zip(a, b)])
    pa, pb = Counter(a), Counter(b)
    pe = sum(pa[c] * pb[c] for c in cats) / n / n
    return float((po - pe) / (1 - pe)) if pe < 1 else None


def concordancia(ids, ja, jb, gab):
    pares = [(ja[i]["escolha"], jb[i]["escolha"], gab[i]["prompt"]) for i in ids if i in ja and i in jb]
    if not pares:
        return {"n": 0}
    a, b, g = zip(*pares)
    eq = [float(x == y) for x, y in zip(a, b)]
    ne = [(x, y, gg) for x, y, gg in pares if x != "empate" and y != "empate"]
    return {"n": len(pares), "concordancia_3cat": float(np.mean(eq)), "ic95_prompt": boot(eq, g), "kappa": kappa(a, b),
            "n_sem_empate_nos_dois": len(ne), "concordancia_sem_empate": float(np.mean([x == y for x, y, _ in ne])) if ne else None}


def preferencia(ids, notas, gab, braco):
    linhas = []
    for juiz, nj in notas:
        for i in ids:
            if i in nj and nj[i].get("escolha") in ("A", "B", "empate"):
                lado = "A" if gab[i]["A"] == braco else "B"
                linhas.append((juiz, gab[i]["prompt"], nj[i]["escolha"], lado, i))
    out = {"por_juiz": {}}
    for juiz in sorted({l[0] for l in linhas}):
        L = [l for l in linhas if l[0] == juiz]; ne = [l for l in L if l[2] != "empate"]
        k = sum(l[2] == l[3] for l in ne)
        out["por_juiz"][juiz] = {"vitorias": k, "derrotas": len(ne) - k, "empates": len(L) - len(ne),
                                 "pref": k / len(ne) if ne else None, "wilson": wilson(k, len(ne))}
    ne = [l for l in linhas if l[2] != "empate"]
    v = [float(l[2] == l[3]) for l in ne]
    out.update({"pref_empilhada": float(np.mean(v)) if v else None, "boot_prompt_ic95": boot(v, [l[1] for l in ne]),
                "taxa_empate": 1 - len(ne) / len(linhas) if linhas else None, "n_julgamentos": len(linhas)})
    return out, linhas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--notas-r4", required=True)
    ap.add_argument("--lote", default=str(AQUI / "lote"))
    ap.add_argument("--saida", default=str(AQUI / "resultado_juizes.json"))
    args = ap.parse_args()
    L = Path(args.lote)
    gab = json.load(open(L / "_chave/gabarito.json"))["gabarito"]
    notas = carregar_notas(args.notas_r4)
    notas = [n for n in notas if len(n[1]) > 0]
    assert len(notas) >= 2, f"esperava 2 juízes, achei {len(notas)}"
    (na, ja), (nb, jb) = notas[0], notas[1]
    por_c = defaultdict(list)
    for i, g in gab.items():
        por_c[g["conjunto"]].append(i)
    exper = [i for i, g in gab.items() if g["tipo"] == "experimental"]
    out = {"juizes": [na, nb], "cobertura": {na: len(ja), nb: len(jb), "itens": len(gab)}}
    # (a)
    out["a_concordancia_R4"] = {"experimentais": concordancia(exper, ja, jb, gab),
                                "por_conjunto": {c: concordancia(v, ja, jb, gab) for c, v in sorted(por_c.items())}}
    j3 = carregar_notas(E / "_laco/rodada3/julgamento/notas_juizes.json")[0][1]
    for nome, jx in ((na, ja), (nb, jb)):
        cru = [i for i in exper if gab[i]["conjunto"].startswith("CRU:") and gab[i].get("id_r3") in j3]
        ja3 = {i: j3[gab[i]["id_r3"]] for i in cru}
        out["a_concordancia_R4"][f"juiz1_R3_x_{nome}_cru"] = concordancia(cru, ja3, jx, gab)
    # (b)
    b = {}
    for nome, conj, braco in (("XLT1_normalizado", "G-P1puro-XLT1-N", "pythia_T1_puro"), ("XLT1_cru", "CRU:G-P1puro-XLT1", "pythia_T1_puro"),
                              ("Pp09_normalizado", "G-P1puro-Pp09-N", "pythia_T1_puro"), ("Pp09_cru", "CRU:G-P1puro-Pp09", "pythia_T1_puro"),
                              ("nulo_XLs0s1_cru", "CRU:G-nulo-XLs0s1", None), ("XL_MG_cru", "CRU:XL-MG", "calm_xl"),
                              ("nulo_MG_MD_cru", "CRU:CTRL-nulo-MG-MD", "calm_m"), ("filtro_cru", "CRU:D-filtro-oficial", "filtro")):
        if braco is None:  # nulo XL×XL: braço = lado com semente 0
            ids = por_c[conj]
            linhas = []
            for juiz, nj in notas:
                for i in ids:
                    if i in nj:
                        lado = "A" if gab[i]["semente_A"] == 0 else "B"
                        linhas.append((juiz, gab[i]["prompt"], nj[i]["escolha"], lado))
            ne = [l for l in linhas if l[2] != "empate"]; v = [float(l[2] == l[3]) for l in ne]
            b[nome] = {"pref_s0": float(np.mean(v)) if v else None, "wilson": wilson(sum(v), len(v)), "taxa_empate": 1 - len(ne) / max(len(linhas), 1)}
            continue
        b[nome], _ = preferencia(por_c[conj], notas, gab, braco)
    b["concordancia_normalizado"] = concordancia(por_c["G-P1puro-XLT1-N"], ja, jb, gab)
    # diferença pareada NORM − CRU por (prompt, semente)
    def chave(i):
        g = gab[i]; return (g["prompt"], g["semente_A"] if g["A"] == "pythia_T1_puro" else g["semente_B"])
    vit = defaultdict(dict)
    for conj, tag in (("G-P1puro-XLT1-N", "N"), ("CRU:G-P1puro-XLT1", "C")):
        for i in por_c[conj]:
            lado = "A" if gab[i]["A"] == "pythia_T1_puro" else "B"
            vs = [1.0 if nj[i]["escolha"] == lado else 0.0 if nj[i]["escolha"] != "empate" else 0.5 for _, nj in notas if i in nj]
            if vs:
                vit[chave(i)][tag] = float(np.mean(vs))
    pares = [(k[0], v["N"] - v["C"]) for k, v in vit.items() if "N" in v and "C" in v]
    b["dif_norm_menos_cru_empate_0.5"] = {"n_pares": len(pares), "media": float(np.mean([d for _, d in pares])) if pares else None,
                                          "boot_prompt_ic95": boot([d for _, d in pares], [p for p, _ in pares])}
    xn = b["XLT1_normalizado"]
    b["previsao"] = {"pref_ge_0.95": (xn["pref_empilhada"] or 0) >= 0.95,
                     "wilson_inf_ge_0.85_nos_2": all((v["wilson"][0] or 0) >= 0.85 for v in xn["por_juiz"].values()),
                     "concordancia_norm_ge_0.8": (b["concordancia_normalizado"].get("concordancia_3cat") or 0) >= 0.8,
                     "slide": ("G-T1 mantido" if all((v["wilson"][0] or 0) > 0.5 for v in xn["por_juiz"].values()) else "efeito não mantido")
                              + ("; déficit parcialmente de formato" if (xn["pref_empilhada"] or 0) < 0.85 else "")}
    out["b_normalizacao"] = b
    # guardas
    gu = {}
    for conj in ("CRU:CTRL-humano-loop", "CTRL-humano-loop-N"):
        r = {}
        for juiz, nj in notas:
            ids = [i for i in por_c[conj] if i in nj]
            ok = [nj[i]["escolha"] == ("A" if gab[i]["A"] == "humano" else "B") for i in ids]
            r[juiz] = {"corretas": int(sum(ok)), "n": len(ok)}
        gu[conj] = r
    for conj in ("CRU:CTRL-identico", "CTRL-identico-N"):
        gu[conj] = {juiz: {"empates": sum(nj[i]["escolha"] == "empate" for i in por_c[conj] if i in nj), "n": sum(i in nj for i in por_c[conj])}
                    for juiz, nj in notas}
    vies = {}
    for juiz, nj in notas:
        ch = [nj[i]["escolha"] for i in exper if i in nj and nj[i]["escolha"] in ("A", "B")]
        k = sum(c == "A" for c in ch)
        vies[juiz] = {"frac_A": k / len(ch) if ch else None, "n": len(ch), "wilson": wilson(k, len(ch))}
    gu["vies_AB"] = vies
    notas_lado = defaultdict(list)
    for juiz, nj in notas:
        for i, g in gab.items():
            if i in nj:
                for s in ("A", "B"):
                    c = nj[i].get("coerencia_" + s)
                    if isinstance(c, (int, float)):
                        notas_lado[f"{g['conjunto']}|{g[s]}"].append(c)
    gu["nota_media_por_conjunto_lado"] = {k: {"media": float(np.mean(v)), "n": len(v)} for k, v in sorted(notas_lado.items())}
    gu["ancoras_100pct"] = all(v["corretas"] == v["n"] for c in ("CRU:CTRL-humano-loop", "CTRL-humano-loop-N") for v in gu[c].values())
    out["guardas"] = gu
    a = out["a_concordancia_R4"]["experimentais"]
    out["criterio_slides"] = {"concordancia_ge_0.8": (a.get("concordancia_3cat") or 0) >= 0.8, "efeito_G-T1": b["previsao"]["slide"]}
    json.dump(out, open(args.saida, "w"), ensure_ascii=False, indent=1)
    print(json.dumps({"a": a, "b_prev": b["previsao"], "XLT1_norm": xn, "guardas_ancoras": gu["ancoras_100pct"], "vies": vies}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
