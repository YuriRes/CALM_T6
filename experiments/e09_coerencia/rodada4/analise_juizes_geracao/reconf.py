"""Reconferência independente (analista juizes-geracao, R4). Lê os JSONs; não altera nada fora de _analise_juizes_geracao."""
import json, math
from collections import Counter, defaultdict
import numpy as np

B = "<RAIZ_LINUX>/experimentos/_laco"
R4 = B + "/rodada4"
gab = json.load(open(R4 + "/julgamento/_chave/gabarito.json"))["gabarito"]
N = json.load(open(R4 + "/julgamento/notas_juizes.json"))
J = [{x["id"]: x for x in j["julgamentos"]} for j in N]
j3 = {x["id"]: x for x in json.load(open(B + "/rodada3/julgamento/notas_juizes.json"))[0]["julgamentos"]}
rng0 = 12345

def wilson(k, n, z=1.96):
    if n == 0: return [None, None]
    p = k/n; d = 1+z*z/n; c = p+z*z/(2*n); r = z*math.sqrt(p*(1-p)/n+z*z/(4*n*n)); return [(c-r)/d, (c+r)/d]

def boot(vals, grp, f=np.mean, n=5000, seed=rng0):
    v = np.asarray(vals, float); g = np.asarray(grp); ug = np.unique(g)
    if len(v) == 0: return [None, None]
    idx = {x: np.where(g == x)[0] for x in ug}; rng = np.random.default_rng(seed); out = []
    for _ in range(n):
        s = np.concatenate([idx[x] for x in rng.choice(ug, len(ug))]); out.append(f(v[s]))
    return [float(np.nanpercentile(out, 2.5)), float(np.nanpercentile(out, 97.5))]

def kappa(a, b):
    n = len(a); po = np.mean([x == y for x, y in zip(a, b)]); pa, pb = Counter(a), Counter(b)
    pe = sum(pa[c]*pb[c] for c in ("A", "B", "empate"))/n/n
    return float((po-pe)/(1-pe)) if pe < 1 else None

def conc(ids, ja, jb):
    p = [(ja[i]["escolha"], jb[i]["escolha"], gab[i]["prompt"]) for i in ids if i in ja and i in jb]
    if not p: return {"n": 0}
    a, b, g = zip(*p); eq = [float(x == y) for x, y in zip(a, b)]
    ne = [x == y for x, y, _ in p if x != "empate" and y != "empate"]
    return {"n": len(p), "conc_3cat": float(np.mean(eq)), "ic95_prompt": boot(eq, g), "kappa": kappa(a, b),
            "n_sem_empate": len(ne), "conc_sem_empate": float(np.mean(ne)) if ne else None}

out = {"G-juiz2-normalizado": {}, "D-pares-e-voto": {}, "G-deriva-geracao": {}}
G = out["G-juiz2-normalizado"]
exper = [i for i, g in gab.items() if g["tipo"] == "experimental"]
xlt1 = {"CRU:G-P1puro-XLT1", "G-P1puro-XLT1-N"}
G["conc_R4_experimentais"] = conc(exper, J[0], J[1])
G["conc_R4_sem_XLT1"] = conc([i for i in exper if gab[i]["conjunto"] not in xlt1], J[0], J[1])
G["conc_R4_so_XLT1"] = conc([i for i in exper if gab[i]["conjunto"] in xlt1], J[0], J[1])
cru = [i for i in exper if gab[i]["conjunto"].startswith("CRU:") and gab[i].get("id_r3") in j3]
j3m = {i: j3[gab[i]["id_r3"]] for i in cru}
for k in (0, 1):
    G[f"conc_juiz1R3_x_juizR4_{k}_cru"] = conc(cru, j3m, J[k])
    G[f"conc_juiz1R3_x_juizR4_{k}_cru_sem_XLT1"] = conc([i for i in cru if gab[i]["conjunto"] not in xlt1], j3m, J[k])
# preferência Pythia T=1 × XL T=1: R3 juiz 1 e juízes R4, cru e normalizado
def pref(ids, notas, braco, nome):
    r = {}; stack = []
    for jn, nj in notas:
        L = [(nj[i]["escolha"], "A" if gab[i]["A"] == braco else "B", gab[i]["prompt"]) for i in ids if i in nj]
        ne = [x for x in L if x[0] != "empate"]; k = sum(x[0] == x[1] for x in ne)
        r[jn] = {"v": k, "d": len(ne)-k, "e": len(L)-len(ne), "pref": k/len(ne) if ne else None, "wilson": wilson(k, len(ne))}
        stack += [(float(x[0] == x[1]), x[2]) for x in ne]
    r["empilhada"] = float(np.mean([s for s, _ in stack])) if stack else None
    r["ic95_boot_prompt"] = boot([s for s, _ in stack], [p for _, p in stack]) if stack else None
    return r
por = defaultdict(list)
for i, g in gab.items(): por[g["conjunto"]].append(i)
G["pref_pythiaT1_sobre_XLT1"] = {
    "cru_juiz1R3": pref(por["CRU:G-P1puro-XLT1"], [("R3j1", j3m)], "pythia_T1_puro", ""),
    "cru_R4": pref(por["CRU:G-P1puro-XLT1"], [("R4j0", J[0]), ("R4j1", J[1])], "pythia_T1_puro", ""),
    "norm_R4": pref(por["G-P1puro-XLT1-N"], [("R4j0", J[0]), ("R4j1", J[1])], "pythia_T1_puro", "")}
G["pref_XL_sobre_MG_cru"] = {"R3j1": pref(por["CRU:XL-MG"], [("R3j1", j3m)], "calm_xl", ""),
                             "R4": pref(por["CRU:XL-MG"], [("R4j0", J[0]), ("R4j1", J[1])], "calm_xl", "")}
G["pref_pythiaT1_sobre_p09"] = {"cru_R4": pref(por["CRU:G-P1puro-Pp09"], [("R4j0", J[0]), ("R4j1", J[1])], "pythia_T1_puro", ""),
                                "norm_R4": pref(por["G-P1puro-Pp09-N"], [("R4j0", J[0]), ("R4j1", J[1])], "pythia_T1_puro", ""),
                                "cru_R3j1": pref(por["CRU:G-P1puro-Pp09"], [("R3j1", j3m)], "pythia_T1_puro", "")}
# controles
ctrl = {}
for c in ("CRU:CTRL-humano-loop", "CTRL-humano-loop-N"):
    ctrl[c] = [sum(nj[i]["escolha"] == ("A" if gab[i]["A"] == "humano" else "B") for i in por[c]) for nj in J] + [len(por[c])]
for c in ("CRU:CTRL-identico", "CTRL-identico-N"):
    ctrl[c] = [sum(nj[i]["escolha"] == "empate" for i in por[c]) for nj in J] + [len(por[c])]
ctrl["vies_frac_A"] = []
for nj in J:
    ch = [nj[i]["escolha"] for i in exper if nj[i]["escolha"] in "AB"]; k = ch.count("A")
    ctrl["vies_frac_A"].append({"frac_A": k/len(ch), "n": len(ch), "wilson": wilson(k, len(ch))})
# loop flag como controle: loop marcado no humano-loop
ctrl["loop_marcado_humano_loop"] = [sum(bool(nj[i].get("loop")) for c in ("CRU:CTRL-humano-loop", "CTRL-humano-loop-N") for i in por[c]) for nj in J]
ctrl["nota_coerencia_campo"] = "juízes devolveram um único 'coerencia' por item (não coerencia_A/coerencia_B como pedido): notas por lado NÃO calculáveis"
G["controles"] = ctrl
# nota única média por conjunto (o que for que ela represente)
G["coerencia_unica_media_por_conjunto"] = {c: [float(np.mean([nj[i]["coerencia"] for i in ids if isinstance(nj[i].get("coerencia"), (int, float))])) for nj in J] for c, ids in sorted(por.items())}

# ---------------- D (a): pares com |Δrep4| <= 0,05
D = out["D-pares-e-voto"]
def drep(i): return gab[i]["guarda"]["delta_A_menos_B"]["rep4"]
for nome, conjs, braco in (("pen05_x_oficial", ["D-pen05-of-rep"], "pen_0.5"), ("XL_x_MG", ["D-XL-MG-x-rep", "CRU:XL-MG"], "calm_xl")):
    ids = [i for c in conjs for i in por[c] if abs(drep(i)) <= 0.05 + 1e-12]
    D[nome] = pref(ids, [("R4j0", J[0]), ("R4j1", J[1])], braco, "")
    D[nome]["n_pares"] = len(ids); D[nome]["n_prompts"] = len({gab[i]["prompt"] for i in ids})
    D[nome]["conc_juizes"] = conc(ids, J[0], J[1])
# ---------------- deriva
DV = out["G-deriva-geracao"]
for tag, f in (("gpt2", R4 + "/r4_G-deriva-geracao/resultado_gpt2.json"), ("pythia410m", B + "/fila3050/saidas/r4_G-deriva-geracao.json")):
    d = json.load(open(f)); T = d["textos"]
    tab = defaultdict(lambda: defaultdict(list))  # (conj,prompt) -> lado -> list of arrays
    for t in T:
        a = np.array(t["nll_bloco"], float)
        a_sr = a.copy(); a_sr[np.array(t["rep4_bloco"], bool)] = np.nan
        tab[(t["conjunto"], t["prompt"])][t["lado"]].append((a, a_sr))
    res = {}
    comps = (("G-T1", "calm_xl_T1", "pythia_T1_puro", [0, 1], [12, 13, 14, 15]),
             ("G-T1", "humano", "pythia_T1_puro", [0, 1], [12, 13, 14, 15]),
             ("LONGO", "calm_xl", "pythia_p09", [0, 1], list(range(30, 40))),
             ("LONGO", "calm_m", "pythia_p09", [0, 1], list(range(30, 40))))
    for conj, lc, lr, ini, fin in comps:
        for modo in (1, 0):  # 1 = sem rep (principal)
            curvas, pr = [], []
            for (c, p), lados in tab.items():
                if c != conj or lc not in lados or lr not in lados: continue
                with np.errstate(all="ignore"):
                    mc = np.nanmean([x[modo] for x in lados[lc]], 0); mr = np.nanmean([x[modo] for x in lados[lr]], 0)
                curvas.append(mc - mr); pr.append(p)
            C = np.array(curvas)
            def stats(ix):
                Cs = C[ix]
                with np.errstate(all="ignore"):
                    m = np.nanmean(Cs, 0)
                li, lf = np.nanmean(m[ini]), np.nanmean(m[fin])
                x = np.arange(1, len(m)+1); ok = ~np.isnan(m)
                sl = np.polyfit(x[ok], m[ok], 1)[0]
                return li, lf, lf/li, sl
            li, lf, r, sl = stats(np.arange(len(C)))
            rng = np.random.default_rng(rng0); bs = np.array([stats(rng.integers(0, len(C), len(C))) for _ in range(3000)])
            q = lambda k: [float(np.nanpercentile(bs[:, k], 2.5)), float(np.nanpercentile(bs[:, k], 97.5))]
            res[f"{conj}|{lc}-{lr}|{'sem_rep' if modo else 'com_rep'}"] = {
                "n_prompts": len(C), "lacuna_inicial": float(li), "ic_ini": q(0), "lacuna_final": float(lf), "ic_fin": q(1),
                "final_sobre_inicial": float(r), "ic_razao_fin_ini": q(2), "inclinacao": float(sl), "ic_incl": q(3),
                "frac_blocos_NaN_calm": float(np.mean([np.isnan(x[1]).mean() for (c, p), l in tab.items() if c == conj and lc in l for x in l[lc]]))}
    DV[tag] = res
json.dump(out, open(R4 + "/_analise_juizes_geracao/reconf_out.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps(out, ensure_ascii=False, indent=1))
