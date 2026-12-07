"""Analista W2 r3, grupo n0-e-juizes: reconferência dos N0 (B, C, D, G) e análise do lote de juízes r3.
Uso: CALM_T6/.venv/bin/python analisar.py  (CPU, só JSONs existentes)."""
import json, math, sys
from collections import defaultdict, Counter
from pathlib import Path
import numpy as np

EXP = Path("<RAIZ_LINUX>/experimentos")
R3 = EXP / "_laco/rodada3"
J3 = R3 / "julgamento"
NB = 5000
OUT = {}


def wilson(k, n, z=1.96):
    if n == 0:
        return [None, None]
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(c - h, 4), round(c + h, 4)]


def boot_cluster_ratio(groups, num, den, nb=NB, seed=0):
    g = np.asarray(groups); u, inv = np.unique(g, return_inverse=True)
    N = np.bincount(inv, weights=np.asarray(num, float), minlength=len(u))
    D = np.bincount(inv, weights=np.asarray(den, float), minlength=len(u))
    rng = np.random.default_rng(seed)
    st = []
    for _ in range(nb):
        w = np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))
        d = D @ w
        st.append((N @ w) / d if d > 0 else np.nan)
    pt = N.sum() / D.sum() if D.sum() > 0 else np.nan
    return round(float(pt), 4), [round(float(x), 4) for x in np.nanpercentile(st, [2.5, 97.5])]


# =============================================================== W2: lote r3
gab = json.loads((J3 / "_chave/gabarito.json").read_text())["gabarito"]
notas = json.loads((J3 / "notas_juizes.json").read_text())
juizes = []
for jz, nj in enumerate(notas):
    js = [x for x in nj["julgamentos"] if x["id"] in gab and x.get("escolha") in ("A", "B", "empate")]
    juizes.append(js)
OUT["juizes_cobertura"] = {f"juiz{j+1}": {"validos": len(js), "de": len(gab),
                                         "descartados": len(notas[j]["julgamentos"]) - len(js)} for j, js in enumerate(juizes)}

# braço (numerador da preferência) por conjunto
def braco(g):
    c = g["conjunto"]
    if c == "G-P1puro-XLT1": return "pythia_T1_puro"
    if c == "G-P1puro-Pp09": return "pythia_T1_puro"
    if c == "XL-MG": return "calm_xl"
    if c == "D-filtro-oficial": return "filtro"
    if c == "CTRL-nulo-MG-MD": return "calm_m_D"
    if c == "CTRL-humano-loop": return "humano"
    return None

rows = []
for jz, js in enumerate(juizes):
    for x in js:
        g = gab[x["id"]]; c = g["conjunto"]
        if c == "CTRL-identico":
            res = "empate" if x["escolha"] == "empate" else "nao_empate"
            rows.append(dict(j=jz, c=c, pid=g["prompt"], res=res, coer=x["coerencia"], d=None, loop=x.get("loop")))
            continue
        if c == "G-nulo-XLs0s1":
            lado = "A" if g["semente_A"] == 0 else "B"  # braço = semente 0
        else:
            b = braco(g); lado = "A" if g["A"] == b else "B"
        res = "empate" if x["escolha"] == "empate" else ("v" if x["escolha"] == lado else "d")
        gn = g.get("guarda_nova", {}).get("delta_A_menos_B", {})
        sgn = 1 if lado == "A" else -1
        d = {k: sgn * v for k, v in gn.items()}  # Δ braço − ref
        rows.append(dict(j=jz, c=c, pid=g["prompt"], res=res, coer=x["coerencia"], d=d, loop=x.get("loop")))


def resumo(rs, seed=0):
    n = len(rs); v = sum(r["res"] == "v" for r in rs); dd = sum(r["res"] == "d" for r in rs); e = n - v - dd
    o = {"n": n, "vitorias": v, "derrotas": dd, "empates": e, "taxa_empate": round(e / n, 3) if n else None}
    if v + dd:
        o["pref_sem_empate"] = round(v / (v + dd), 4)
        o["wilson"] = wilson(v, v + dd)
        o["ic95_boot_cluster_prompt"] = boot_cluster_ratio([r["pid"] for r in rs],
                                                           [r["res"] == "v" for r in rs],
                                                           [r["res"] != "empate" for r in rs], seed=seed)[1]
    o["pref_empate_meio"] = round((v + 0.5 * e) / n, 4) if n else None
    return o


conj = sorted(set(r["c"] for r in rows))
W2 = {}
for c in conj:
    rc = [r for r in rows if r["c"] == c]
    W2[c] = {"por_juiz": {f"juiz{j+1}": resumo([r for r in rc if r["j"] == j]) for j in range(len(juizes))
                          if any(r["j"] == j for r in rc)},
             "coerencia_ge_2_juiz1": resumo([r for r in rc if r["j"] == 0 and r["coer"] >= 2]),
             "coerencia_media_juiz1": round(float(np.mean([r["coer"] for r in rc if r["j"] == 0])), 3)}
    # correlação escolha × Δrep4 (só não-empates, juiz 1)
    ne = [r for r in rc if r["j"] == 0 and r["res"] in ("v", "d") and r["d"]]
    nz = [r for r in ne if abs(r["d"].get("rep4", 0)) > 0]
    if nz:
        k = sum((r["res"] == "v") == (r["d"]["rep4"] < 0) for r in nz)
        W2[c]["juiz1_escolhe_menos_rep4"] = {"n_dif_rep4": len(nz), "frac": round(k / len(nz), 3), "wilson": wilson(k, len(nz))}
    if ne:
        W2[c]["juiz1_media_delta_rep4_braco"] = round(float(np.mean([r["d"].get("rep4", 0) for r in rc if r["d"]])), 4)
OUT["W2_lote_r3"] = W2

# Holm entre as 3 comparações do G (teste binomial bilateral contra 50% sobre não-empates, juiz 1)
from scipy.stats import binomtest
ps = {}
for c in ("G-P1puro-XLT1", "G-P1puro-Pp09", "G-nulo-XLs0s1"):
    s = W2[c]["por_juiz"]["juiz1"]
    ps[c] = binomtest(s["vitorias"], s["vitorias"] + s["derrotas"], 0.5).pvalue if s["vitorias"] + s["derrotas"] else 1
ordem = sorted(ps, key=ps.get); holm = {}
mx = 0
for i, c in enumerate(ordem):
    mx = max(mx, min(1, ps[c] * (3 - i))); holm[c] = {"p": float(ps[c]), "p_holm": float(mx)}
OUT["W2_holm_G_juiz1"] = holm

# concordância entre juízes (itens em comum)
if len(juizes) >= 2:
    a = {x["id"]: x for x in juizes[0]}; b = {x["id"]: x for x in juizes[1]}
    comuns = sorted(set(a) & set(b))
    conc = sum(a[i]["escolha"] == b[i]["escolha"] for i in comuns)
    OUT["concordancia_juizes"] = {"itens_comuns": len(comuns), "concordam": conc,
                                  "frac": round(conc / len(comuns), 3) if comuns else None,
                                  "kappa": None if len(comuns) < 20 else "ver abaixo"}
    if len(comuns) >= 20:
        cats = ["A", "B", "empate"]
        po = conc / len(comuns)
        pa = Counter(a[i]["escolha"] for i in comuns); pb = Counter(b[i]["escolha"] for i in comuns)
        pe = sum(pa[k] * pb[k] for k in cats) / len(comuns) ** 2
        OUT["concordancia_juizes"]["kappa"] = round((po - pe) / (1 - pe), 3)

# =============================================================== B: reconferência R(T=1) × humano pareado
def cont(tokens, the_id=279):
    the, tot = np.zeros(4), np.zeros(4)
    n = len(tokens) - len(tokens) % 4
    for i in range(0, n, 4):
        for k, t in enumerate(tokens[i:i + 4]):
            tot[k] += 1; the[k] += t == the_id
    return the, tot


def R(the, tot):
    p = the / np.maximum(tot, 1); m = p[:3].mean()
    return p[3] / m if m > 0 else np.nan

Bres = {}
for e in ("m", "l", "xl"):
    gb = json.loads((EXP / f"_spark/calm-fila/r2_G-busca-x-modelo-v2_{e}.json").read_text())
    T, H = [], []
    for t in gb["textos"]:
        cs = t["continuacoes"]
        tt = np.zeros((2, 4))
        for v in ("T1_s0", "T1_s1", "T1_s2"):
            c = cs[v]
            if c["valida"] and len(c["tokens"]) == 64:
                a, b = cont(c["tokens"]); tt[0] += a; tt[1] += b
        T.append(tt); H.append(np.array(cont(cs["humano"]["tokens"])))
    T, H = np.array(T), np.array(H)
    rng = np.random.default_rng(7)
    rt, rh, rr = [], [], []
    for _ in range(NB):
        i = rng.integers(0, len(T), len(T))
        a = T[i].sum(0); b = H[i].sum(0)
        x, y = R(a[0], a[1]), R(b[0], b[1]); rt.append(x); rh.append(y); rr.append(x / y)
    a, b = T.sum(0), H.sum(0)
    Bres[e] = {"R_T1": round(R(a[0], a[1]), 4), "ic95_R_T1_boot_prompt": np.round(np.nanpercentile(rt, [2.5, 97.5]), 4).tolist(),
               "R_humano": round(R(b[0], b[1]), 4),
               "R_T1_sobre_R_humano_pareado": round(R(a[0], a[1]) / R(b[0], b[1]), 4),
               "ic95_pareado_prompt": np.round(np.nanpercentile(rr, [2.5, 97.5]), 4).tolist()}
OUT["B_reconf_vies_pos4_T1_vs_humano"] = Bres

# =============================================================== C: reconferência do ρ parcial e guardas
from scipy.stats import rankdata
C = json.loads((R3 / "r3_C-previsibilidade-copia/resultado_n0.json").read_text())
L = [l for l in C["linhas"] if l["passo"] == 16]


def rho_parcial(ls, campo="prev", com_copia=True):
    tipos = sorted(set(l["contexto"] for l in ls))
    x = rankdata([l[campo] for l in ls]); y = rankdata([l["log_colisao"] for l in ls])
    cols = [np.ones(len(ls))] + [np.array([l["contexto"] == t for l in ls], float) for t in tipos[1:]]
    if com_copia:
        cols += [rankdata([l["rep4_contexto"] for l in ls]), rankdata([l["rep4_blocos_medidos"] for l in ls])]
    Z = np.column_stack(cols)
    rx = x - Z @ np.linalg.lstsq(Z, x, rcond=None)[0]; ry = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
    d = np.sqrt((rx @ rx) * (ry @ ry))
    return float(rx @ ry / d) if d > 0 else np.nan


def boot_rho(ls, nb=2000, **kw):
    pids = sorted(set(l["prompt_id"] for l in ls)); rng = np.random.default_rng(3); st = []
    by = defaultdict(list)
    for l in ls: by[l["prompt_id"]].append(l)
    for _ in range(nb):
        s = [l for p in rng.choice(pids, len(pids)) for l in by[p]]
        st.append(rho_parcial(s, **kw))
    return [round(float(v), 3) for v in np.nanpercentile(st, [2.5, 97.5])]

Cres = {}
for nome, ls, kw in [("principal", L, {}),
                     ("sem_covariavel_copia", L, {"com_copia": False}),
                     ("excluindo_piso", [l for l in L if not l["no_piso"]], {}),
                     ("sem_humano_loop", [l for l in L if l["contexto"] != "humano_loop"], {}),
                     ("sem_humano_loop_e_piso", [l for l in L if l["contexto"] != "humano_loop" and not l["no_piso"]], {}),
                     ("so_info_anterior_t-4..t-1", L, {"campo": "prev_antes"})]:
    Cres[nome] = {"n": len(ls), "rho_parcial": round(rho_parcial(ls, **kw), 3), "ic95_boot_prompt": boot_rho(ls, **kw)}
OUT["C_reconf_rho_parcial_passo16"] = Cres

# =============================================================== D-N0: reconferência no R2 (rep4 e pen0.5 com Δrep4=0)
sys.path.insert(0, str(R3 / "r3_D-juizes-confundidores"))
from confund import feats
J2 = EXP / "_laco/rodada2/julgamento"
t2 = {json.loads(l)["id"]: json.loads(l) for l in (J2 / "textos.jsonl").read_text().splitlines()}
g2 = json.loads((J2 / "_chave/gabarito.json").read_text())["gabarito"]
n2 = json.loads((J2 / "notas_juizes.json").read_text())
BR = {"XL-M": "calm_xl", "D-centroide-oficial": "centroide", "D-medoide-oficial": "medoide",
      "D-pen0.5-oficial": "pen_0.5", "D-pen1-oficial": "pen_1"}
r2 = []
for jz, nj in enumerate(n2):
    for x in nj["julgamentos"]:
        g = g2[x["id"]]
        if g["conjunto"] not in BR and g["conjunto"] not in ("H-P", "P-XL", "P-M"):
            continue
        t = t2[x["id"]]
        da = feats(t["texto_A"])["rep4"] - feats(t["texto_B"])["rep4"]
        r2.append(dict(j=jz, c=g["conjunto"], pid=g["prompt_id"], esc=x["escolha"], coer=x["coerencia"], dA=da,
                       lado=("A" if g["A"] == BR.get(g["conjunto"], "") else "B")))
Dn = {}
le1 = [r for r in r2 if r["coer"] <= 1 and abs(r["dA"]) > 0 and r["esc"] in ("A", "B")]
k = sum((r["esc"] == "A") == (r["dA"] < 0) for r in le1)
Dn["rep4_preve_coer_le_1"] = {"n": len(le1), "frac": round(k / len(le1), 4), "wilson": wilson(k, len(le1)),
                              "ic95_boot_cluster_prompt": boot_cluster_ratio([r["pid"] for r in le1],
                                                                             [(r["esc"] == "A") == (r["dA"] < 0) for r in le1],
                                                                             [1] * len(le1))[1]}
sem = [r for r in le1 if r["c"] != "D-centroide-oficial"]
k = sum((r["esc"] == "A") == (r["dA"] < 0) for r in sem)
Dn["rep4_preve_coer_le_1_sem_centroide"] = {"n": len(sem), "frac": round(k / len(sem), 4), "wilson": wilson(k, len(sem))}
for c in ("D-pen0.5-oficial", "D-pen1-oficial", "XL-M"):
    rc = [r for r in r2 if r["c"] == c]
    for nome, sub in (("todos", rc), ("delta_rep4_zero", [r for r in rc if abs(r["dA"]) < 1e-9])):
        v = sum(r["esc"] == r["lado"] for r in sub); e = sum(r["esc"] not in ("A", "B") for r in sub); d = len(sub) - v - e
        Dn[f"{c}_{nome}"] = {"n": len(sub), "v": v, "d": d, "e": e,
                             "pref_empate_meio": round((v + .5 * e) / len(sub), 4) if sub else None,
                             "pref_sem_empate": round(v / (v + d), 4) if v + d else None,
                             "wilson_sem_empate": wilson(v, v + d)}
# concordância R2
a = {x["id"]: x["escolha"] for x in n2[0]["julgamentos"]}; b = {x["id"]: x["escolha"] for x in n2[1]["julgamentos"]}
cm = [i for i in a if i in b]
Dn["concordancia_juizes_R2"] = round(sum(a[i] == b[i] for i in cm) / len(cm), 3)
OUT["D_N0_reconf_R2"] = Dn

json.dump(OUT, open(sys.argv[1] if len(sys.argv) > 1 else "/dev/stdout", "w"), ensure_ascii=False, indent=1, default=float)
