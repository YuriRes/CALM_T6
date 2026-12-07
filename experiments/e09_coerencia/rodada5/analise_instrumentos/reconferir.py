"""Reconferência independente (analista instrumentos, R5). Só CPU, só JSONs."""
import json, sys, numpy as np
from collections import defaultdict
from pathlib import Path
E = Path("<RAIZ_LINUX>/experimentos")
L = E / "_laco"
out = {}
def boot_cluster(grupos, vals_fn, B=5000, seed=12345):
    rng = np.random.default_rng(seed)
    g = np.asarray(grupos); ug = np.unique(g); idx = {u: np.where(g == u)[0] for u in ug}
    reps = []
    for _ in range(B):
        s = rng.choice(ug, len(ug)); ii = np.concatenate([idx[u] for u in s])
        reps.append(vals_fn(ii))
    reps = np.array(reps, float); reps = reps[np.isfinite(reps)]
    return [float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5))]
def media_ic(gr, v, B=5000):
    v = np.asarray(v, float); return {"ponto": float(v.mean()), "ic95": boot_cluster(gr, lambda ii: v[ii].mean(), B), "n": int(len(v))}

# ---------------- 1. C-vazamento-cabecas
d = json.load(open(L / "fila3050/saidas/r5_C-vazamento-cabecas.json"))
P = d["por_posicao_vazamento"]
doc = [p["doc"] for p in P]
o = np.array([p["oficial"]["med"] for p in P]); b = np.array([p["b"]["med"] for p in P]); c = np.array([p["c"]["med"] for p in P])
r1 = {"b-oficial": media_ic(doc, b - o), "c-oficial": media_ic(doc, c - o), "c-b": media_ic(doc, c - b),
      "n_validas_min": int(min(min(p[k]["n_validas"] for k in ("oficial", "b", "c")) for p in P))}
C = d["por_posicao_cobertura"]; N = d["cobertura"]["N"]
from scipy.special import gammaln
def cob(K, n):
    K = np.asarray(K); r = np.zeros(len(K))
    m = N - K >= n
    r[m] = 1 - np.exp(gammaln(N - K[m] + 1) - gammaln(N - K[m] - n + 1) - gammaln(N + 1) + gammaln(N - n + 1))
    r[~m] = 1.0
    return r
docc = [p["doc"] for p in C]
for n in (8, 128):
    cv = {a: cob([p[a]["K"] for p in C], n) for a in ("oficial", "b", "c")}
    for a in ("b", "c"):
        x, y = cv[a], cv["oficial"]
        r1[f"cob{n}_{a}/oficial"] = {"ponto": float(x.sum() / y.sum()), "ic95": boot_cluster(docc, lambda ii: x[ii].sum() / y[ii].sum())}
K = {a: np.array([p[a]["K"] for p in C], float) for a in ("oficial", "b", "c")}
r1["acc_b/oficial"] = {"ponto": float(K["b"].sum() / K["oficial"].sum()), "ic95": boot_cluster(docc, lambda ii: K["b"][ii].sum() / K["oficial"][ii].sum())}
r1["frac_posicoes_K_b_gt_oficial"] = float((K["b"] > K["oficial"]).mean()); r1["frac_K_b_lt_oficial"] = float((K["b"] < K["oficial"]).mean())
r1["n_pos_com_K>0_algum"] = int(((K["b"] + K["oficial"] + K["c"]) > 0).sum())
out["C-vazamento-cabecas"] = r1

# ---------------- 2. G-pontuador-nativo
dn = json.load(open(E / "_spark/calm-fila/r5_G-pontuador-nativo.json"))
PP = [p for p in dn["por_posicao"] if p["estrato"] == "aberta"]
f = lambda p, k: float(p[k]) if p[k] is not None else np.nan
ok = [p for p in PP if all(np.isfinite(f(p, k)) for k in ("med_xl_nat", "med_pythia410m_nat", "med_xl_ref", "med_pythia410m_ref"))]
gd = [p["doc"] for p in ok]
gn = np.array([f(p, "med_xl_nat") - f(p, "med_pythia410m_nat") for p in ok])
gr = np.array([f(p, "med_xl_ref") - f(p, "med_pythia410m_ref") for p in ok])
r2 = {"n": len(ok), "gap_nat": media_ic(gd, gn), "gap_ref": media_ic(gd, gr), "nat_menos_ref": media_ic(gd, gn - gr)}
# canonicidade: refaz o filtro de blocos do rodar.py para alinhar lp por amostra do XL
try:
    from transformers import AutoTokenizer
    tl = AutoTokenizer.from_pretrained(str(E / "CALM_T6/checkpoints/CALM-M"))
    R4 = {(int(x["doc"]), int(x["j"])): x for x in json.load(open(E / "_spark/calm-fila/r4_C-vazamento-reverso_calm.json"))["resultado"]["xl"]}
    gcan, gnc, gdd, gfull, frac_nc = [], [], [], [], []
    for p in ok:
        x = R4[(int(p["doc"]), int(p["j"]))]
        can = []
        for bl in x["blocos"]:
            bl = [int(t) for t in bl]
            if any(t >= 128000 for t in bl): continue
            s = tl.decode(bl, clean_up_tokenization_spaces=False)
            if not s.strip(): continue
            can.append(tl(s, add_special_tokens=False)["input_ids"] == bl)
        lpx = np.array(p["lp_nativo_por_amostra"]["xl"], float); lpp = np.array(p["lp_nativo_por_amostra"]["pythia410m"], float)
        can = np.array(can)
        if len(can) != len(lpx): continue
        frac_nc.append(1 - can.mean())
        if can.sum() >= 8:
            gcan.append(np.median(lpx[can]) - np.median(lpp)); gfull.append(np.median(lpx) - np.median(lpp)); gdd.append(p["doc"])
    gcan, gfull = np.array(gcan), np.array(gfull)
    r2["canonicos_xl"] = {"n_pos": len(gcan), "frac_nao_canonico_media": float(np.mean(frac_nc)),
                          "gap_nat_so_canonicos": media_ic(gdd, gcan), "gap_nat_todos_mesmas_pos": media_ic(gdd, gfull)}
    # penalidade dos não canônicos: lp nativo médio canônico vs não canônico no XL (agregado)
except Exception as e:
    r2["canonicos_xl"] = {"erro": repr(e)}
vt = np.array([f(p, "med_verdadeiro_nat") - f(p, "med_verdadeiro_ref") for p in ok])
r2["sanidade_verdadeiro"] = {"mediana": float(np.median(vt)), "frac_dentro_3": float((np.abs(vt) <= 3).mean())}
out["G-pontuador-nativo"] = r2

# ---------------- 3. N0 perfil: PISO também sob o nativo?
from scipy.stats import spearmanr
v4 = {(int(p["doc"]), int(p["j"])): p for p in json.load(open(L / "fila3050/saidas/r4_C-vazamento-reverso.json"))["por_posicao"]}
H, vn, vr, dd = [], [], [], []
for p in ok:
    q = v4.get((int(p["doc"]), int(p["j"])))
    if q is None or q.get("med_gpt2medium") is None: continue
    H.append(-q["med_gpt2medium"]); vn.append(-(f(p, "med_xl_nat") - f(p, "med_pythia410m_nat"))); vr.append(-(f(p, "med_xl_ref") - f(p, "med_pythia410m_ref"))); dd.append(p["doc"])
H, vn, vr = map(np.array, (H, vn, vr))
r3 = {"n": len(H), "rho_H_vaz_nat": {"ponto": float(spearmanr(H, vn)[0]), "ic95": boot_cluster(dd, lambda ii: spearmanr(H[ii], vn[ii])[0], 2000)},
      "rho_H_vaz_ref_regerado": {"ponto": float(spearmanr(H, vr)[0]), "ic95": boot_cluster(dd, lambda ii: spearmanr(H[ii], vr[ii])[0], 2000)}}
q1 = H <= np.quantile(H, 0.2); r3["vaz_nat_quintil_baixo_H"] = float(vn[q1].mean())
out["perfil-N0-sob-nativo"] = r3

# ---------------- 4. G-reverso-como-juiz: recomputa a partir de notas + d_*
dj = json.load(open(L / "fila3050/saidas/r5_G-reverso-como-juiz.json"))
IT = {(x["rodada"], x["id"]): x for x in dj["itens"]}
def notas(c):
    d = json.load(open(c))
    if isinstance(d, dict) and "juizes" in d: d = d["juizes"]
    if isinstance(d, dict): d = [{"juiz": k, "julgamentos": v if isinstance(v, list) else v.get("julgamentos", [])} for k, v in d.items()]
    return [{x["id"]: x for x in j.get("julgamentos", []) if "id" in x} for j in d]
ys = defaultdict(list)
for r in ("R2", "R3", "R4"):
    ns = notas(L / f"rodada{r[1]}/julgamento/notas_juizes.json")
    if r == "R3": ns = [n for n in ns if len(n) > 50]
    for n in ns:
        for iid, x in n.items():
            if (r, iid) in IT and x.get("escolha") in ("A", "B"): ys[(r, iid)].append(1.0 if x["escolha"] == "A" else 0.0)
U = []
for k, v in ys.items():
    it = IT[k]
    if not all(np.isfinite(it[m]) for m in ("d_gpt2_bruta", "d_rev_dedup", "d_rep4", "d_ctl_dedup")): continue
    m = np.mean(v)
    if m == 0.5: continue
    U.append((k, float(m > 0.5)))
def regra(it, nome):
    dr = it["d_rep4"]
    if nome == "hibrida": return float(dr < 0) if abs(dr) > 0.05 else float(it["d_gpt2_bruta"] < 0)
    return float(it[f"d_{nome}"] < 0)
r4 = {}
filtros = {"todos": lambda it: True, "fora_XLT1": lambda it: "XLT1" not in it["conjunto"],
           "sem_textos_pythia": lambda it: not any(s in it["conjunto"] for s in ("H-P", "P-XL", "P-M", "P1puro")),
           "sem_pythia_e_fora_XLT1": lambda it: "XLT1" not in it["conjunto"] and not any(s in it["conjunto"] for s in ("H-P", "P-XL", "P-M", "P1puro"))}
for fn, fl in filtros.items():
    UU = [(k, y) for k, y in U if fl(IT[k])]
    g = [IT[k]["prompt_k"] for k, _ in UU]
    h = np.array([float(regra(IT[k], "hibrida") == y) for k, y in UU]); rv = np.array([float(regra(IT[k], "rev_dedup") == y) for k, y in UU])
    r4[fn] = {"n": len(UU), "hibrida": float(h.mean()), "rev_dedup": float(rv.mean()), "dif": media_ic(g, rv - h, 4000)}
out["G-reverso-como-juiz"] = r4
json.dump(out, open(Path(__file__).parent / "reconferencia.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps(out, indent=1, ensure_ascii=False))
