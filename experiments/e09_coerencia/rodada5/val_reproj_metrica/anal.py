import json, numpy as np, sys
from scipy.stats import spearmanr, rankdata
sys.path.insert(0, "<RAIZ_LINUX>/experimentos/_laco/rodada5/r5_B-cabeca-vs-decoder")
import comum as C
R = json.load(open("<RAIZ_LINUX>/experimentos/_laco/rodada5/_val_reproj_metrica/dados.json"))["rows"]
for r in R:
    for k in r:
        if k not in ("doc", "j"): r[k] = np.array(r[k], float)
docs = [r["doc"] for r in R]
media, _, _ = C.boot_docs(docs, B=2000)
def partial(r, x, y, covs):
    ok = np.isfinite(r[y]) & np.all([np.isfinite(r[c]) for c in covs], 0) if covs else np.isfinite(r[y])
    def res(v):
        v = rankdata(v[ok])
        if not covs: return v
        Z = np.column_stack([np.ones(ok.sum())] + [rankdata(r[c][ok]) for c in covs])
        return v - Z @ np.linalg.lstsq(Z, v, rcond=None)[0]
    a, b = res(r[x]), res(r[y])
    return float(np.corrcoef(a, b)[0, 1])
for r in R:
    r["lptok"] = r["lp"] / r["ntok"]
def show(nome, f):
    m = media([f(r) for r in R]); print(f"{nome:55s} {m['ponto']:+.3f} [{m['ic95'][0]:+.3f};{m['ic95'][1]:+.3f}]")
print("== Spearman intra-posição (média sobre 60, IC por doc) ==")
show("reproj vs lp (reprodução)", lambda r: partial(r, "reproj", "lp", []))
for c in ["ntok", "oov", "copia", "dup", "dm", "dmu", "conf"]:
    show(f"{c} vs lp", lambda r, c=c: partial(r, c, "lp", []))
    show(f"reproj vs {c}", lambda r, c=c: partial(r, "reproj", c, []))
show("reproj vs lp/ntok", lambda r: partial(r, "reproj", "lptok", []))
show("parcial reproj~lp | ntok", lambda r: partial(r, "reproj", "lp", ["ntok"]))
show("parcial reproj~lp | ntok,oov", lambda r: partial(r, "reproj", "lp", ["ntok", "oov"]))
show("parcial reproj~lp | ntok,oov,copia,dup", lambda r: partial(r, "reproj", "lp", ["ntok", "oov", "copia", "dup"]))
show("parcial reproj~lp | conf", lambda r: partial(r, "reproj", "lp", ["conf"]))
show("parcial reproj~lp | dm", lambda r: partial(r, "reproj", "lp", ["dm"]))
show("parcial reproj~lp | ntok,oov,copia,dup,dm,conf", lambda r: partial(r, "reproj", "lp", ["ntok", "oov", "copia", "dup", "dm", "conf"]))
show("parcial conf~lp | reproj", lambda r: partial(r, "conf", "lp", ["reproj"]))
print("== seleção: mediana lp das 8 de 64 escolhidas por critério, menos mediana das 64 ==")
def selg(r, key, sign=1, k=8, alvo="lp"):
    ok = np.isfinite(r[alvo]); v = r[key][ok] * sign; L = r[alvo][ok]
    return float(np.median(L[np.argsort(v)[:k]]) - np.median(L))
for key, s in [("reproj", 1), ("conf", -1), ("dm", 1), ("ntok", 1), ("dup", -1), ("copia", -1), ("dmu", 1)]:
    show(f"top8 por {key}{'(-)' if s<0 else ''}: Δlp", lambda r, key=key, s=s: selg(r, key, s))
    show(f"top8 por {key}{'(-)' if s<0 else ''}: Δlp/tok", lambda r, key=key, s=s: selg(r, key, s, alvo="lptok"))
# atributos do selecionado por reproj
for a in ["ntok", "oov", "copia", "dup"]:
    show(f"top8 reproj: Δ{a} (sel - todas)", lambda r, a=a: float(np.nanmean(r[a][np.argsort(r["reproj"])[:8]]) - np.nanmean(r[a])))
# só blocos com 4 tokens pythia e oov=0
def strat(r):
    ok = (r["ntok"] == 4) & (r["oov"] == 0) & np.isfinite(r["lp"])
    return partial({k: (v[ok] if isinstance(v, np.ndarray) else v) for k, v in r.items()}, "reproj", "lp", []) if ok.sum() >= 8 else np.nan
show("reproj vs lp só ntok==4 & oov==0", strat)
print("n posições com >=8 nesse estrato:", sum(np.isfinite(strat(r)) for r in R))
