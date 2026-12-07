"""Reconferencia independente: diferencas pareadas braco-controle, bootstrap de contextos (semente 12345), + checagens."""
import json, sys
from pathlib import Path
import numpy as np
d = Path(sys.argv[1]); bracos = sys.argv[2].split(",")
def load(b):
    out = {}
    for s in (0, 1, 2):
        f = d / f"{b}_s{s}.json"
        if f.exists(): out[s] = json.load(open(f))
    return out
def M(x, m): return np.array([[l[m] for l in x[s]["por_contexto"]] for s in sorted(x)])
ctrl = load("es")
rng = np.random.default_rng(12345)
res = {}
for b in bracos:
    x = load(b)
    if not x: res[b] = "ausente"; continue
    ss = sorted(set(x) & set(ctrl)); xa = {s: x[s] for s in ss}; xc = {s: ctrl[s] for s in ss}
    # contexts identical?
    r = {"sementes": ss}
    for m in ["frac_moldes", "tv_conjunta", "nll_gerador", "distintos", "es_val", "acc_tok", "tv_marginal", "dist_sigma_mediana"]:
        try: A, B = M(xa, m), M(xc, m)
        except KeyError: continue
        D = (A - B).mean(0)  # por contexto, media das sementes
        C = len(D); bs = np.array([D[rng.integers(0, C, C)].mean() for _ in range(10000)])
        # t pareado sobre sementes
        r[m] = {"dif": float(D.mean()), "ic95_ctx": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                "dif_por_semente": [float(v) for v in (A - B).mean(1)], "braco": float(A.mean()), "controle": float(B.mean()),
                "frac_ctx_pos": float((D > 0).mean())}
    A, B = M(xa, "es_val"), M(xc, "es_val")
    r["piora_rel_es"] = float((B.mean() - A.mean()) / abs(B.mean()))
    r["razao_distintos"] = float(M(xa, "distintos").mean() / M(xc, "distintos").mean())
    # P(dif >= 0.2) under bootstrap
    A, B = M(xa, "frac_moldes"), M(xc, "frac_moldes"); D = (A - B).mean(0); C = len(D)
    bs = np.array([D[rng.integers(0, C, C)].mean() for _ in range(10000)])
    r["p_boot_dif_ge_0_2"] = float((bs >= 0.2).mean()); r["p_boot_dif_ge_0_1"] = float((bs >= 0.1).mean())
    r["ic95_ctx_razao_distintos"] = None
    Ad, Bd = M(xa, "distintos"), M(xc, "distintos")
    bb = [Ad[:, i].mean() / Bd[:, i].mean() for i in (rng.integers(0, C, C) for _ in range(4000))]
    r["ic95_ctx_razao_distintos"] = [float(np.percentile(bb, 2.5)), float(np.percentile(bb, 97.5))]
    res[b] = r
c0 = next(iter(ctrl.values()))
res["_controle_moldes_por_semente"] = [float(v) for v in M(ctrl, "frac_moldes").mean(1)]
res["_gerador"] = {k: float(np.mean([q[k] for q in c0["referencia_gerador"]])) for k in ("frac_moldes", "distintos", "tv_conjunta")}
res["_chaves_por_contexto"] = list(c0["por_contexto"][0].keys())
res["_n_contextos"] = len(c0["por_contexto"])
print(json.dumps(res, ensure_ascii=False))
