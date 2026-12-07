"""Validador adversarial (métrica): o ganho da conjunta é ajuste ao contexto ou prior de frequência?
Reroda só o conjunto c (64 amostras da cabeça, 60 posições), regras argmax/conjunta/placebo2 + 2 placebos novos:
 sig_only: max −Σ log σ_enc(t) (só o termo de determinante); maha: Mahalanobis com σ(t) sem o termo −Σlogσ.
Pontua com Pythia-1b condicional (ctx) e incondicional (só BOS) -> PMI = cond − incond."""
import os, sys, json, time
from pathlib import Path
AQUI = Path(__file__).resolve().parent; PAI = AQUI.parent
os.environ.setdefault("HF_HOME", str(PAI.parents[3] / "_dados" / "hf"))
sys.path.insert(0, str(PAI))
import numpy as np, torch
import comum as C
from pontuar import pontuar_blocos
TOPK = 4

@torch.no_grad()
def regras(ae, Z, dev, sc):
    lsm = torch.log_softmax(C.logits_dec(ae, Z), -1)
    val, idx = lsm.topk(TOPK, -1)
    g = torch.cartesian_prod(*[torch.arange(TOPK, device=dev)] * 4)
    cand = torch.stack([idx[:, k, g[:, k]] for k in range(4)], -1)
    slsm = sum(val[:, k, g[:, k]] for k in range(4))
    uniq, inv = torch.unique(cand.reshape(-1, 4), dim=0, return_inverse=True)
    mu_u, ls_u = C.codificar(ae, uniq, dev)
    n, Kc = cand.shape[:2]
    S = {k: torch.empty((n, Kc), device=dev) for k in ("conj", "p2", "sig", "maha")}
    for i in range(n):
        ii = inv[i*Kc:(i+1)*Kc]; mu, ls = mu_u[ii], ls_u[ii]; dz = Z[i][None] - mu
        m = -0.5 * ((dz / ls.exp())**2).sum(-1); d = -ls.sum(-1)
        S["conj"][i] = m + d; S["maha"][i] = m; S["sig"][i] = d
        S["p2"][i] = -0.5 * (dz**2).sum(-1) / sc**2
    def esc(prim):
        best = prim.max(1, keepdim=True).values
        s = torch.where(prim == best, slsm, torch.full_like(slsm, -float("inf")))
        return cand[torch.arange(n, device=dev), s.argmax(1)].cpu().numpy()
    out = {"argmax": lsm.argmax(-1).cpu().numpy()}
    for k, nm in (("conj", "conjunta"), ("p2", "placebo2"), ("sig", "sig_only"), ("maha", "maha")):
        out[nm] = esc(S[k])
    # decomposição na escolha da conjunta: quanto do score vem de cada termo (conj vs argmax)
    ar = torch.arange(n, device=dev)
    ia = (cand == lsm.argmax(-1)[:, None, :]).all(-1).float().argmax(1)
    ic = torch.where(S["conj"] == S["conj"].max(1, keepdim=True).values, slsm, torch.full_like(slsm, -float("inf"))).argmax(1)
    out["_dmaha"] = float((S["maha"][ar, ic] - S["maha"][ar, ia]).mean()); out["_dsig"] = float((S["sig"][ar, ic] - S["sig"][ar, ia]).mean())
    return out

def main():
    t0 = time.time(); dev = os.environ.get("DEV","cpu")
    from calm_t6.upstream import carregar_calm, carregar_tokenizer
    tl = carregar_tokenizer("m")
    sel, pos500, _, conf60 = C.posicoes_60(tl)
    modelo = carregar_calm("m", device=dev); cab, ae = modelo.generative_head, modelo.ae_model
    H = C.h_por_doc(modelo, {p["doc"]: p["ids_doc"] for p in pos500}, dev)
    X64 = C.amostras_r4(cab, H, sel, dev)
    _, ls_all = C.codificar(ae, torch.tensor([p["y"] for p in pos500], device=dev), dev)
    sc = float(ls_all.exp().mean())
    ab = []; dm = []; ds = []
    for p in sel:
        r = regras(ae, X64[(p["doc"], p["j"])], dev, sc); dm.append(r.pop("_dmaha")); ds.append(r.pop("_dsig"))
        ab.append((p, r))
    print("calm ok", time.time()-t0, "sigma_const", sc, "dmaha", np.mean(dm), "dsig", np.mean(ds), flush=True)
    del modelo, cab, ae, H, X64
    from amostrador_lm import AmostradorLM
    P = C.Pontuador.__new__(C.Pontuador); P.sc = AmostradorLM("EleutherAI/pythia-1b", dev, dtype=torch.float32 if dev=="cpu" else torch.float16)
    REG = ("argmax", "conjunta", "placebo2", "sig_only", "maha")
    res = []
    for p, r in ab:
        sr = P.pontuar(tl, p["ctx"], {k: r[k] for k in REG})
        # incondicional: mesmos textos, contexto vazio (só BOS)
        txts = list(dict.fromkeys(s for k in REG for s in sr[k]["txt"] if s is not None))
        lu, _ = pontuar_blocos(P.sc, "", txts); mu = dict(zip(txts, lu))
        row = {"doc": p["doc"], "j": p["j"]}
        for k in REG:
            lp = sr[k]["lp"]; tx = sr[k]["txt"]; nt = sr[k]["ntok"]
            ok = [i for i in range(len(lp)) if lp[i] is not None]
            row[k] = {"cond": [lp[i] for i in ok], "inc": [mu[tx[i]] for i in ok], "ntok": [nt[i] for i in ok], "idx": ok}
        row["igual_conj_sig"] = float((r["conjunta"] == r["sig_only"]).all(1).mean())
        row["troca_conj"] = float((r["conjunta"] != r["argmax"]).any(1).mean())
        res.append(row)
    media, _, _ = C.boot_docs([x["doc"] for x in res], B=5000)
    an = {}
    for k in REG[1:]:
        for met in ("cond", "inc", "pmi"):
            v = []
            for x in res:
                f = (lambda d: np.array(d["cond"]) - np.array(d["inc"])) if met == "pmi" else (lambda d, met=met: np.array(d[met]))
                v.append(np.median(f(x[k])) - np.median(f(x["argmax"])))
            an[f"{k}-argmax {met} (dif medianas)"] = media(np.array(v))
        # pareado por amostra (só amostras válidas nos dois)
        for met in ("cond", "pmi"):
            v = []
            for x in res:
                a = dict(zip(x["argmax"]["idx"], (np.array(x["argmax"]["cond"]) - (np.array(x["argmax"]["inc"]) if met == "pmi" else 0))))
                b = dict(zip(x[k]["idx"], (np.array(x[k]["cond"]) - (np.array(x[k]["inc"]) if met == "pmi" else 0))))
                cm = [b[i] - a[i] for i in a if i in b]
                v.append(np.median(cm))
            an[f"{k}-argmax {met} (mediana dif por amostra)"] = media(np.array(v))
    an["igual_conj_sig_only"] = float(np.mean([x["igual_conj_sig"] for x in res]))
    an["troca_conj"] = float(np.mean([x["troca_conj"] for x in res]))
    an["ntok"] = {k: float(np.mean([t for x in res for t in x[k]["ntok"]])) for k in REG}
    an["decomp_score_conj_vs_argmax"] = {"dmaha": float(np.mean(dm)), "dsig": float(np.mean(ds))}
    for k, v in an.items(): print(k, v)
    json.dump({"analise": an, "segundos": time.time()-t0}, open(sys.argv[1], "w"), indent=1, default=float)

main()
