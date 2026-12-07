"""r3_F-objetivo-conjunta, parte 1 (sem treino): separação padronizada de escores entre a conjunta verdadeira e o produto
das marginais, no latente do brinquedo (d = 16; AE congelado de _ae/ae.pt).

Por contexto: F = conjunta verdadeira no latente (y = μ + σε de blocos verdadeiros); G = produto das marginais com as mesmas
marginais exatas: (i) coordenadas do latente permutadas entre amostras; (ii) colunas de token permutadas, codificadas.
Observação y ~ verdadeira (reservatório separado). Δ = S(G, y) − S(F, y) por sorteio (m amostras novas, y novo);
separação = média(Δ)/dp(Δ) sobre R sorteios; média dos 64 contextos. Escores orientados negativamente.
Uso: python parte1.py [--rapido] [--threads 2]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import brinquedo_r3 as R  # noqa: E402


def es_neg(X, y, beta):
    """X (R, m, D), y (R, D) -> (R,) = E||X−y||^β − ½ E_{i≠j}||X_i−X_j||^β (menor é melhor)."""
    m = X.shape[1]
    d1 = (X - y[:, None]).norm(dim=-1) ** beta
    D = torch.cdist(X, X) ** beta
    return d1.mean(1) - 0.5 * D.sum((1, 2)) / (m * (m - 1))


def vs_neg(X, y, p):
    D = X.shape[-1]
    iu = torch.triu_indices(D, D, 1)
    vx = ((X[..., iu[0]] - X[..., iu[1]]).abs() ** p).mean(1)          # (R, P)
    vy = (y[..., iu[0]] - y[..., iu[1]]).abs() ** p                     # (R, P)
    return ((vy - vx) ** 2).sum(-1)


ESCORES = {"es_b1": (es_neg, 1.0), "es_b0.5": (es_neg, 0.5), "es_b0.25": (es_neg, 0.25),
           "vs_p0.5": (vs_neg, 0.5), "vs_p1": (vs_neg, 1.0)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rapido", action="store_true")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--ae", default=str(AQUI / "_ae/ae.pt"))
    ap.add_argument("--R", type=int, default=400)
    ap.add_argument("--pool", type=int, default=20000)
    ap.add_argument("--saida", default=str(AQUI / "parte1.json"))
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    t0 = time.time()
    ger, _ = R.base_comum()
    ae = R.carregar_ae(a.ae)
    ctxs = list(range(8 if a.rapido else R.N_CTX))
    Rr = 50 if a.rapido else a.R
    rng = np.random.default_rng(31337)
    torch.manual_seed(31337)
    subconj = {"d16": list(range(16)), "d4": list(range(4))}
    res = {}  # (versao, m, d, escore) -> lista por contexto
    with torch.no_grad():
        for c in ctxs:
            bl = ger.amostrar(np.full(a.pool, c), rng)
            mu, ls = ae.codificar(R.B.T(bl))
            y_true = mu + torch.randn_like(mu) * ls.exp()
            bl_o = ger.amostrar(np.full(a.pool, c), rng)                      # reservatório das observações
            mu_o, ls_o = ae.codificar(R.B.T(bl_o))
            y_obs = mu_o + torch.randn_like(mu_o) * ls_o.exp()
            prod_lat = torch.stack([y_true[torch.from_numpy(rng.permutation(a.pool)), j] for j in range(R.LAT)], 1)
            blp = np.stack([rng.permutation(bl[:, k]) for k in range(R.K)], 1)
            mup, lsp = ae.codificar(R.B.T(blp))
            prod_tok = mup + torch.randn_like(mup) * lsp.exp()
            for m in (8, 100):
                iF = torch.from_numpy(np.stack([rng.choice(a.pool, m, replace=False) for _ in range(Rr)]))
                iG = torch.from_numpy(np.stack([rng.choice(a.pool, m, replace=False) for _ in range(Rr)]))
                iy = torch.from_numpy(rng.choice(a.pool, Rr, replace=False))
                for dn, dims in subconj.items():
                    Fx = y_true[iF][..., dims]
                    yy = y_obs[iy][..., dims]
                    for vn, pool_g in (("i_latente", prod_lat), ("ii_token", prod_tok)):
                        if dn == "d4" and vn == "ii_token":
                            continue
                        Gx = pool_g[iG][..., dims]
                        for en, (f, par) in ESCORES.items():
                            dlt = (f(Gx, yy, par) - f(Fx, yy, par)).double()
                            res.setdefault(f"{vn}|m{m}|{dn}|{en}", []).append(
                                {"ctx": c, "media_delta": float(dlt.mean()), "dp_delta": float(dlt.std()),
                                 "sep": float(dlt.mean() / dlt.std()), "frac_delta_pos": float((dlt > 0).float().mean())})
            print(f"[{time.time() - t0:5.0f}s] ctx {c}", flush=True)
    resumo = {}
    for k, ls_ in res.items():
        seps = np.array([l["sep"] for l in ls_])
        bs = [np.mean(np.random.default_rng(i).choice(seps, len(seps))) for i in range(2000)]
        resumo[k] = {"sep_media_ctx": float(seps.mean()), "ic95_boot_ctx": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                     "sep_mediana_ctx": float(np.median(seps)),
                     "frac_delta_pos_media": float(np.mean([l["frac_delta_pos"] for l in ls_]))}
    razoes = {}
    for vn in ("i_latente", "ii_token"):
        for m in (8, 100):
            for dn in subconj:
                b = f"{vn}|m{m}|{dn}|es_b1"
                if b not in resumo:
                    continue
                razoes[f"{vn}|m{m}|{dn}"] = {en: resumo[f"{vn}|m{m}|{dn}|{en}"]["sep_media_ctx"] / resumo[b]["sep_media_ctx"]
                                             for en in ESCORES}
    k0 = "i_latente|m8|d16"
    prev = {"es_b1_sep_lt_0_5": bool(resumo[f"{k0}|es_b1"]["sep_media_ctx"] < 0.5),
            "vs_p0.5_ge_5x_es_b1": bool(razoes[k0]["vs_p0.5"] >= 5),
            "algum_escore_ge_3x_es_b1": bool(max(v for e, v in razoes[k0].items() if e != "es_b1") >= 3)}
    out = {"config": vars(a), "contextos": len(ctxs), "R_sorteios": Rr, "resumo": resumo, "razoes_sobre_es_b1": razoes,
           "previsao_parte1": prev, "por_contexto": res,
           "nota": "sep = média(Δ)/dp(Δ) por sorteio único (sinal por exemplo de treino); Δ>0 = o escore prefere a conjunta."}
    sys.path.insert(0, str(AQUI.parents[2] / "CALM_T6/src"))
    from calm_t6.registro import metadados, salvar_json
    salvar_json(Path(a.saida), {"meta": metadados("r3_F-objetivo-conjunta parte 1: separação de escores conjunta × produto de marginais",
                                                  segundos_total=time.time() - t0, threads=a.threads), **out})
    print(json.dumps({"resumo": resumo, "razoes": razoes, "previsao": prev}, indent=1))


if __name__ == "__main__":
    main()
