"""r5_F-beta-pequeno-16k — parte N0 (b), lacuna 6 da R4: no brinquedo (conjunta conhecida e forte), quanto o ES (β=1) reage à
destruição da conjunta em z (permutação por coordenada entre amostras), por ponto de acurácia perdido, contra a régua marginal
"inflar ×1,1"? Fontes de amostras em z: (V) conjunta verdadeira = μ_enc(b) + σ_enc(b)·ε com b ~ gerador; (H) cabeças já treinadas
(R4: es_s0 [2k], es_rep8_s0 [β=1, 16k], es_b0.25_16k_s0). CPU, AE congelado (md5 b52076…).

Por contexto (64) e fonte: n = 1000 amostras X; braços pareados (as MESMAS amostras rearranjadas/transformadas):
  orig; perm (cada coordenada permutada entre as n amostras: marginais exatas, conjunta destruída);
  inf10 / inf20 (z̄ + 1,1 / 1,2 (X − z̄)); ruido03 (X + 0,3·dp_coord·ε).
ES (perda, menor é melhor) = E‖X − y‖ − ½ E_{i≠j}‖X_i − X_j‖, y = μ_r + σ_r ε dos 200 primeiros blocos de referência do contexto
(alvos fixos por contexto, iguais em todos os braços e fontes). Decodificação argmax → acc_tok = concordância esperada com a
referência por posição (Σ_k Σ_v p̂_k(v) q_k(v) / K, q = 2000 blocos de referência) e frac_moldes.
Sensibilidade do braço = ΔES / Δacc (ΔES = ES_braço − ES_orig; Δacc = acc_orig − acc_braço), razão das médias nos contextos.
Previsão (4): sens(perm) ≤ 1/5 · sens(inf10), com IC (bootstrap de contextos) — em especial na conjunta verdadeira.
Uso: $PY n0_lacuna6.py --saida resultado_n0_lacuna6.json [--n 1000] [--rapido]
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

B = R.B
LACO = AQUI.parents[1]
D_R4 = LACO / "fila3050/saidas/r4_F-convergencia-brinquedo_bracos"
CABECAS = {"H_es2k_s0": ("es_s0", 32), "H_esrep8_16k_s0": ("es_rep8_s0", 32), "H_b025_16k_s0": ("es_b0.25_16k_s0", 32)}
BRACOS = ("orig", "perm", "inf10", "inf20", "inf30", "ruido03", "ruido10")


def es_perda(X, Y):
    n = X.shape[0]
    dxx = torch.cdist(X, X).sum() / (n * (n - 1))
    return float(torch.cdist(X, Y).mean() - 0.5 * dxx)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--saida", required=True)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--rapido", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    B.DEV = "cpu"
    t0 = time.time()
    ger, H = R.base_comum()
    ae = R.carregar_ae(str(AQUI / "_ae" / "ae.pt"))
    ctxs = list(range(8 if a.rapido else R.N_CTX))
    ref = R.montar_referencia(ger, 2000)
    cod = ger.moldes @ (R.V ** np.arange(R.K))
    fontes = {"V_verdadeira": None}
    for rot, (arq, ruido) in CABECAS.items():
        cab = B.Cabeca(H.shape[1], R.LAT, c=256, ruido=ruido)
        cab.load_state_dict(torch.load(D_R4 / f"{arq}.cabeca.pt", map_location="cpu", weights_only=True))
        cab.eval()
        fontes[rot] = cab
    rng = np.random.default_rng(31)
    g = torch.Generator().manual_seed(31)
    linhas = {f: [] for f in fontes}
    with torch.no_grad():
        for c in ctxs:
            rb = ref[c]["blocos"]
            q = [np.bincount(rb[:, k], minlength=R.V) / len(rb) for k in range(R.K)]
            mu_r, ls_r = ae.codificar(B.T(rb[:200]))
            Y = mu_r + ls_r.exp() * torch.randn(mu_r.shape, generator=g)
            for f, cab in fontes.items():
                if cab is None:
                    bv = ger.amostrar(np.full(a.n, c), rng)
                    mu, ls = ae.codificar(B.T(bv))
                    X = mu + ls.exp() * torch.randn(mu.shape, generator=g)
                else:
                    X = cab(H[[c]], a.n, g)[:, 0]
                m = X.mean(0, keepdim=True)
                perm = torch.stack([X[torch.randperm(a.n, generator=g), d] for d in range(X.shape[1])], 1)
                xs = {"orig": X, "perm": perm, "inf10": m + 1.1 * (X - m), "inf20": m + 1.2 * (X - m),
                      "ruido03": X + 0.3 * X.std(0, keepdim=True) * torch.randn(X.shape, generator=g),
                      "inf30": m + 1.3 * (X - m), "ruido10": X + 1.0 * X.std(0, keepdim=True) * torch.randn(X.shape, generator=g)}
                lin = {"ctx": c, "marginais_perm_max_abs_dif": float((perm.sort(0).values - X.sort(0).values).abs().max())}
                for b, Z in xs.items():
                    bl = ae.logits(Z).argmax(-1).numpy()
                    acc = float(np.mean([(np.bincount(bl[:, k], minlength=R.V) / a.n * q[k]).sum() for k in range(R.K)]))
                    lin[b] = {"es": es_perda(Z, Y), "acc_tok": acc, "frac_moldes": float(np.isin(bl @ (R.V ** np.arange(R.K)), cod).mean()),
                              "tv_conjunta": R.tv_conjunta(ger, c, bl)}
                linhas[f].append(lin)
            if c % 8 == 0:
                print(f"[{time.time() - t0:5.0f}s] ctx {c}", flush=True)
    C = len(ctxs)
    boots = [np.random.default_rng(7 + i).integers(0, C, C) for i in range(2000)]
    res = {}
    for f, L in linhas.items():
        def v(b, m):
            return np.array([l[b][m] for l in L])
        r = {"medias": {b: {m: float(v(b, m).mean()) for m in ("es", "acc_tok", "frac_moldes", "tv_conjunta")} for b in BRACOS}}
        for acc_m in ("acc_tok", "frac_moldes"):
            sens, sens_b = {}, {}
            for b in BRACOS[1:]:
                dE = v(b, "es") - v("orig", "es")
                dA = v("orig", acc_m) - v(b, acc_m)
                sens[b] = float(dE.mean() / dA.mean()) if dA.mean() != 0 else float("nan")
                sens_b[b] = np.array([dE[ix].mean() / dA[ix].mean() for ix in boots])
                r[f"dES_{b}"] = {"dif": float(dE.mean()), "ic95": [float(x) for x in np.percentile([dE[ix].mean() for ix in boots], [2.5, 97.5])],
                                 "rel": float(dE.mean() / abs(v("orig", "es").mean()))}
                r[f"dacc_{acc_m}_{b}"] = {"queda": float(dA.mean()), "rel": float(dA.mean() / v("orig", acc_m).mean()),
                                          "ic95": [float(x) for x in np.percentile([dA[ix].mean() for ix in boots], [2.5, 97.5])]}
            razao = sens["perm"] / sens["inf10"]
            rb_ = sens_b["perm"] / sens_b["inf10"]
            rb_ = rb_[np.isfinite(rb_)]
            r[f"sens_{acc_m}"] = sens
            r[f"razao_perm_sobre_inf10_{acc_m}"] = {"razao": float(razao), "ic95": [float(x) for x in np.percentile(rb_, [2.5, 97.5])],
                                                    "P4_le_0_2": bool(razao <= 0.2), "P4_ic_sup_le_0_2": bool(np.percentile(rb_, 97.5) <= 0.2)}
            for regua in ("inf20", "inf30", "ruido03", "ruido10"):
                rr = sens_b["perm"] / sens_b[regua]
                rr = rr[np.isfinite(rr)]
                r[f"razao_perm_sobre_{regua}_{acc_m}"] = {"razao": float(sens["perm"] / sens[regua]),
                                                          "ic95": [float(x) for x in np.percentile(rr, [2.5, 97.5])]}
        r["controle_marginais_perm_max"] = float(max(l["marginais_perm_max_abs_dif"] for l in L))
        res[f] = r
    sys.path.insert(0, str(LACO.parent / "CALM_T6/src"))
    from calm_t6.registro import metadados, salvar_json
    salvar_json(Path(a.saida), {"meta": metadados("r5 F-beta-pequeno-16k N0(b) lacuna 6: sensibilidade do ES à conjunta no brinquedo",
                                                  dispositivo="cpu", segundos_total=time.time() - t0, threads=a.threads),
                                "config": {**vars(a), "cabecas": {k: str(D_R4 / f"{v[0]}.cabeca.pt") for k, v in CABECAS.items()},
                                           "ae": str(AQUI / "_ae/ae.pt"), "alvos": "200 primeiros blocos de referência, μ+σε, 1 sorteio",
                                           "bootstrap": "2000 réplicas de contextos"},
                                "resultados": res, "por_contexto": linhas})
    for f, r in res.items():
        print(f, {b: {m: round(x, 4) for m, x in d.items()} for b, d in r["medias"].items()})
        for regua in ("inf10", "inf30", "ruido03", "ruido10"):
            print("   razão perm/" + regua, "acc_tok", r[f"razao_perm_sobre_{regua}_acc_tok"], "moldes", r[f"razao_perm_sobre_{regua}_frac_moldes"])
    print(f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
