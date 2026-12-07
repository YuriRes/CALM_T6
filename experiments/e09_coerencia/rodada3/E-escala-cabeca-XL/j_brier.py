"""r3_E-escala-cabeca-XL — parte N0 (CPU): índice de conjunta J = Brier-4 / Brier-1 por bloco do BrierLM oficial.

Entradas (protocolo oficial, block_size 8192, 35 blocos, bf16, Spark): M sementes 1–10 (as 10 primeiras das 840:
_spark/calm-m-brierlm/e1_bs8192_s1-10.json), L e XL sementes 1–10 (_spark/calm-fila/e2_{l,xl}_bs8192_s1-10.json).
Por bloco b e modelo: B_n(b) = média das 10 sementes; J(b) = B4(b)/B1(b).
  * J agregado = Σ_b B4 / Σ_b B1; razão J_XL/J_M com bootstrap pareado por bloco (10.000 reamostras);
  * ajuste por log B1: regressão log J = α + β·log B1 + γ·[XL] (70 pontos, β comum), γ = efeito do XL a B1 igual;
    exp(γ) com bootstrap pareado por bloco;
  * sensibilidade: J/B1³ (razão contra a independência entre posições: sob independência B4 ≈ B1⁴ grosso modo).
Previsão registrada: J_XL/J_M ajustado ≥ 1,15 com IC excluindo 1.
Uso: python3 j_brier.py --saida resultado_n0_J.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
EXP = AQUI.parents[2]
FONTES = {"m": EXP / "_spark/calm-m-brierlm/e1_bs8192_s1-10.json",
          "l": EXP / "_spark/calm-fila/e2_l_bs8192_s1-10.json",
          "xl": EXP / "_spark/calm-fila/e2_xl_bs8192_s1-10.json"}


def carregar(f):
    d = json.load(open(f))
    sem = [s["semente"] for s in d["por_semente"]]
    pb = np.asarray([s["por_bloco"] for s in d["por_semente"]], dtype=np.float64)    # (sementes, blocos, 4)
    return d, sem, pb.mean(0)


def ajuste(B1a, B4a, B1b, B4b):
    """log J = α + β log B1 + γ·[b]; devolve γ."""
    y = np.log(np.r_[B4a / B1a, B4b / B1b])
    X = np.c_[np.ones(len(y)), np.log(np.r_[B1a, B1b]), np.r_[np.zeros(len(B1a)), np.ones(len(B1b))]]
    return float(np.linalg.lstsq(X, y, rcond=None)[0][2]), float(np.linalg.lstsq(X, y, rcond=None)[0][1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--saida", required=True)
    ap.add_argument("--n-bootstrap", type=int, default=10000)
    args = ap.parse_args()
    dados, info = {}, {}
    for k, f in FONTES.items():
        d, sem, b = carregar(f)
        dados[k] = b
        info[k] = {"arquivo": str(f.relative_to(EXP)), "sementes": sem, "precisao": d["config"].get("precisao"),
                   "n_blocos": int(b.shape[0]), "brierlm_media_sementes": d["resumo"]["brierlm_media_sementes"],
                   "hardware": d["meta"]["hardware"].get("gpu")}
    nb = dados["m"].shape[0]
    rng = np.random.default_rng(0)
    idx = rng.integers(0, nb, size=(args.n_bootstrap, nb))
    res = {"fontes": info}
    for k, b in dados.items():
        res[f"J_{k}"] = float(b[:, 3].sum() / b[:, 0].sum())
        res[f"J_sobre_B1cubo_{k}"] = float((b[:, 3].sum() / b[:, 0].sum()) / (b[:, 0].mean() ** 3))
    for k in ("l", "xl"):
        a, c = dados["m"], dados[k]
        J = lambda b, ii: b[ii, 3].sum(-1) / b[ii, 0].sum(-1)
        r = J(c, idx) / J(a, idx)
        g, beta = ajuste(a[:, 0], a[:, 3], c[:, 0], c[:, 3])
        gb = np.asarray([ajuste(a[ii, 0], a[ii, 3], c[ii, 0], c[ii, 3])[0] for ii in idx[:2000]])
        ind = lambda b, ii: J(b, ii) / (b[ii, 0].mean(-1) ** 3)
        ri = ind(c, idx) / ind(a, idx)
        jb_a, jb_c = a[:, 3] / a[:, 0], c[:, 3] / c[:, 0]
        res[f"{k}_sobre_m"] = {
            "razao_J_bruta": float(res[f"J_{k}"] / res["J_m"]), "ic95_bruta": [float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))],
            "razao_J_ajustada_logB1": float(np.exp(g)), "beta_logB1": beta,
            "ic95_ajustada": [float(np.exp(np.percentile(gb, 2.5))), float(np.exp(np.percentile(gb, 97.5)))],
            "n_boot_ajustada": 2000,
            "razao_J_sobre_B1cubo": float(res[f"J_sobre_B1cubo_{k}"] / res["J_sobre_B1cubo_m"]),
            "ic95_J_sobre_B1cubo": [float(np.percentile(ri, 2.5)), float(np.percentile(ri, 97.5))],
            "frac_blocos_J_maior": float((jb_c > jb_a).mean()),
            "razao_B1": float(c[:, 0].sum() / a[:, 0].sum())}
    x = res["xl_sobre_m"]
    res["previsao_J_xl_m_ajustado_ge_1_15_ic_exclui_1"] = bool(x["razao_J_ajustada_logB1"] >= 1.15 and x["ic95_ajustada"][0] > 1)
    res["por_bloco"] = {k: b.tolist() for k, b in dados.items()}
    print(json.dumps({k: v for k, v in res.items() if k != "por_bloco"}, indent=1, ensure_ascii=False))
    json.dump({"meta": {"experimento": "r3 E-escala-cabeca-XL N0: J = Brier4/Brier1 por bloco (M, L, XL)", "comando": "python3 j_brier.py"},
               "resultado": res}, open(args.saida, "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
