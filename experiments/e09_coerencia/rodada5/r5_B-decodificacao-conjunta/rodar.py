"""r5_B-decodificacao-conjunta (N1, 3050): reescorar os 256 candidatos (top-4 por posição) por log N(z; μ_enc(t), σ_enc(t)).

Mesmas 60 posições abertas e mesmas 64 amostras da cabeça do r5_B-cabeca-vs-decoder (ruído do r4_C); só a regra de
leitura muda. Placebo 1 (Σ log softmax), placebo 2 (σ constante), controle positivo μ_true + 1,5σε; guardas em μ_true e
μ_true + σε; cobertura n=128 em 60 posições intermediárias/topo. Pythia-1b depois do CALM-M. Ver PLANO.md.
Uso: $PY rodada5/r5_B-decodificacao-conjunta/rodar.py --saida X.json [--rapido]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

AQUI = Path(__file__).resolve().parent
os.environ.setdefault("HF_HOME", str(AQUI.parents[3] / "_dados" / "hf"))
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
sys.path.insert(0, str(AQUI))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import comum as C  # noqa: E402

TOPK = 4


@torch.no_grad()
def regras(ae, Z, dev, sigma_const):
    """Z (n, D) -> dict regra -> blocos (n, 4) numpy: argmax, conjunta, placebo1 (Σ lsm), placebo2 (σ constante)."""
    lsm = torch.log_softmax(C.logits_dec(ae, Z), -1)                       # (n, 4, V)
    val, idx = lsm.topk(TOPK, -1)                                           # (n, 4, K)
    g = torch.cartesian_prod(*[torch.arange(TOPK, device=dev)] * 4)          # (K^4, 4)
    cand = torch.stack([idx[:, k, g[:, k]] for k in range(4)], -1)           # (n, K^4, 4)
    slsm = sum(val[:, k, g[:, k]] for k in range(4))                         # (n, K^4)
    flat = cand.reshape(-1, 4)
    uniq, inv = torch.unique(flat, dim=0, return_inverse=True)
    mu_u, ls_u = C.codificar(ae, uniq, dev)
    n, Kc = cand.shape[:2]
    lN = torch.empty((n, Kc), device=dev)
    l2 = torch.empty((n, Kc), device=dev)
    for i in range(n):
        ii = inv[i * Kc:(i + 1) * Kc]
        mu, ls = mu_u[ii], ls_u[ii]
        dz = Z[i][None] - mu
        lN[i] = -0.5 * ((dz / ls.exp()) ** 2).sum(-1) - ls.sum(-1)
        l2[i] = -0.5 * (dz ** 2).sum(-1) / sigma_const ** 2
    def escolhe(prim, desemp):
        best = prim.max(1, keepdim=True).values
        sc = torch.where(prim == best, desemp, torch.full_like(desemp, -float("inf")))
        return cand[torch.arange(n, device=dev), sc.argmax(1)]
    arg = lsm.argmax(-1)
    return {"argmax": arg.cpu().numpy(), "conjunta": escolhe(lN, slsm).cpu().numpy(),
            "placebo1": escolhe(slsm, slsm).cpu().numpy(), "placebo2": escolhe(l2, slsm).cpu().numpy(),
            "_n_unicos": int(len(uniq))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--saida", required=True)
    ap.add_argument("--rapido", action="store_true", help="4 posições abertas + 4 de cobertura, B=200")
    ap.add_argument("--B", type=int, default=5000)
    args = ap.parse_args()
    if args.rapido:
        args.B = 200
    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    log = lambda s: print(f"[{time.time() - t0:6.0f}s] {s}", flush=True)
    from calm_t6.registro import metadados, salvar_json
    from calm_t6.upstream import carregar_calm, carregar_tokenizer, revisao_checkpoint
    tl = carregar_tokenizer("m")
    sel, pos500, h_pos, conf60 = C.posicoes_60(tl)
    pcob = C.posicoes_cobertura(pos500)
    if args.rapido:
        sel, pcob = sel[:4], pcob[:4]
    modelo = carregar_calm("m", device=dev)
    cab, ae = modelo.generative_head, modelo.ae_model
    D = modelo.config.latent_size
    H = C.h_por_doc(modelo, {p["doc"]: p["ids_doc"] for p in pos500}, dev)
    X64 = C.amostras_r4(cab, H, sel, dev)
    # σ constante do placebo 2: média de σ_enc nos blocos verdadeiros das 500 posições
    _, ls_all = C.codificar(ae, torch.tensor([p["y"] for p in pos500], device=dev), dev)
    sigma_const = float(ls_all.exp().mean())
    log(f"CALM-M carregado; σ constante = {sigma_const:.4f}")
    g = torch.Generator(device=dev).manual_seed(6262)
    abertas, cobert = [], []
    n_unicos = []
    for p in sel:
        y = np.array(p["y"])
        mu, ls = C.codificar(ae, torch.tensor([p["y"]], device=dev), dev)
        mu, sg = mu[0], ls[0].exp()
        Zs = {"c": X64[(p["doc"], p["j"])], "mu": mu[None],
              "d": mu + sg * torch.randn((64, D), generator=g, device=dev),
              "pos15": mu + 1.5 * sg * torch.randn((64, D), generator=g, device=dev)}
        r = {}
        for k, Z in Zs.items():
            rr = regras(ae, Z, dev, sigma_const)
            n_unicos.append(rr.pop("_n_unicos"))
            r[k] = rr
        exato = {k: {reg: float((b == y[None]).all(1).mean()) for reg, b in rr.items()} for k, rr in r.items()}
        conc_p1 = float((r["c"]["placebo1"] == r["c"]["argmax"]).all(1).mean())
        troca = float((r["c"]["conjunta"] != r["c"]["argmax"]).any(1).mean())
        abertas.append({"p": p, "r": r, "exato": exato, "placebo1_igual_argmax": conc_p1, "frac_conjunta_troca": troca})
    log(f"abertas: {len(abertas)} posições; candidatos únicos médios por conjunto {np.mean(n_unicos):.0f}")
    for p in pcob:
        y = np.array(p["y"])
        mu, ls = C.codificar(ae, torch.tensor([p["y"]], device=dev), dev)
        mu, sg = mu[0], ls[0].exp()
        gg = torch.Generator(device=dev).manual_seed(90000 + 1000 * p["doc"] + p["j"])
        X = C.amostrar_cabeca(cab, H[p["doc"]][[p["j"] - 1]], torch.rand((1, 128, cab.noise_size), generator=gg, device=dev) - 0.5)[0]
        out = {}
        for k, Z in (("c128", X), ("mu", mu[None]), ("d", mu + sg * torch.randn((64, D), generator=g, device=dev))):
            rr = regras(ae, Z, dev, sigma_const); rr.pop("_n_unicos")
            out[k] = {reg: (b == y[None]).all(1) for reg, b in rr.items()}
        cobert.append({"doc": p["doc"], "j": p["j"], "estrato": p["estrato"],
                       "cobertura": {reg: bool(v.any()) for reg, v in out["c128"].items()},
                       "acc_bloco": {reg: float(v.mean()) for reg, v in out["c128"].items()},
                       "exato_mu": {reg: float(v.mean()) for reg, v in out["mu"].items()},
                       "exato_d": {reg: float(v.mean()) for reg, v in out["d"].items()}})
    t_calm = time.time() - t0
    pico_calm = round(torch.cuda.max_memory_allocated() / 1e9, 2) if dev == "cuda" else None
    del modelo, cab, ae, H, X64
    if dev == "cuda":
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()

    sc = C.Pontuador(dev)
    lex = C.lexico()
    REGS = ("argmax", "conjunta", "placebo2")
    guard = {f"{k}/{reg}": {"ntok": [], "oov": 0, "pal": 0, "inv": 0, "tot": 0} for k in ("c", "pos15") for reg in REGS}
    for a in abertas:
        p = a["p"]
        bracos = {f"{k}/{reg}": a["r"][k][reg] for k in ("c", "pos15") for reg in REGS}
        bracos["verdadeiro"] = [p["y"]]
        sr = sc.pontuar(tl, p["ctx"], bracos)
        a["med"], a["dif_amostra"], a["med_tok"] = {}, {}, {}
        for nome, v in sr.items():
            lp = [x for x in v["lp"] if x is not None]
            a["med"][nome] = float(np.median(lp)) if len(lp) >= (1 if nome == "verdadeiro" else 8) else np.nan
            # revisor: secundária por token Pythia (controle do confundidor nº de tokens/bloco)
            lpt = [x / n for x, n in zip(v["lp"], v["ntok"]) if x is not None and n]
            a["med_tok"][nome] = float(np.median(lpt)) if len(lpt) >= (1 if nome == "verdadeiro" else 8) else np.nan
            if nome in guard:
                gq = guard[nome]
                gq["ntok"] += [x for x in v["ntok"] if x is not None]
                gq["inv"] += sum(x is None for x in v["lp"]); gq["tot"] += len(v["lp"])
                pal = [w for t in v["txt"] if t is not None for w in C.palavras_completas(p["ctx"], t)]
                gq["pal"] += len(pal); gq["oov"] += sum(w.lower() not in lex for w in pal)
        for k in ("c", "pos15"):
            for reg in ("conjunta", "placebo2"):
                x = [b - c for b, c in zip(sr[f"{k}/{reg}"]["lp"], sr[f"{k}/argmax"]["lp"]) if b is not None and c is not None]
                a["dif_amostra"][f"{k}/{reg}"] = float(np.median(x)) if len(x) >= 8 else np.nan
    t_pont = time.time() - t0 - t_calm
    val = sc.val
    del sc

    media, razao, _ = C.boot_docs([a["p"]["doc"] for a in abertas], B=args.B)
    M = lambda nome: np.array([a["med"][nome] for a in abertas])
    an = {"mediana_por_regra": {n: float(np.nanmedian(M(n))) for n in [f"{k}/{r}" for k in ("c", "pos15") for r in REGS] + ["verdadeiro"]}}
    for k in ("c", "pos15"):
        for reg in ("conjunta", "placebo2"):
            an[f"{k}: {reg}-argmax (dif. das medianas)"] = media(M(f"{k}/{reg}") - M(f"{k}/argmax"))
            an[f"{k}: {reg}-argmax (mediana das dif. por amostra)"] = media([a["dif_amostra"][f"{k}/{reg}"] for a in abertas])
            an[f"{k}: {reg}-argmax (por token Pythia, dif. das medianas)"] = media(
                np.array([a["med_tok"][f"{k}/{reg}"] for a in abertas]) - np.array([a["med_tok"][f"{k}/argmax"] for a in abertas]))
    ex = {k: {reg: float(np.mean([a["exato"][k][reg] for a in abertas])) for reg in ("argmax", "conjunta", "placebo1", "placebo2")}
          for k in ("c", "mu", "d", "pos15")}
    exc = {k: {reg: float(np.mean([c[k][reg] for c in cobert])) for reg in ("argmax", "conjunta", "placebo1", "placebo2")}
           for k in ("exato_mu", "exato_d", "cobertura", "acc_bloco")}
    p1 = float(np.mean([a["placebo1_igual_argmax"] for a in abertas]))
    gq = {k: {"tokens_por_bloco": float(np.mean(v["ntok"])), "frac_oov": v["oov"] / max(v["pal"], 1),
              "frac_invalidos": v["inv"] / max(v["tot"], 1)} for k, v in guard.items()}
    dlt = an["c: conjunta-argmax (dif. das medianas)"]
    cob_raz = (exc["cobertura"]["conjunta"] / exc["cobertura"]["argmax"]) if exc["cobertura"]["argmax"] > 0 else None
    guardas_ok = {
        "mu_true_exato_ge_argmax_menos_0_5pp": bool(min(ex["mu"]["conjunta"], exc["exato_mu"]["conjunta"])
                                                    >= min(ex["mu"]["argmax"], exc["exato_mu"]["argmax"]) - 0.005),
        "mu_sigma_eps_exato_ge_argmax_menos_0_5pp": bool(min(ex["d"]["conjunta"], exc["exato_d"]["conjunta"])
                                                         >= min(ex["d"]["argmax"], exc["exato_d"]["argmax"]) - 0.005),
        "posteriores_verdadeiros_ge_0_999": bool(min(ex["mu"]["conjunta"], exc["exato_mu"]["conjunta"]) >= 0.999),
        "tokens_por_bloco_iguais_tol_0_1": bool(abs(gq["c/conjunta"]["tokens_por_bloco"] - gq["c/argmax"]["tokens_por_bloco"]) <= 0.1),
        "oov_nao_sobe": bool(gq["c/conjunta"]["frac_oov"] <= gq["c/argmax"]["frac_oov"] + 0.01),
        "cobertura_razao_ge_0_9": bool(cob_raz >= 0.9) if cob_raz is not None else bool(exc["cobertura"]["conjunta"] >= exc["cobertura"]["argmax"]), "placebo1_ge_0_99": bool(p1 >= 0.99)}
    vered = {"delta_ge_3_ic_gt_0": bool(dlt["ponto"] >= 3 and dlt["ic95"][0] > 0),
             "decoder_sai_dos_suspeitos_abs_lt_1": bool(abs(dlt["ponto"]) < 1),
             "controle_positivo_corrige": bool(ex["pos15"]["conjunta"] > ex["pos15"]["argmax"]),
             "guardas": guardas_ok, "cobertura_razao_conj_argmax": cob_raz, "placebo1_concordancia": p1}
    vered["promove_N2_R6"] = bool(vered["delta_ge_3_ic_gt_0"] and all(guardas_ok.values()))
    vered["leitura"] = ("erro_do_decoder" if vered["delta_ge_3_ic_gt_0"] else
                        "erro_da_cabeca_decoder_fora" if vered["decoder_sai_dos_suspeitos_abs_lt_1"] else "intermediario")
    print(json.dumps({"vered": vered, "an": an, "exato_abertas": ex, "cobertura_pos": exc}, ensure_ascii=False, default=str), flush=True)
    salvar_json(Path(args.saida), {
        "meta": metadados("r5 B-decodificacao-conjunta: reescora dos 256 candidatos pelo posterior do encoder (CALM-M fp32 + Pythia-1b)",
                          dispositivo=dev, segundos_total=time.time() - t0, segundos_calm=t_calm, segundos_pontuacao=t_pont,
                          pico_memoria_gpu_gb_calm=pico_calm,
                          pico_memoria_gpu_gb_pythia=round(torch.cuda.max_memory_allocated() / 1e9, 2) if dev == "cuda" else None,
                          revisao_hf={"m": revisao_checkpoint("m"), "autoencoder": revisao_checkpoint("autoencoder")}),
        "config": {**vars(args), "sha256_posicoes": h_pos, "posicoes_60_conferidas": conf60, "topk": TOPK, "sigma_const": sigma_const,
                   "regra_conjunta": "max log N(z; μ_enc(t), σ_enc(t)) sobre o produto dos top-4 por posição (256, contém o argmax); "
                                     "desempate por Σ log softmax", "ruidos": "c: r4 (cuda 7000+doc); d/pos15: cuda 6262; c128: cuda 90000+1000·doc+j",
                   "posicoes_cobertura": "60 de intermediária+topo, default_rng(2)"},
        "guardas": {"validacao_passo_neox": val, "por_regra": gq, "candidatos_unicos_medio": float(np.mean(n_unicos))},
        "analise": an, "exato_abertas": ex, "posicoes_cobertura": exc, "veredito": vered,
        "por_posicao": [{"doc": a["p"]["doc"], "j": a["p"]["j"], "med": {k: (None if not np.isfinite(v) else v) for k, v in a["med"].items()},
                         "exato": a["exato"], "frac_conjunta_troca": a["frac_conjunta_troca"]} for a in abertas],
        "cobertura_por_posicao": cobert,
        "textos_exemplo": [{"doc": a["p"]["doc"], "j": a["p"]["j"], "ctx_cauda": a["p"]["ctx"][-100:],
                            **{reg: [tl.decode([int(t) for t in b], clean_up_tokenization_spaces=False) for b in a["r"]["c"][reg][:5]]
                               for reg in ("argmax", "conjunta")}} for a in abertas[::6]]})
    log(f"salvo em {args.saida}")


if __name__ == "__main__":
    main()
