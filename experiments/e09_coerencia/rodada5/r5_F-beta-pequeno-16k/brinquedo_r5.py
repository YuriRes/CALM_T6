"""Motor do brinquedo da R4 (r4_F-convergencia-brinquedo): um job (braço, semente) = treino + avaliação R3 + cobertura + encolhe.

Reaproveita brinquedo_r3.py (cópia sem alteração da R3) e acrescenta:
  * braços ar16k, es_b0.25_16k e es_rep8 (16k passos sobre um POOL FIXO de 2000 lotes = os lotes do controle de 2k, 8 épocas);
  * cobertura dos moldes (TV entre a frequência dos moldes entre os acertos e os pesos do gerador; n efetivo = exp(entropia));
  * curva de encolhimento z̄ + s(z − z̄), s em --encolhe (lógica de rodada3/F-receita-posto-brinquedo/_validacao_metrica/encolhe.py).
Uso: python brinquedo_r4.py --braco ar16k --semente 0 --ae AE.pt --saida X.json [--dispositivo cuda] [--encolhe 1 0.8 0.6 0.4] [--rapido]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import brinquedo_r3 as R  # noqa: E402
# R5: cópia do brinquedo_r4.py (R4) com 2 braços novos (uma mudança por braço); resto idêntico

B = R.B
BRACOS = {
    "es": {}, "es_b0.25": {"beta": 0.25}, "es_vs": {"vs_p": 0.5}, "ar": {"ar": True},
    "ar16k": {"ar": True, "passos": 16000}, "es_b0.25_16k": {"beta": 0.25, "passos": 16000},
    "es_rep8": {"passos": 16000, "pool": 2000}, "passos16k": {"passos": 16000},
    # R5 (r5_F-beta-pequeno-16k): paridade ruído/latente do CALM real (noise 8 / lat 16 = 0,5; padrão 32/16 = 2)
    "passos16k_r8": {"passos": 16000, "ruido": 8}, "es_b0.25_16k_r8": {"beta": 0.25, "passos": 16000, "ruido": 8},
}


def cfg_braco(nome):
    return {**R.PADRAO, "pool": None, **BRACOS[nome]}


def treinar_cabeca(ae, ger, H, cfg, semente, log):
    """= brinquedo_r3.treinar_cabeca (sem VS/LSE, que a R4 não usa fora do es_vs) + opção de pool fixo de lotes.
    Para es_vs e para os braços sem pool, delega ao R3 (código idêntico)."""
    if cfg.get("pool") is None:
        c = {k: v for k, v in cfg.items() if k != "pool"}
        return R.treinar_cabeca(ae, ger, H, c, semente, log)
    assert not cfg["ar"] and cfg["vs_p"] is None and cfg["lse_lam"] == 0 and not cfg["alvo_mu"]
    torch.manual_seed(semente)
    rng = np.random.default_rng(semente)
    pool = []
    for _ in range(cfg["pool"]):                       # mesma sequência de chamadas do controle de 2k passos
        ctx = rng.integers(0, ger.n_ctx, cfg["lote"])
        pool.append((ctx, ger.amostrar(ctx, rng)))
    rper = np.random.default_rng(70_000 + semente)
    cab = B.Cabeca(H.shape[1], R.LAT, c=cfg["largura"], ruido=cfg["ruido"]).to(H.device)
    opt = torch.optim.AdamW(cab.parameters(), lr=cfg["lr"], weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["passos"])
    hist, ordem = [], []
    for passo in range(cfg["passos"]):
        if not ordem:
            ordem = list(np.arange(cfg["pool"]) if passo == 0 else rper.permutation(cfg["pool"]))
        ctx, xb = pool[ordem.pop(0)]
        x = B.T(xb)
        with torch.no_grad():
            mu, ls = ae.codificar(x)
        z = cab(H[B.T(ctx)], cfg["nx"])
        y = mu.unsqueeze(0) + torch.randn((cfg["n_y"], *mu.shape), device=mu.device) * ls.exp().unsqueeze(0)
        es = R.es_beta(z, y, cfg["beta"]).mean()
        loss = -es
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if passo % 500 == 0 or passo == cfg["passos"] - 1:
            hist.append({"passo": passo, "es": float(es), "loss": float(loss)})
            log(f"    passo {passo}: ES {float(es):.4f}")
    cab.eval()
    return cab, hist, {"n_parametros": int(sum(p.numel() for p in cab.parameters())), "pool_lotes": cfg["pool"]}


@torch.no_grad()
def medir_encolhe(cab, ae, ger, H, ctxs, n, semente, s_lista):
    """Por s e por contexto: moldes, tv_conj, nll, distintos, tv_cobertura_moldes, n_efetivo_moldes."""
    cod = ger.moldes @ (R.V ** np.arange(R.K))
    out = {}
    for s in s_lista:
        g = torch.Generator(device=H.device).manual_seed(20_000 + semente)     # mesmas amostras-base para todo s
        linhas = []
        for c in ctxs:
            z = R.amostrar(cab, H, c, n, g)
            z = z.mean(0, keepdim=True) + s * (z - z.mean(0, keepdim=True))
            b = ae.logits(z).argmax(-1).cpu().numpy()
            code = b @ (R.V ** np.arange(R.K))
            hit = np.isin(code, cod)
            idx = np.array([np.where(cod == x)[0][0] for x in code[hit]]) if hit.any() else np.array([], int)
            f = np.bincount(idx, minlength=len(cod)) / max(1, hit.sum())
            fp = f[f > 0]
            linhas.append({"ctx": int(c), "frac_moldes": float(hit.mean()), "tv_conjunta": R.tv_conjunta(ger, c, b),
                           "nll_gerador": float(-np.log(R.p_gerador(ger, c, b)).mean()), "distintos": int(len(np.unique(b, axis=0))),
                           "tv_cobertura_moldes": float(0.5 * np.abs(f - ger.pesos[c]).sum()),
                           "n_efetivo_moldes": float(np.exp(-(fp * np.log(fp)).sum())) if len(fp) else 0.0})
        out[str(s)] = linhas
    return out


def cobertura_gerador(ger, ctxs, ref):
    cod = ger.moldes @ (R.V ** np.arange(R.K))
    out = []
    for c in ctxs:
        b = ref[c]["blocos_mi"]
        code = b @ (R.V ** np.arange(R.K)); hit = np.isin(code, cod)
        idx = np.array([np.where(cod == x)[0][0] for x in code[hit]])
        f = np.bincount(idx, minlength=len(cod)) / hit.sum(); fp = f[f > 0]
        out.append({"ctx": int(c), "tv_cobertura_moldes": float(0.5 * np.abs(f - ger.pesos[c]).sum()),
                    "n_efetivo_moldes": float(np.exp(-(fp * np.log(fp)).sum()))})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--braco", choices=list(BRACOS), required=True)
    ap.add_argument("--semente", type=int, default=0)
    ap.add_argument("--ae", required=True)
    ap.add_argument("--saida", required=True)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--n-aval", type=int, default=2000)
    ap.add_argument("--encolhe", type=float, nargs="+", default=[1.0])
    ap.add_argument("--dispositivo", default="cuda")
    ap.add_argument("--rapido", action="store_true")
    ap.add_argument("--passos", type=int, default=None, help="sobrescreve passos (teste de velocidade)")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    B.DEV = args.dispositivo
    t0 = time.time()
    log = lambda s: print(f"[{time.time() - t0:6.0f}s] {s}", flush=True)
    ger, H = R.base_comum()
    ae = R.carregar_ae(args.ae)
    cfg = cfg_braco(args.braco)
    n_aval, ctxs = args.n_aval, list(range(R.N_CTX))
    if args.rapido:
        cfg["passos"], n_aval, ctxs = 60, 300, list(range(8))
        if cfg["pool"]:
            cfg["pool"] = 20
    if args.passos:
        cfg["passos"] = args.passos
    log(f"braço {args.braco} semente {args.semente} cfg {cfg}")
    ref = R.montar_referencia(ger, n_aval)
    cab, hist, extra = treinar_cabeca(ae, ger, H, cfg, args.semente, log)
    t_treino = time.time() - t0
    log(f"treino {t_treino:.0f}s ({t_treino / cfg['passos'] * 1000:.1f} ms/passo)")
    linhas = R.avaliar(cab, ae, ger, H, ctxs, n_aval, args.semente, ref)
    enc = medir_encolhe(cab, ae, ger, H, ctxs, n_aval, args.semente, args.encolhe)
    resumo = {k: float(np.mean([l[k] for l in linhas])) for k in
              ("frac_moldes", "tv_conjunta", "nll_gerador", "distintos", "es_val", "acc_tok", "tv_marginal", "dist_sigma_mediana")}
    resumo_enc = {s: {k: float(np.mean([l[k] for l in v])) for k in v[0] if k != "ctx"} for s, v in enc.items()}
    log(f"resumo {resumo}")
    log(f"encolhe {resumo_enc}")
    sys.path.insert(0, str(AQUI.parents[2] / "CALM_T6/src"))
    from calm_t6.registro import metadados, salvar_json
    torch.save(cab.state_dict(), str(Path(args.saida).with_suffix(".cabeca.pt")))
    salvar_json(Path(args.saida), {
        "meta": metadados(f"r5 F-beta-pequeno-16k brinquedo: braço {args.braco}, semente {args.semente}", dispositivo=args.dispositivo,
                          segundos_total=time.time() - t0, segundos_treino=t_treino, ms_por_passo=t_treino / cfg["passos"] * 1000),
        "config": {"braco": args.braco, "semente": args.semente, "cfg": cfg, "ae": str(args.ae), "n_aval": n_aval, "encolhe": args.encolhe,
                   "rapido": args.rapido, "dispositivo": args.dispositivo, "V": R.V, "K": R.K, "lat": R.LAT, "n_ctx": R.N_CTX},
        "extra": extra, "historico": hist, "resumo": resumo, "resumo_encolhe": resumo_enc, "por_contexto": linhas,
        "encolhe_por_contexto": enc, "referencia_gerador": R.referencia_gerador(ger, ctxs, ref),
        "cobertura_gerador": cobertura_gerador(ger, ctxs, ref)})
    log(f"salvo em {args.saida}")


if __name__ == "__main__":
    main()
