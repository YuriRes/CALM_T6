"""Motor do CALM de brinquedo da rodada 3 (G3: r3_F-objetivo-conjunta e r3_F-receita-posto-brinquedo). N0, CPU.

Reaproveita o gerador, o AE, a cabeça e a avaliação de rodada2/F-brinquedo-ES-vs-CE/rodar_n0.py (cópia em
base_r2_rodar_n0.py, sem alteração) e acrescenta braços de objetivo/receita, uma mudança por braço:
  es (controle: receita oficial R2), es_b0.5, es_b0.25, es_vs, ar, es_lse, alvo_mu, nx32, passos16k, ruido4/8/16.
Modos:
  --modo ae     : treina o AE (semente 0, kl 0,02, receita final da R2) uma vez e salva state_dict + diagnóstico;
  --modo braco  : treina uma cabeça (braço, semente) com o AE congelado e salva a avaliação por contexto em JSON.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import base_r2_rodar_n0 as B  # noqa: E402

V, K = B.V, B.K
N_CTX, P_RUIDO, LAT, DIM_H = 64, 0.1, 16, 64

BRACOS = {
    "es":        {},
    "es_b0.5":   {"beta": 0.5},
    "es_b0.25":  {"beta": 0.25},
    "es_vs":     {"vs_p": 0.5},
    "ar":        {"ar": True},
    "es_lse":    {"lse_lam": 1.0},
    "alvo_mu":   {"alvo_mu": True},
    "nx32":      {"nx": 32},
    "passos16k": {"passos": 16000},
    "ruido4":    {"ruido": 4},
    "ruido8":    {"ruido": 8},
    "ruido16":   {"ruido": 16},
}
PADRAO = {"beta": 1.0, "nx": 8, "n_y": 100, "alvo_mu": False, "passos": 2000, "ruido": 32, "vs_p": None,
          "lse_lam": 0.0, "ar": False, "lote": 128, "lr": 1e-3, "largura": 256}


def cfg_braco(nome):
    return {**PADRAO, **BRACOS[nome]}


# ---------------------------------------------------------------- escores
def es_beta(x, y, beta=1.0):
    """x (n, B, D) amostras; y (m, B, D) alvos. Devolve dist_x − 2·dist_y por linha (B,), maior é melhor.
    β = 1 reproduz B.energy_score. Para β < 1 a diagonal é excluída antes da potência (gradiente finito)."""
    n = x.shape[0]
    xt = x.transpose(0, 1)
    D = torch.cdist(xt, xt)
    if beta == 1.0:
        dx = D.sum((1, 2)) / (n * (n - 1))
        dy = torch.cdist(xt, y.transpose(0, 1)).mean((1, 2))
    else:
        eye = torch.eye(n, device=x.device, dtype=x.dtype)
        dx = (((D + eye) ** beta) * (1 - eye)).sum((1, 2)) / (n * (n - 1))
        dy = (torch.cdist(xt, y.transpose(0, 1)) ** beta).mean((1, 2))
    return dx - 2 * dy


def vs_score(x, y, p=0.5):
    """Escore de variograma (menor é melhor), pesos 1, pares i<j das coordenadas.
    x (n, B, D), y (m, B, D) -> (B,) = média_y Σ_{i<j} (|y_i − y_j|^p − E_x|x_i − x_j|^p)²."""
    D = x.shape[-1]
    iu = torch.triu_indices(D, D, 1, device=x.device)
    dxp = ((x[..., iu[0]] - x[..., iu[1]]) ** 2 + 1e-12) ** (p / 2)      # (n, B, P)
    dyp = ((y[..., iu[0]] - y[..., iu[1]]) ** 2 + 1e-12) ** (p / 2)      # (m, B, P)
    return ((dyp - dxp.mean(0, keepdim=True)) ** 2).sum(-1).mean(0)


# ---------------------------------------------------------------- cabeças
class CabecaAR(nn.Module):
    """Mesma arquitetura (MLPGenerator em escala), condicionada em [h, pedaços anteriores (futuros zerados),
    one-hot do pedaço]; gera um pedaço de LAT/G dimensões."""
    G = 4

    def __init__(self, dim_h, lat, c=256, ruido=32):
        super().__init__()
        self.lat, self.dp = lat, lat // self.G
        self.net = B.Cabeca(dim_h + lat + self.G, self.dp, c=c, ruido=ruido)

    def cond(self, h, zprev, g):
        oh = torch.zeros(*h.shape[:-1], self.G, device=h.device)
        oh[..., g] = 1
        return torch.cat((h, zprev, oh), -1)

    def entradas_tf(self, h, y):
        """Teacher forcing: h (B, dh), y (B, lat) -> condicionais (G·B, dh+lat+G) e alvos (G·B, dp)."""
        cs, ts = [], []
        for g in range(self.G):
            zp = y.clone()
            zp[:, g * self.dp:] = 0
            cs.append(self.cond(h, zp, g))
            ts.append(y[:, g * self.dp:(g + 1) * self.dp])
        return torch.cat(cs), torch.cat(ts)

    def amostrar(self, h1, n, gerador=None):
        """h1 (1, dh) -> z (n, lat), sequencial."""
        z = torch.zeros(n, self.lat, device=h1.device)
        hh = h1.expand(n, -1)
        for g in range(self.G):
            zg = self.net(self.cond(hh, z, g), 1, gerador)[0]           # (n, dp)
            z = z.clone()
            z[:, g * self.dp:(g + 1) * self.dp] = zg
        return z


def amostrar(cab, H, c, n, g):
    if isinstance(cab, CabecaAR):
        return cab.amostrar(H[[c]], n, g)
    return cab(H[[c]], n, g)[:, 0]


# ---------------------------------------------------------------- treino
def treinar_cabeca(ae, ger, H, cfg, semente, log):
    torch.manual_seed(semente)
    rng = np.random.default_rng(semente)
    if cfg["ar"]:
        cab = CabecaAR(H.shape[1], LAT, c=cfg["largura"], ruido=cfg["ruido"])
    else:
        cab = B.Cabeca(H.shape[1], LAT, c=cfg["largura"], ruido=cfg["ruido"])
    cab = cab.to(H.device)
    opt = torch.optim.AdamW(cab.parameters(), lr=cfg["lr"], weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["passos"])
    extra = {"n_parametros": int(sum(p.numel() for p in cab.parameters()))}
    gama = None
    if cfg["vs_p"] is not None:
        # regra registrada: γ = |perda ES| / VS na inicialização, média de 10 lotes com fluxos SEPARADOS
        r2 = np.random.default_rng(50_000 + semente)
        g2 = torch.Generator(device=H.device).manual_seed(60_000 + semente)
        e_l, v_l = [], []
        with torch.no_grad():
            for _ in range(10):
                ctx = r2.integers(0, ger.n_ctx, cfg["lote"])
                mu, ls = ae.codificar(B.T(ger.amostrar(ctx, r2)))
                z = cab(H[B.T(ctx)], cfg["nx"], g2)
                y = mu.unsqueeze(0) + torch.randn((cfg["n_y"], *mu.shape), generator=g2, device=mu.device) * ls.exp().unsqueeze(0)
                e_l.append(float(es_beta(z, y, 1.0).mean().abs()))
                v_l.append(float(vs_score(z, y, cfg["vs_p"]).mean()))
        gama = float(np.mean(e_l) / np.mean(v_l))
        extra["gama_vs"] = gama
        extra["gama_regra"] = {"es_abs_init": float(np.mean(e_l)), "vs_init": float(np.mean(v_l))}
        log(f"  gama(VS) = {gama:.5f}")
    hist = []
    for passo in range(cfg["passos"]):
        ctx = rng.integers(0, ger.n_ctx, cfg["lote"])
        x = B.T(ger.amostrar(ctx, rng))
        with torch.no_grad():
            mu, ls = ae.codificar(x)
        rec = {}
        if cfg["ar"]:
            y1 = mu + torch.randn_like(mu) * ls.exp()                      # 1 sorteio do alvo por exemplo
            cnd, alvo = cab.entradas_tf(H[B.T(ctx)], y1)
            z = cab.net(cnd, cfg["nx"])                                    # (nx, G·B, dp)
            es = es_beta(z, alvo.unsqueeze(0), 1.0).mean() * CabecaAR.G   # soma dos G ES condicionais
            loss = -es
        else:
            z = cab(H[B.T(ctx)], cfg["nx"])
            if cfg["alvo_mu"]:
                y = mu.unsqueeze(0)
            else:
                y = mu.unsqueeze(0) + torch.randn((cfg["n_y"], *mu.shape), device=mu.device) * ls.exp().unsqueeze(0)
            es = es_beta(z, y, cfg["beta"]).mean()
            loss = -es
            if gama is not None:
                vs = vs_score(z, y, cfg["vs_p"]).mean()
                loss = loss + gama * vs
                rec["vs"] = float(vs)
            if cfg["lse_lam"] > 0:
                lp = F.log_softmax(ae.logits(z), -1)                       # (nx, B, K, V)
                idx = x.unsqueeze(0).expand(z.shape[0], -1, -1).unsqueeze(-1)
                lpx = lp.gather(-1, idx).squeeze(-1).sum(-1)               # (nx, B) log p(x | z_i)
                ce_lse = -(torch.logsumexp(lpx, 0) - np.log(z.shape[0])).mean()
                loss = loss + cfg["lse_lam"] * ce_lse / K
                rec["ce_lse"] = float(ce_lse)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if passo % 500 == 0 or passo == cfg["passos"] - 1:
            hist.append({"passo": passo, "es": float(es), "loss": float(loss), **rec})
            log(f"    passo {passo}: ES {float(es):.4f} loss {float(loss):.4f} {rec}")
    cab.eval()
    return cab, hist, extra


# ---------------------------------------------------------------- avaliação
def p_gerador(ger, c, b):
    """p(x | c) exata do gerador, b (N, K) -> (N,)."""
    eq = (b[:, None, :] == ger.moldes[None]).astype(np.float64)           # (N, 32, K)
    fat = ((1 - ger.p_ruido) * eq + ger.p_ruido / V).prod(-1)             # (N, 32)
    return fat @ ger.pesos[c]


def tv_conjunta(ger, c, b):
    """TV entre a empírica das amostras e a p exata do gerador: 1 − Σ_x min(q̂(x), p(x))."""
    u, cnt = np.unique(b, axis=0, return_counts=True)
    q = cnt / cnt.sum()
    return float(1 - np.minimum(q, p_gerador(ger, c, u)).sum())


def montar_referencia(ger, n_aval):
    """Igual à R2 (rng 777, mesma ordem de chamadas)."""
    rref = np.random.default_rng(777)
    ref = {}
    for c in range(N_CTX):
        blocos = ger.amostrar(np.full(n_aval, c), rref)
        mi, tc = B.medir(blocos, rref)
        ref[c] = {"blocos": ger.amostrar(np.full(n_aval, c), rref), "exc_mi": mi, "exc_tc": tc, "blocos_mi": blocos}
    return ref


@torch.no_grad()
def avaliar(cab, ae, ger, H, ctxs, n, semente, ref):
    rng = np.random.default_rng(10_000 + semente)
    g = torch.Generator(device=H.device).manual_seed(20_000 + semente)
    cod_moldes = ger.moldes @ (V ** np.arange(K))
    linhas = []
    for c in ctxs:
        z = amostrar(cab, H, c, n, g)
        b = ae.logits(z).argmax(-1).cpu().numpy()
        rb = ref[c]["blocos"]
        mi, tc = B.medir(b, rng)
        acc = float((b == rb).mean())
        tv = float(np.mean([0.5 * np.abs(np.bincount(b[:, k], minlength=V) / n - np.bincount(rb[:, k], minlength=V) / n).sum()
                            for k in range(K)]))
        mu, ls = ae.codificar(B.T(rb[:400]))
        d = (((z[:256, None] - mu[None]) / ls.exp()[None]) ** 2).mean(-1).sqrt().min(1).values
        es_val = B.energy_score(z[:64].unsqueeze(1).expand(-1, 64, -1), mu[:64], ls[:64]).mean()
        linhas.append({
            "ctx": int(c), "frac_moldes": float(np.isin(b @ (V ** np.arange(K)), cod_moldes).mean()),
            "tv_conjunta": tv_conjunta(ger, c, b), "nll_gerador": float(-np.log(p_gerador(ger, c, b)).mean()),
            "distintos": int(len(np.unique(b, axis=0))), "es_val": float(es_val), "acc_tok": acc, "tv_marginal": tv,
            "dist_sigma_mediana": float(d.median()), "exc_mi_diag": mi, "exc_tc_diag": tc,
            "exc_mi_ref": ref[c]["exc_mi"], "exc_tc_ref": ref[c]["exc_tc"]})
    return linhas


def referencia_gerador(ger, ctxs, ref):
    """As mesmas medidas com 2000 blocos do gerador verdadeiro (amostra independente): pisos/tetos."""
    cod = ger.moldes @ (V ** np.arange(K))
    out = []
    for c in ctxs:
        b = ref[c]["blocos_mi"]
        out.append({"ctx": int(c), "frac_moldes": float(np.isin(b @ (V ** np.arange(K)), cod).mean()),
                    "tv_conjunta": tv_conjunta(ger, c, b), "nll_gerador": float(-np.log(p_gerador(ger, c, b)).mean()),
                    "distintos": int(len(np.unique(b, axis=0)))})
    return out


def args_ae(rapido):
    return SimpleNamespace(latente=LAT, lr_ae=2e-3, passos_ae=200 if rapido else 4000, lote_ae=512,
                           frac_uniforme_ae=0.5, drop_token_ae=0.0, drop_latente_ae=0.15)


def carregar_ae(caminho):
    ae = B.AE(lat=LAT)
    ae.load_state_dict(torch.load(caminho, map_location="cpu", weights_only=True))
    ae = ae.to(B.DEV)
    ae.eval()
    for p in ae.parameters():
        p.requires_grad_(False)
    return ae


def base_comum():
    ger = B.Gerador(N_CTX, P_RUIDO)
    H = B.T(np.random.default_rng(999).standard_normal((N_CTX, DIM_H))).float()
    return ger, H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modo", choices=["ae", "braco"], required=True)
    ap.add_argument("--braco", choices=list(BRACOS))
    ap.add_argument("--semente", type=int, default=0)
    ap.add_argument("--ae", required=True, help="caminho do state_dict do AE (.pt)")
    ap.add_argument("--saida", required=True)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--n-aval", type=int, default=2000)
    ap.add_argument("--rapido", action="store_true")
    ap.add_argument("--dispositivo", default="cpu", help="cpu (N0) ou cuda (3050, se a CPU estiver saturada)")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    B.DEV = args.dispositivo
    t0 = time.time()
    log = lambda s: print(f"[{time.time() - t0:6.0f}s] {s}", flush=True)
    ger, H = base_comum()
    if args.modo == "ae":
        a = args_ae(args.rapido)
        ae = B.treinar_ae(ger, a, log, 0.02)
        dg = B.diagnostico_ae(ae, ger, np.random.default_rng(5))
        torch.save(ae.state_dict(), args.ae)
        Path(args.saida).write_text(json.dumps({"diag": dg, "args_ae": vars(a), "kl_peso": 0.02,
                                                "segundos": time.time() - t0, "threads": args.threads}, indent=1))
        log(f"AE salvo; diag {dg}")
        return
    ae = carregar_ae(args.ae)
    cfg = cfg_braco(args.braco)
    n_aval, ctxs = args.n_aval, list(range(N_CTX))
    if args.rapido:
        cfg["passos"], n_aval, ctxs = 60, 300, list(range(8))
    log(f"braço {args.braco} semente {args.semente} cfg {cfg}")
    ref = montar_referencia(ger, n_aval)
    cab, hist, extra = treinar_cabeca(ae, ger, H, cfg, args.semente, log)
    t_treino = time.time() - t0
    linhas = avaliar(cab, ae, ger, H, ctxs, n_aval, args.semente, ref)
    resumo = {k: float(np.mean([l[k] for l in linhas])) for k in
              ("frac_moldes", "tv_conjunta", "nll_gerador", "distintos", "es_val", "acc_tok", "tv_marginal",
               "dist_sigma_mediana")}
    log(f"resumo {resumo}")
    sys.path.insert(0, str(AQUI.parents[2] / "CALM_T6/src"))
    from calm_t6.registro import metadados, salvar_json
    salvar_json(Path(args.saida), {
        "meta": metadados(f"r3 G3 brinquedo: braço {args.braco}, semente {args.semente}", dispositivo=args.dispositivo,
                          segundos_total=time.time() - t0, segundos_treino=t_treino, threads=args.threads),
        "config": {"braco": args.braco, "semente": args.semente, "cfg": cfg, "ae": str(args.ae), "n_aval": n_aval,
                   "rapido": args.rapido, "dispositivo": args.dispositivo, "V": V, "K": K, "lat": LAT, "n_ctx": N_CTX, "p_ruido": P_RUIDO},
        "extra": extra, "historico": hist, "resumo": resumo, "por_contexto": linhas,
        "referencia_gerador": referencia_gerador(ger, ctxs, ref)})
    log(f"salvo em {args.saida}")


if __name__ == "__main__":
    main()
