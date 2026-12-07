"""F-brinquedo-ES-vs-CE (rodada 2, N0, CPU): CALM de brinquedo — o energy score sozinho ensina a conjunta do bloco?

Gerador sintético (vocabulário 64, blocos de 4): C contextos, cada um com uma mistura esparsa sobre 32 moldes
(Dirichlet 0,3) e ruído por posição (troca por token uniforme com prob. 0,1). Autoencoder pequeno (VAE com
KL clamp, dropout de token e de latente, como o do CALM) treinado uma vez e congelado. Cabeça = cópia em escala
do MLPGenerator oficial (ruído U(−½, ½), blocos MLP residuais condicionados em h), treinada com o energy score
oficial (8 amostras, 100 alvos y = μ + σε, β = 1) e, nos braços CE, + λ·CE do bloco verdadeiro pelo decoder
congelado. Mesmos dados, passos e sementes nos braços; só o objetivo muda.
Avaliação: por contexto, 2000 amostras da cabeça → argmax do decoder → excesso de MI por pares (medidas.py) contra
2000 blocos do gerador verdadeiro (mesmo N). Ver PLANO.md.
Uso (Linux): CALM_T6/.venv/bin/python rodar_n0.py [--rapido] [--threads 4]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
from medidas import correlacao_total, permutar_colunas  # noqa: E402

V, K, MOLDES = 64, 4, 32
DEV = "cpu"


def T(a):
    return torch.from_numpy(a).to(DEV)


# ---------------------------------------------------------------- gerador sintético
class Gerador:
    def __init__(self, n_ctx, p_ruido, semente=12345):
        r = np.random.default_rng(semente)
        self.moldes = r.integers(0, V, (MOLDES, K))
        self.pesos = r.dirichlet(np.full(MOLDES, 0.3), n_ctx)          # (C, 32)
        self.p_ruido, self.n_ctx = p_ruido, n_ctx

    def amostrar(self, ctx, rng):
        """ctx (B,) -> blocos (B, K)."""
        cum = self.pesos[ctx].cumsum(1)
        m = (rng.random((len(ctx), 1)) < cum).argmax(1)
        x = self.moldes[m].copy()
        troca = rng.random(x.shape) < self.p_ruido
        x[troca] = rng.integers(0, V, troca.sum())
        return x


# ---------------------------------------------------------------- autoencoder (VAE pequeno, à la CALM)
class AE(nn.Module):
    def __init__(self, d=128, lat=16):
        super().__init__()
        self.emb = nn.Embedding(V, d)
        self.enc = nn.Sequential(nn.Linear(K * d, 4 * d), nn.SiLU(), nn.Linear(4 * d, 2 * d), nn.SiLU(), nn.Linear(2 * d, 2 * lat))
        self.dec = nn.Sequential(nn.Linear(lat, 2 * d), nn.SiLU(), nn.Linear(2 * d, 4 * d), nn.SiLU(), nn.Linear(4 * d, K * d))
        self.norm = nn.LayerNorm(d)
        self.lat = lat

    def codificar(self, x):
        mu, log_std = self.enc(self.emb(x).flatten(1)).chunk(2, -1)
        return mu, log_std

    def logits(self, z):
        h = self.norm(self.dec(z).reshape(*z.shape[:-1], K, -1))
        return h @ self.emb.weight.T                                     # pesos amarrados, como no CALM


def treinar_ae(ger, args, log, kl_peso):
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    ae = AE(lat=args.latente).to(DEV)
    opt = torch.optim.AdamW(ae.parameters(), lr=args.lr_ae, weight_decay=0.01)
    for passo in range(args.passos_ae):
        ctx = rng.integers(0, ger.n_ctx, args.lote_ae)
        x = ger.amostrar(ctx, rng)
        nu = int(args.lote_ae * args.frac_uniforme_ae)
        x[:nu] = rng.integers(0, V, (nu, K))                                  # blocos uniformes (cobertura)
        x = T(x)
        xin = torch.where(torch.rand(x.shape, device=DEV) < args.drop_token_ae, torch.randint(0, V, x.shape, device=DEV), x)  # dropout de token
        mu, log_std = ae.codificar(xin)
        z = mu + torch.randn_like(mu) * log_std.exp()
        z = F.dropout(z, args.drop_latente_ae)
        rec = F.cross_entropy(ae.logits(z).reshape(-1, V), x.reshape(-1))
        kl = (0.5 * (mu ** 2 + (2 * log_std).exp() - 1 - 2 * log_std)).clamp(min=0.5).sum(-1).mean()
        loss = rec * K + kl_peso * kl
        opt.zero_grad(); loss.backward(); opt.step()
        if passo % 1000 == 0 or passo == args.passos_ae - 1:
            log(f"  AE(kl={kl_peso}) passo {passo}: rec {rec.item():.4f} kl {kl.item():.2f}")
    ae.eval()
    for p in ae.parameters():
        p.requires_grad_(False)
    return ae


@torch.no_grad()
def diagnostico_ae(ae, ger, rng):
    ctx = rng.integers(0, ger.n_ctx, 20000)
    x = T(ger.amostrar(ctx, rng))
    mu, log_std = ae.codificar(x)
    sig = log_std.exp()
    out = {"sigma_media": float(sig.mean()), "norma_mu_media": float(mu.norm(dim=-1).mean())}
    for k in (0.0, 1.0, 1.5, 2.0, 3.0, 4.0):
        t = ae.logits(mu + k * sig * torch.randn_like(mu)).argmax(-1)
        out[f"acc_tok_k{k}"] = float((t == x).float().mean())
        out[f"acc_bloco_k{k}"] = float((t == x).all(-1).float().mean())
    return out


# ---------------------------------------------------------------- cabeça (MLPGenerator em escala)
class BlocoMLP(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.in_ln = nn.LayerNorm(c, eps=1e-6)
        self.linears = nn.Sequential(nn.Linear(2 * c, c), nn.SiLU(), nn.Linear(c, c), nn.SiLU(), nn.Linear(c, 2 * c))
        self.down = nn.Linear(c, c)

    def forward(self, x, y):
        g, u = self.linears(torch.cat((self.in_ln(x), y), -1)).chunk(2, -1)
        return x + self.down(F.silu(g) * u)


class Cabeca(nn.Module):
    def __init__(self, dim_h, lat, c=256, ruido=32, blocos=4):
        super().__init__()
        self.ruido = ruido
        self.noise_embd, self.hidden_embd = nn.Linear(ruido, c), nn.Linear(dim_h, c)
        self.norm_noise, self.norm_hidden = nn.LayerNorm(c, eps=1e-6), nn.LayerNorm(c, eps=1e-6)
        self.blocos = nn.ModuleList([BlocoMLP(c) for _ in range(blocos)])
        self.final = nn.Sequential(nn.LayerNorm(c, eps=1e-6), nn.Linear(c, c), nn.SiLU(), nn.Linear(c, lat))

    def forward(self, h, n, gerador=None):
        """h (B, dh) -> z (n, B, lat)."""
        u = torch.rand((n, *h.shape[:-1], self.ruido), generator=gerador, device=h.device) - 0.5
        x = self.norm_noise(self.noise_embd(u))
        y = self.norm_hidden(self.hidden_embd(h)).unsqueeze(0).expand(n, -1, -1)
        for b in self.blocos:
            x = b(x, y)
        return self.final(x)


def energy_score(x, mu, log_std, n_y=100):
    """Igual ao oficial (β = 1): x (n, B, D); devolve score (B,) = dist_x − 2·dist_y (maior é melhor)."""
    n = x.shape[0]
    dx = torch.cdist(x.transpose(0, 1), x.transpose(0, 1)).sum((1, 2)) / (n * (n - 1))
    y = mu.unsqueeze(0) + torch.randn((n_y, *mu.shape), device=mu.device) * log_std.exp().unsqueeze(0)
    dy = torch.cdist(x.transpose(0, 1), y.transpose(0, 1)).mean((1, 2))
    return dx - 2 * dy


def treinar_cabeca(ae, ger, H, lam, semente, args, log):
    torch.manual_seed(semente)
    rng = np.random.default_rng(semente)
    cab = Cabeca(H.shape[1], args.latente, c=args.largura).to(DEV)
    opt = torch.optim.AdamW(cab.parameters(), lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.passos)
    hist = []
    for passo in range(args.passos):
        ctx = rng.integers(0, ger.n_ctx, args.lote)
        x = T(ger.amostrar(ctx, rng))
        with torch.no_grad():
            mu, log_std = ae.codificar(x)
        z = cab(H[T(ctx)], 8)
        es = energy_score(z, mu, log_std).mean()
        loss = -es
        ce = torch.tensor(0.0)
        if lam > 0:
            lg = ae.logits(z)                                             # (8, B, K, V)
            ce = F.cross_entropy(lg.reshape(-1, V), x.unsqueeze(0).expand(8, -1, -1).reshape(-1))
            loss = loss + lam * ce
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if passo % 500 == 0 or passo == args.passos - 1:
            hist.append({"passo": passo, "es": float(es), "ce": float(ce)})
            log(f"    λ={lam} s={semente} passo {passo}: ES {es.item():.4f} CE {ce.item():.4f}")
    cab.eval()
    return cab, hist


# ---------------------------------------------------------------- avaliação
def medir(b, rng):
    x, xp = correlacao_total(b), correlacao_total(permutar_colunas(b, rng))
    return x["mi_pares_soma_mm"] - xp["mi_pares_soma_mm"], x["tc_mm"] - xp["tc_mm"]


@torch.no_grad()
def avaliar(cab, ae, ger, H, ctxs, n, semente, ref_cache):
    rng = np.random.default_rng(10_000 + semente)
    g = torch.Generator(device=DEV).manual_seed(20_000 + semente)
    linhas = []
    es_tot = []
    for c in ctxs:
        z = cab(H[[c]], n, g)[:, 0]                                       # (n, lat)
        b = ae.logits(z).argmax(-1).cpu().numpy()
        ref = ref_cache[c]
        mi, tc = medir(b, rng)
        # acurácia por token contra sorteios independentes do gerador verdadeiro (mesmo N)
        acc = float((b == ref["blocos"]).mean())
        tv = float(np.mean([0.5 * np.abs(np.bincount(b[:, k], minlength=V) / n
                                         - np.bincount(ref["blocos"][:, k], minlength=V) / n).sum() for k in range(K)]))
        mu, log_std = ae.codificar(T(ref["blocos"][:400]))
        # distância das amostras ao μ mais próximo dos blocos verdadeiros, em σ (como a unidade do E01)
        d = (((z[:256, None] - mu[None]) / log_std.exp()[None]) ** 2).mean(-1).sqrt().min(1).values
        # ES de avaliação: 64 amostras contra 64 alvos verdadeiros (μ + σε), média
        es_val = energy_score(z[:64].unsqueeze(1).expand(-1, 64, -1), mu[:64], log_std[:64]).mean()
        es_tot.append(float(es_val))
        bloco_valido = float(np.isin(b @ (V ** np.arange(K)), ger.moldes @ (V ** np.arange(K))).mean())
        d = d.cpu()
        linhas.append({"ctx": int(c), "exc_mi": mi, "exc_tc": tc, "exc_mi_ref": ref["exc_mi"], "exc_tc_ref": ref["exc_tc"],
                       "acc_tok": acc, "tv_marginal": tv, "es_val": float(es_val),
                       "dist_sigma_mediana": float(d.median()), "frac_bloco_e_molde": bloco_valido,
                       "distintos": int(len(np.unique(b, axis=0)))})
    return linhas


def razao(linhas, a="exc_mi", b="exc_mi_ref"):
    return float(np.sum([l[a] for l in linhas]) / np.sum([l[b] for l in linhas]))


def boot_ctx(por_semente, est, n=5000, semente=0):
    """Bootstrap de contextos (mesmos contextos sorteados em todas as sementes)."""
    rng = np.random.default_rng(semente)
    nctx = len(next(iter(por_semente.values())))
    out = []
    for _ in range(n):
        idx = rng.integers(0, nctx, nctx)
        out.append(est({s: [ls[i] for i in idx] for s, ls in por_semente.items()}))
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rapido", action="store_true")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--contextos", type=int, default=64)
    ap.add_argument("--p-ruido", type=float, default=0.1)
    ap.add_argument("--latente", type=int, default=16)
    ap.add_argument("--kl-pesos", type=float, nargs="+", default=[0.002, 0.02, 0.2],
                    help="candidatos; escolhido pela regra registrada (margem parecida com a do CALM, E01)")
    ap.add_argument("--passos-ae", type=int, default=6000)
    ap.add_argument("--lote-ae", type=int, default=512)
    ap.add_argument("--frac-uniforme-ae", type=float, default=0.5)
    ap.add_argument("--drop-token-ae", type=float, default=0.0)
    ap.add_argument("--drop-latente-ae", type=float, default=0.15)
    ap.add_argument("--lr-ae", type=float, default=2e-3)
    ap.add_argument("--passos", type=int, default=4000)
    ap.add_argument("--lote", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--largura", type=int, default=256)
    ap.add_argument("--lambdas", type=float, nargs="+", default=[0.0, 0.1, 1.0])
    ap.add_argument("--sementes", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--n-aval", type=int, default=2000)
    ap.add_argument("--dispositivo", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--saida", default=str(AQUI / "resultado_n0.json"))
    ap.add_argument("--so-ae", action="store_true", help="só treina o AE e imprime o diagnóstico de margem (calibração)")
    args = ap.parse_args()
    if args.rapido:
        args.passos_ae, args.passos, args.sementes, args.n_aval, args.contextos, args.kl_pesos = 200, 60, [0], 300, 8, [0.02]
    torch.set_num_threads(args.threads)
    global DEV
    DEV = args.dispositivo
    t0 = time.time()
    log = lambda s: print(f"[{time.time() - t0:6.0f}s] {s}", flush=True)
    ger = Gerador(args.contextos, args.p_ruido)
    H = T(np.random.default_rng(999).standard_normal((args.contextos, 64))).float()
    # regra registrada no PLANO (Adendo 1): entre os AEs com acc_tok(k=0) >= 0,99 e acc_tok(k=1,5) >= 0,98,
    # o de acc_tok(k=3) mais perto de 0,555 (curva do E01); se nenhum passa, o de maior acc_tok(k=0)
    candidatos = []
    for klp in args.kl_pesos:
        log(f"treinando autoencoder kl_peso={klp}")
        ae_c = treinar_ae(ger, args, log, klp)
        dg = diagnostico_ae(ae_c, ger, np.random.default_rng(5))
        log(f"AE kl={klp}: {dg}")
        candidatos.append((klp, ae_c, dg))
    validos = [c for c in candidatos if c[2]["acc_tok_k0.0"] >= 0.99 and c[2]["acc_tok_k1.5"] >= 0.98]
    if validos:
        klp, ae, diag = min(validos, key=lambda c: abs(c[2]["acc_tok_k3.0"] - 0.555))
    else:
        klp, ae, diag = max(candidatos, key=lambda c: c[2]["acc_tok_k0.0"])
    diag = {**diag, "kl_peso_escolhido": klp, "candidatos": {str(c[0]): c[2] for c in candidatos}}
    log(f"AE escolhido: kl_peso={klp}")
    if args.so_ae:
        print(json.dumps(diag))
        return
    ctxs = list(range(args.contextos))
    rref = np.random.default_rng(777)
    ref_cache, sanidade = {}, []
    for c in ctxs:
        blocos = ger.amostrar(np.full(args.n_aval, c), rref)
        mi, tc = medir(blocos, rref)
        # independentes para a acurácia (outro sorteio do verdadeiro)
        ref_cache[c] = {"blocos": ger.amostrar(np.full(args.n_aval, c), rref), "exc_mi": mi, "exc_tc": tc}
        with torch.no_grad():
            mu, _ = ae.codificar(T(blocos))
            rec = ae.logits(mu).argmax(-1).cpu().numpy()
        mi0, tc0 = medir(rec, rref)
        sanidade.append({"ctx": c, "exc_mi": mi0, "exc_tc": tc0, "exc_mi_ref": mi, "exc_tc_ref": tc})
    r0 = razao(sanidade)
    log(f"referência a 0 ruído (encode→decode do verdadeiro): razão {r0:.3f}; exc MI ref médio {np.mean([s['exc_mi_ref'] for s in sanidade]):.3f}")
    bracos = {}
    for lam in args.lambdas:
        por_sem, hist = {}, {}
        for s in args.sementes:
            cab, hst = treinar_cabeca(ae, ger, H, lam, s, args, log)
            por_sem[s] = avaliar(cab, ae, ger, H, ctxs, args.n_aval, s, ref_cache)
            hist[s] = hst
            log(f"  λ={lam} s={s}: razão MI {razao(por_sem[s]):.3f} TC {razao(por_sem[s], 'exc_tc', 'exc_tc_ref'):.3f} "
                f"acc {np.mean([l['acc_tok'] for l in por_sem[s]]):.3f} ES {np.mean([l['es_val'] for l in por_sem[s]]):.4f} "
                f"dist σ {np.median([l['dist_sigma_mediana'] for l in por_sem[s]]):.2f}")
        bracos[lam] = (por_sem, hist)

    def est_razao(ps, a="exc_mi", b="exc_mi_ref"):
        return float(np.mean([razao(ls, a, b) for ls in ps.values()]))
    res = {"sanidade_razao_0_ruido": r0, "autoencoder": diag, "bracos": {}}
    base = bracos[0.0][0] if 0.0 in bracos else None
    for lam, (ps, hist) in bracos.items():
        d = {"razao_exc_mi_media_sementes": est_razao(ps), "ic95": boot_ctx(ps, est_razao),
             "razao_por_semente": {str(s): razao(ls) for s, ls in ps.items()},
             "razao_exc_tc_media_sementes": est_razao(ps, "exc_tc", "exc_tc_ref"),
             "ic95_tc": boot_ctx(ps, lambda q: est_razao(q, "exc_tc", "exc_tc_ref")),
             "acc_tok": float(np.mean([l["acc_tok"] for ls in ps.values() for l in ls])),
             "tv_marginal": float(np.mean([l["tv_marginal"] for ls in ps.values() for l in ls])),
             "es_val": float(np.mean([l["es_val"] for ls in ps.values() for l in ls])),
             "dist_sigma_mediana": float(np.median([l["dist_sigma_mediana"] for ls in ps.values() for l in ls])),
             "frac_bloco_e_molde": float(np.mean([l["frac_bloco_e_molde"] for ls in ps.values() for l in ls])),
             "historico": {str(s): h for s, h in hist.items()}}
        if base is not None and lam != 0.0:
            pares = {s: list(zip(ps[s], base[s])) for s in ps}
            def dif(q):
                return float(np.mean([razao([a for a, _ in ls]) - razao([b for _, b in ls]) for ls in q.values()]))
            d["dif_razao_vs_ES"] = dif(pares)
            d["ic95_dif_razao_vs_ES"] = boot_ctx(pares, dif)
            d["dif_acc_tok_pp_vs_ES"] = 100 * (d["acc_tok"] - float(np.mean([l["acc_tok"] for ls in base.values() for l in ls])))
            es_b = float(np.mean([l["es_val"] for ls in base.values() for l in ls]))
            d["piora_rel_es_vs_ES"] = float((es_b - d["es_val"]) / abs(es_b))   # ES maior é melhor
        res["bracos"][f"lambda={lam}"] = d
    # veredito (regras do PLANO)
    if base is not None:
        es0 = res["bracos"]["lambda=0.0"]
        ce = [res["bracos"][f"lambda={l}"] for l in args.lambdas if l > 0]
        melhor = max(ce, key=lambda d: d["razao_exc_mi_media_sementes"]) if ce else None
        guardas = {"ref_0_ruido_ge_0_9": bool(r0 >= 0.9)}
        if melhor:
            guardas["acc_marginal_dentro_5pp"] = bool(abs(melhor["dif_acc_tok_pp_vs_ES"]) <= 5)
            guardas["es_nao_piora_mais_10pc"] = bool(melhor["piora_rel_es_vs_ES"] <= 0.10)
        res["veredito"] = {
            "guardas": guardas,
            "ES_puro_le_0_5": bool(es0["razao_exc_mi_media_sementes"] <= 0.5),
            "ES_puro_ge_0_8_alternativa": bool(es0["razao_exc_mi_media_sementes"] >= 0.8),
            "ES_CE_ge_0_8_e_mais_0_3_ic_exclui_0": {f"lambda={l}": bool(res["bracos"][f"lambda={l}"]["razao_exc_mi_media_sementes"] >= 0.8
                                                                     and res["bracos"][f"lambda={l}"]["dif_razao_vs_ES"] >= 0.3
                                                                     and res["bracos"][f"lambda={l}"]["ic95_dif_razao_vs_ES"][0] > 0)
                                                    for l in args.lambdas if l > 0}}
    print(json.dumps(res, indent=1, ensure_ascii=False, default=str), flush=True)
    sys.path.insert(0, str(AQUI.parents[2] / "CALM_T6/src"))
    from calm_t6.registro import metadados, salvar_json
    salvar_json(Path(args.saida), {
        "meta": metadados("r2 F-brinquedo-ES-vs-CE (N0): CALM de brinquedo, ES puro vs ES + λ·CE",
                          dispositivo=DEV, segundos_total=time.time() - t0, threads=args.threads),
        "config": {**vars(args), "V": V, "K": K, "moldes": MOLDES, "dirichlet": 0.3,
                   "es": "oficial: dist_x − 2·dist_y, 8 amostras, 100 alvos y = μ + σε, β = 1",
                   "ce": "CE do bloco verdadeiro pelo decoder congelado, média sobre as 8 amostras",
                   "razao": "Σ_ctx excesso MI(amostras) / Σ_ctx excesso MI(gerador verdadeiro), mesmo N; média das sementes; IC95% bootstrap de contextos"},
        "resumo": res,
        "por_contexto": {f"lambda={lam}": {str(s): ls for s, ls in ps.items()} for lam, (ps, _) in bracos.items()},
        "sanidade_por_contexto": sanidade})
    log(f"salvo em {args.saida}")


if __name__ == "__main__":
    main()
