"""bk_vazamento-cabeca-decoder-escala — etapa CALM (Spark, fp32): braços (a)–(f) do r5_B + amostras (c) do r4_C, em M, L e XL.

Junta rodada4/r4_C-vazamento-reverso/rodar_calm.py (amostras (c): 64 por posição, ruído uniforme do gerador cuda semeado em
7000 + doc com a forma (nº de posições do doc, 64, noise)) e a parte CALM de rodada5/r5_B-cabeca-vs-decoder/rodar.py
(momentos N=2000, braços, raio, fronteira, reprojeção, cobertura n=128), SEM a pontuação Pythia-1b (feita na 3050 por
pontuar_bk.py). Posições: pool de 847 de posicoes_bk_vaz.json (sha256 conferido; disjuntas de posicoes_c/holdout/R3).
Por posição e modelo:
  Xall = cabeça(h, rand(1, 2000+128) − 0,5), gerador cuda semeado em 70000 + 1000·doc + j: Xm = 2000 primeiras (momentos e
  c4 por decodificação das 2000 — define o estrato "aberta" = c4_XL < 1e-3 como no r4_C), X128 = 128 seguintes (cobertura).
  Braços (blocos por argmax do decoder): a = dec(m_cab); b = μ_true + 9,2·u/|u| (raio fixo do r5_B); b_r = μ_true + r·u/|u|
  com r = mediana |x_i − m_cab| da posição/modelo ("raio da cabeça"); b2 = μ_true + N(0, tr Σ_cab/D·I); c = as 64 do r4;
  d = μ_true + σ_true⊙ε; e = μ_true + (x_i − m_cab); f = desconvolução (σ̄² do WikiText train, sigma2_bar.json); f_iso.
  Ruídos de b, b_r, b2, d, controle e direções: gerador cuda 5151, reiniciado a cada modelo (iguais entre M, L e XL).
  Escalares: tr Σ_cab, tr Σ_post, viés, PR, Spearman var×σ², raios, fronteira (8 direções da cabeça + 8 aleatórias, a partir
  de μ_true e de m_cab), exatidão por braço, reprojeção |x − μ(dec(x))| das 64 (c), cobertura n=128 (oficial, f, f_iso), c4.
Grava os blocos por braço e os escalares, por modelo, com JSON parcial após cada modelo. Timebox: corta POSIÇÕES, nunca modelos.
Uso: python3 rodar_calm_bk.py --saida X.json [--modelos m l xl] [--rapido] [--timebox-min 110]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
from posicoes_bk import carregar  # noqa: E402

from calm_t6.brier import estados_ocultos  # noqa: E402
from calm_t6.registro import metadados, salvar_json  # noqa: E402
from calm_t6.upstream import carregar_calm, carregar_tokenizer, revisao_checkpoint  # noqa: E402

RAIO_B, N_MOM, N_COB, N_C = 9.2, 2000, 128, 64
CARGA_EST = {"m": 30, "l": 45, "xl": 70}


@torch.no_grad()
def amostrar_cabeca(cab, h, ruido, pedaco=8):
    saidas = []
    for i in range(0, h.shape[0], pedaco):
        ne = cab.norm_noise(cab.noise_embd(ruido[i:i + pedaco]))
        hs = cab.norm_hidden(cab.hidden_embd(h[i:i + pedaco])).unsqueeze(1).expand(-1, ruido.shape[1], -1)
        for bloco in cab.mlp_blocks:
            ne = bloco(ne, hs)
        saidas.append(cab.final_layer(ne))
    return torch.cat(saidas).float()


@torch.no_grad()
def codificar(ae, blocos, dev, pedaco=8192):
    b = torch.as_tensor(blocos, device=dev).long()
    mus, lss = [], []
    for i in range(0, len(b), pedaco):
        lat = ae.encoder(input_ids=b[i:i + pedaco].reshape(1, -1))[0].float()
        m, ls = torch.chunk(lat, 2, dim=-1)
        mus.append(m); lss.append(ls)
    return torch.cat(mus), torch.cat(lss)


PEDACO_DEC = [1024]


@torch.no_grad()
def decodificar(ae, z, pedaco=None):
    """argmax do decoder do AE (igual a comum.decodificar do r5_B). z (N, D) -> (N, 4)."""
    pedaco = pedaco or PEDACO_DEC[0]
    out = []
    for i in range(0, len(z), pedaco):
        zz = z[i:i + pedaco]
        out.append(ae.decoder(latent_states=zz.unsqueeze(0))[0].reshape(zz.shape[0], 4, -1).argmax(-1))
    return torch.cat(out) if out else torch.zeros((0, 4), dtype=torch.long, device=z.device)


@torch.no_grad()
def fronteira(ae, mu, alvo, dirs, tmax=40.0, grade=20, bis=8):
    """Cópia do r5_B (bissecção vetorizada). -> t* (M,), censurado (M,)."""
    dev = mu.device
    ts = torch.linspace(tmax / grade, tmax, grade, device=dev)
    M = dirs.shape[0]
    pts = (mu[None, None] + ts[None, :, None] * dirs[:, None]).reshape(-1, mu.shape[0])
    dec = decodificar(ae, pts).reshape(M, grade, 4)
    muda = (dec != alvo[None, None]).any(-1)
    cens = ~muda.any(1)
    i = muda.float().argmax(1)
    hi = ts[i].clone()
    lo = torch.where(i == 0, torch.zeros(M, device=dev), ts[(i - 1).clamp(min=0)])
    for _ in range(bis):
        md = 0.5 * (lo + hi)
        d = decodificar(ae, mu[None] + md[:, None] * dirs)
        troca = (d != alvo[None]).any(-1)
        hi = torch.where(troca, md, hi)
        lo = torch.where(troca, lo, md)
    return torch.where(cens, torch.full((M,), tmax, device=dev), hi).cpu().numpy(), cens.cpu().numpy()


def desconv(X, m, var, s2):
    fat = torch.sqrt(torch.clamp(1 - s2 / var.clamp(min=1e-12), min=0))
    return m + (X - m) * fat, float(fat.mean())


def colisao_linhas(t):
    n = t.shape[0]
    _, cont = torch.unique(t, dim=0, return_counts=True)
    cont = cont.double()
    return float((cont * (cont - 1)).sum() / (n * (n - 1)))


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--saida", required=True)
    ap.add_argument("--modelos", nargs="+", default=["m", "l", "xl"])
    ap.add_argument("--rapido", action="store_true", help="2 documentos, só M")
    ap.add_argument("--timebox-min", type=float, default=110.0)
    ap.add_argument("--pedaco-dec", type=int, default=1024, help="vetores por chamada do decoder (exato; 256 na 3050)")
    args = ap.parse_args()
    PEDACO_DEC[0] = args.pedaco_dec
    if args.rapido and args.modelos == ["m", "l", "xl"]:
        args.modelos = ["m"]
    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = carregar_tokenizer("m")
    itens, h_pos = carregar(tok, "vaz")
    if args.rapido:
        itens = itens[:2]
    s2 = json.loads((AQUI / "sigma2_bar.json").read_text())
    s2bar = torch.tensor(s2["sigma2_bar"], device=dev)
    res, meta_mod = {}, {}
    for nome in args.modelos:
        t1 = time.time()
        modelo = carregar_calm(nome, device=dev)          # fp32
        cab, ae = modelo.generative_head, modelo.ae_model
        D = modelo.config.latent_size
        t_carga = time.time() - t1
        restantes = args.modelos[args.modelos.index(nome):]
        orc = max(60.0, (args.timebox_min * 60 - (time.time() - t0) - sum(CARGA_EST[m] for m in restantes[1:])) / len(restantes))
        gb = torch.Generator(device=dev).manual_seed(5151)
        t2, linhas, cortado = time.time(), [], False
        for item in itens:
            if time.time() - t2 > orc:
                cortado = True
                break
            d, js = item["doc"], item["posicoes"]
            with torch.no_grad():
                H = estados_ocultos(modelo, torch.tensor([item["ids"]], device=dev))[0].float()
            g = torch.Generator(device=dev).manual_seed(7000 + d)
            ruido = torch.rand((len(js), N_C, cab.noise_size), generator=g, device=dev) - 0.5
            X64 = amostrar_cabeca(cab, H[[j - 1 for j in js]], ruido)
            for i, j in enumerate(js):
                y_l = list(item["ids"][4 * j:4 * j + 4])
                y = torch.tensor(y_l, device=dev)
                mu, ls = codificar(ae, y[None], dev)
                mu, sg = mu[0], ls[0].exp()
                X = X64[i]
                gm = torch.Generator(device=dev).manual_seed(70000 + 1000 * d + j)
                Xall = amostrar_cabeca(cab, H[[j - 1]], torch.rand((1, N_MOM + N_COB, cab.noise_size), generator=gm, device=dev) - 0.5)[0]
                Xm, X128 = Xall[:N_MOM], Xall[N_MOM:]
                m = Xm.mean(0)
                Xc = Xm - m
                cov = Xc.T @ Xc / N_MOM
                var = cov.diagonal()
                trS = float(var.sum())
                pr = float(trS ** 2 / (cov ** 2).sum())
                vies2 = float(((m - mu) ** 2).sum())
                e_dist2 = float(((Xm - mu) ** 2).sum(1).mean())
                trP = float((sg ** 2).sum())
                rho = spearman(var.cpu().numpy(), (sg ** 2).cpu().numpy())
                Tm = decodificar(ae, Xm)
                c4 = colisao_linhas(Tm)
                acc_mom = float((Tm == y[None]).all(1).float().mean())
                Yc = mu + sg * torch.randn((N_MOM, D), generator=gb, device=dev)
                mc = Yc.mean(0)
                ctrl = {"vies_frac": float(((mc - mu) ** 2).sum() / ((Yc - mu) ** 2).sum(1).mean()),
                        "razao_tr": float(((Yc - mc) ** 2).sum(1).mean() / trP)}
                raio_xm = float((X - m).norm(dim=1).median())
                u = torch.randn((N_C, D), generator=gb, device=dev)
                un = u / u.norm(dim=1, keepdim=True)
                b2n = torch.randn((N_C, D), generator=gb, device=dev)
                dn = torch.randn((N_C, D), generator=gb, device=dev)
                f, fat_med = desconv(X, m, var, s2bar)
                Z = {"a": m[None], "b": mu + RAIO_B * un, "b_r": mu + raio_xm * un, "b2": mu + b2n * (trS / D) ** 0.5,
                     "c": X, "d": mu + sg * dn, "e": mu + (X - m), "f": f, "f_iso": m + (X - m) * fat_med}
                blocos = {k: decodificar(ae, z) for k, z in Z.items()}
                mu_rep, _ = codificar(ae, blocos["c"], dev)
                reproj = (X - mu_rep).norm(dim=1).cpu().numpy()
                dh = X[:8] - m; dh = dh / dh.norm(dim=1, keepdim=True)
                dr = torch.randn((8, D), generator=gb, device=dev); dr = dr / dr.norm(dim=1, keepdim=True)
                dirs = torch.cat([dh, dr])
                dec_mu = decodificar(ae, mu[None])[0]
                t_mu, c_mu = fronteira(ae, mu, dec_mu, dirs)
                t_m, c_m = fronteira(ae, m, blocos["a"][0], dirs)
                f128, fm128 = desconv(X128, m, var, s2bar)
                cob = {k: bool((decodificar(ae, z) == y[None]).all(1).any())
                       for k, z in (("oficial", X128), ("f", f128), ("f_iso", m + (X128 - m) * fm128))}
                bl_np = {k: v.cpu().numpy() for k, v in blocos.items()}
                y_np = np.array(y_l)
                linhas.append({
                    "doc": d, "fonte": item["fonte"], "j": j, "y": y_l, "c4_n2000": c4, "acc_bloco_n2000": acc_mom,
                    "blocos": {k: v.tolist() for k, v in bl_np.items()},
                    "trS_cab": trS, "trS_post": trP, "razao_tr": trS / trP, "vies2": vies2, "e_dist2": e_dist2,
                    "vies_frac": vies2 / e_dist2, "pr": pr, "spearman_var_sigma2": rho, "controle": ctrl,
                    "raio_med_x_m": raio_xm, "raio_med_x_mu": float((X - mu).norm(dim=1).median()), "fat_desconv_medio": fat_med,
                    "fronteira_mu_cabeca": float(np.median(t_mu[:8])), "fronteira_mu_aleat": float(np.median(t_mu[8:])),
                    "fronteira_m_cabeca": float(np.median(t_m[:8])), "fronteira_m_aleat": float(np.median(t_m[8:])),
                    "censura_mu": float(c_mu.mean()), "censura_m": float(c_m.mean()),
                    "dec_mu_correto": bool((dec_mu.cpu().numpy() == y_np).all()), "dec_m_correto": bool((bl_np["a"][0] == y_np).all()),
                    "exato": {k: float((v == y_np[None]).all(1).mean()) for k, v in bl_np.items()},
                    "reproj": [round(float(r), 4) for r in reproj], "cobertura_128": cob})
        seg = time.time() - t2
        print(f"{nome}: {len(linhas)} posições em {seg:.0f}s (carga {t_carga:.0f}s){' CORTADO' if cortado else ''}", flush=True)
        res[nome] = {"por_posicao": linhas, "cortado_timebox": cortado}
        meta_mod[nome] = {"segundos_carga": t_carga, "segundos_posicoes": seg, "orcamento_s": orc,
                          "revisao": revisao_checkpoint(nome), "noise_size": cab.noise_size}
        del modelo, cab, ae
        if dev == "cuda":
            torch.cuda.empty_cache()
        salvar_json(Path(args.saida), {
            "meta": metadados("bk_vazamento-cabeca-decoder-escala: braços (a)–(f) + amostras (c) em M/L/XL (etapa CALM)",
                              id="bk_vazamento-cabeca-decoder-escala", revisao_hf={"autoencoder": revisao_checkpoint("autoencoder")},
                              dispositivo=dev, segundos_total=time.time() - t0, por_modelo=meta_mod, parcial=nome != args.modelos[-1],
                              pico_memoria_gpu_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2) if dev == "cuda" else None),
            "config": {**vars(args), "precisao": "fp32", "sha256_posicoes": h_pos, "raio_b": RAIO_B, "n_momentos": N_MOM,
                       "n_cobertura": N_COB, "n_c": N_C, "sigma2_bar": {k: v for k, v in s2.items() if k != "sigma2_bar"},
                       "ruidos": "c: cuda 7000+doc, forma (P_doc, 64, noise) (r4); momentos+cobertura: cuda 70000+1000·doc+j, "
                                 "2000+128 numa tiragem; b, b_r, b2, d, controle, direções: cuda 5151 reiniciado por modelo",
                       "estrato_aberta": "c4_n2000 do XL < 1e-3 (aplicado na pontuação/análise)"},
            "resultado": res})
    print("salvo em", args.saida, f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
