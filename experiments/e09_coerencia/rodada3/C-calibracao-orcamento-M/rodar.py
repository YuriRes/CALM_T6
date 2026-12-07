"""r3_C-calibracao-orcamento-M (rodada 3, N1): calibração energética e orçamento de variância da cabeça.

Teacher forcing no WikiText-103 (teste), posições `posicoes_wikitext(por_doc=32)` (as 16 primeiras = r1_F-dispersão, 1024 tokens com
BOS), N = 2000 amostras da cabeça oficial por posição (fp32). Por posição grava:
  * orçamento: tr Cov_cabeça (não viesada), tr Σ_post = Σ σ_d² (encoder no bloco verdadeiro), tr(Σ⁻¹Cov)/128,
    espectro de Cov em unidades de σ̄² = tr Σ/128 (128 autovalores), ‖m − μ‖² (m = média das N) e a versão
    corrigida do ruído de MC (− tr Cov/N);
  * calibração energética: r = E‖X − y‖ / E‖X − X′‖ para y ∈ {μ + σε (100 sorteios), μ, amostra extra da cabeça
    (100 amostras independentes; sanidade, r = 1 por construção)};
  * PIT por projeção: 32 direções aleatórias fixas, PIT_u = P̂(u·X < u·y) com o 1º sorteio de cada tipo de y;
  * decodificação (argmax do decoder) das N amostras: acurácia por token/bloco, colisão conjunta do bloco C4,
    colisões marginais c_k (k = 1..4) e o braço "produto de marginais" (colunas embaralhadas por posição): C4_emb.
    Lift L = Σ C4 / Σ Π c_k é calculado na análise.
O mesmo script roda o XL (`--modelo xl`) para o r3_E-escala-cabeca-XL: mesmas posições, mesmo ruído.
Uso: python3 rodar.py --saida X.json [--modelo m|xl] [--rapido] [--n 2000] [--por-doc 32]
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
from posicoes import posicoes_wikitext  # noqa: E402

from calm_t6.brier import decodificar_argmax, estados_ocultos  # noqa: E402
from calm_t6.registro import metadados, salvar_json  # noqa: E402
from calm_t6.upstream import carregar_calm, carregar_tokenizer, revisao_checkpoint  # noqa: E402

N_DIR = 32
N_ALVOS = 100


@torch.no_grad()
def amostrar_cabeca(cabeca, h, ruido, pedaco=8):
    """Igual a MLPGenerator.sample, com ruído dado. h (P, H), ruido (P, N, r) -> (P, N, D). Em pedaços de posições."""
    saidas = []
    for i in range(0, h.shape[0], pedaco):
        ne = cabeca.norm_noise(cabeca.noise_embd(ruido[i:i + pedaco]))
        hs = cabeca.norm_hidden(cabeca.hidden_embd(h[i:i + pedaco])).unsqueeze(1).expand(-1, ruido.shape[1], -1)
        for bloco in cabeca.mlp_blocks:
            ne = bloco(ne, hs)
        saidas.append(cabeca.final_layer(ne))
    return torch.cat(saidas)


def colisao_linhas(t):
    """t (N, c) inteiros -> fração de pares i ≠ j com linhas idênticas (estimador U)."""
    n = t.shape[0]
    _, cont = torch.unique(t, dim=0, return_counts=True)
    cont = cont.double()
    return float((cont * (cont - 1)).sum() / (n * (n - 1)))


def media_dist(x, y):
    """E‖x_i − y_r‖ (x (N, D), y (R, D))."""
    return float(torch.cdist(x[None], y[None])[0].mean())


def media_dist_pares(x, pedaco=500):
    """E_{i≠j}‖x_i − x_j‖ sem materializar tudo de uma vez."""
    n, s = x.shape[0], 0.0
    for i in range(0, n, pedaco):
        s += float(torch.cdist(x[None, i:i + pedaco], x[None])[0].sum())
    return s / (n * (n - 1))


def pit(x, y, U):
    """x (N, D), y (D,), U (D, n_dir) -> PIT por direção (n_dir,), empates contam ½."""
    px, py = x @ U, y @ U
    return ((px < py).double().mean(0) + 0.5 * (px == py).double().mean(0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", default="m")
    ap.add_argument("--saida", required=True)
    ap.add_argument("--rapido", action="store_true", help="teste: 2 documentos, 4 posições, N = 200")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--por-doc", type=int, default=32, help="32: guarda ≥100 determinísticas; as 16 primeiras = r1_F")
    ap.add_argument("--semente", type=int, default=0)
    ap.add_argument("--pedaco-dec", type=int, default=2000, help="vetores por chamada do decoder (logits 2000×4×128k fp32 ≈ 4 GB)")
    args = ap.parse_args()
    if args.rapido:
        args.n, args.por_doc = 200, 4
    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = carregar_tokenizer(args.modelo)
    modelo = carregar_calm(args.modelo, device=dev)
    cab, ae = modelo.generative_head, modelo.ae_model
    itens = posicoes_wikitext(tok, por_doc=args.por_doc)
    if args.rapido:
        itens = itens[:2]
    t_carga = time.time() - t0
    N = args.n
    D = modelo.config.latent_size
    gU = torch.Generator(device="cpu").manual_seed(12345)
    U = torch.randn(D, N_DIR, generator=gU)
    U = (U / U.norm(dim=0, keepdim=True)).to(dev)

    linhas = []
    for item in itens:
        ids = torch.tensor([item["ids"]], device=dev)
        h = estados_ocultos(modelo, ids)[0].float()
        js = item["posicoes"]
        P = len(js)
        hsel = h[[j - 1 for j in js]]
        y = torch.tensor(np.asarray(item["ids"]).reshape(-1, 4)[js], device=dev)            # (P, 4)
        lat = ae.encoder(input_ids=y.reshape(1, -1))[0].float()
        mu, log_std = torch.chunk(lat, 2, dim=-1)
        sig = torch.exp(log_std)
        # mesmo gerador para M e XL (ruído pareado): semente 1000·semente + doc, como no r1_F
        g = torch.Generator(device=dev).manual_seed(1000 * args.semente + item["doc"])
        ruido = torch.rand((P, N, cab.noise_size), generator=g, device=dev) - 0.5
        ruido_extra = torch.rand((P, N_ALVOS, cab.noise_size), generator=g, device=dev) - 0.5
        eps = torch.randn((P, N_ALVOS, D), generator=g, device=dev)
        gperm = torch.Generator(device=dev).manual_seed(500000 + item["doc"])
        X = amostrar_cabeca(cab, hsel, ruido).float()                                       # (P, N, D)
        Xe = amostrar_cabeca(cab, hsel, ruido_extra).float()                                # (P, R, D)
        T = decodificar_argmax(ae, X.reshape(-1, D), args.pedaco_dec).reshape(P, N, 4)
        for i, j in enumerate(js):
            x, m = X[i], X[i].mean(0)
            xc = x - m
            cov = (xc.T @ xc) / (N - 1)
            s2 = sig[i] ** 2
            ev = torch.linalg.eigvalsh(cov.double()).flip(0)                                  # decrescente
            sbar2 = float(s2.mean())
            alvo_r = mu[i][None] + sig[i][None] * eps[i]
            d_xx = media_dist_pares(x)
            r_ruid = media_dist(x, alvo_r) / d_xx
            r_mu = media_dist(x, mu[i][None]) / d_xx
            r_extra = media_dist(x, Xe[i]) / d_xx
            t = T[i]
            acerto = t == y[i][None]
            ck = [colisao_linhas(t[:, k:k + 1]) for k in range(4)]
            temb = torch.stack([t[torch.randperm(N, generator=gperm, device=dev), k] for k in range(4)], 1)
            tm = decodificar_argmax(ae, m[None], 8)[0]
            linhas.append({
                "doc": item["doc"], "j": j,
                "tr_cov": float(cov.trace()), "tr_sigma_post": float(s2.sum()),
                "tr_sigmainv_cov_sobre_D": float((cov.diagonal() / s2).mean()),
                "espectro_sobre_sbar2": [round(float(v) / sbar2, 5) for v in ev],
                "n_autoval_menor_0_1_sbar2": int((ev < 0.1 * sbar2).sum()),
                "rank_efetivo": float(ev.sum() ** 2 / (ev ** 2).sum()),
                "erro_media_sq": float(((m - mu[i]) ** 2).sum()),
                "erro_media_sq_corrigido_mc": float(((m - mu[i]) ** 2).sum() - cov.trace() / N),
                "erro_media_sigma_rms": float((((m - mu[i]) / sig[i]) ** 2).mean().sqrt()),
                "e_dist_xx": d_xx, "r_ruidoso": r_ruid, "r_mu": r_mu, "r_extra": r_extra,
                "pit_ruidoso": [round(float(v), 5) for v in pit(x, alvo_r[0], U)],
                "pit_mu": [round(float(v), 5) for v in pit(x, mu[i], U)],
                "pit_extra": [round(float(v), 5) for v in pit(x, Xe[i, 0], U)],
                "acc_tok": float(acerto.float().mean()), "acc_bloco": float(acerto.all(-1).float().mean()),
                "acc_tok_media_decodificada": float((tm == y[i]).float().mean()),
                "c4": colisao_linhas(t), "ck": ck, "c4_embaralhado": colisao_linhas(temb),
                "n_blocos_distintos": int(torch.unique(t, dim=0).shape[0]),
                "bloco_verdadeiro": y[i].tolist(),
            })
        print(f"doc {item['doc']:2d}: {P} posições ({time.time() - t0:.0f}s)", flush=True)

    # resumo rápido (a análise completa, com rótulos GPT-2 e bootstrap, fica em analisar.py)
    arr = lambda k: np.asarray([l[k] for l in linhas], dtype=np.float64)
    pits = {k: np.asarray([l[f"pit_{k}"] for l in linhas]).ravel() for k in ("ruidoso", "mu", "extra")}
    res = {"posicoes": len(linhas), "documentos": len(itens), "n_amostras": N,
           "razao_tr_cov_tr_sigma_todas": float(arr("tr_cov").sum() / arr("tr_sigma_post").sum()),
           "mediana_razao_por_posicao": float(np.median(arr("tr_cov") / arr("tr_sigma_post"))),
           "mediana_n_autoval_menor_0_1": float(np.median(arr("n_autoval_menor_0_1_sbar2"))),
           "r": {k: float(arr(f"e_dist_xx").dot(arr(f"r_{k}")) / arr("e_dist_xx").sum()) for k in ("ruidoso", "mu", "extra")},
           "var_pit_x12": {k: float(v.var() * 12) for k, v in pits.items()},
           "lift_soma": float(arr("c4").sum() / sum(np.prod(l["ck"]) for l in linhas)),
           "lift_embaralhado_soma": float(arr("c4_embaralhado").sum() / sum(np.prod(l["ck"]) for l in linhas)),
           "acc_tok": float(arr("acc_tok").mean()), "acc_bloco": float(arr("acc_bloco").mean())}
    print(json.dumps(res, indent=1), flush=True)
    salvar_json(Path(args.saida), {
        "meta": metadados(f"r3 C-calibracao-orcamento: orçamento de variância, calibração energética e lift da cabeça ({args.modelo})",
                          revisao_hf={"modelo": revisao_checkpoint(args.modelo), "autoencoder": revisao_checkpoint("autoencoder")},
                          dispositivo=dev, segundos_total=time.time() - t0, segundos_carga=t_carga,
                          pico_memoria_gpu_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2) if dev == "cuda" else None),
        "config": {**vars(args), "precisao": "fp32", "latente": D, "noise_size": cab.noise_size,
                   "posicoes": "posicoes_wikitext(por_doc) do r1_F (WikiText-103 teste, 1024 tokens com BOS)",
                   "ruido": "gerador cuda semeado em 1000·semente + doc: rand(P,N,noise)−0,5, depois rand(P,100,noise)−0,5 "
                            "(amostras extras), depois randn(P,100,D) (ε do alvo ruidoso); igual para M e XL",
                   "direcoes_pit": f"{N_DIR} vetores N(0,I) normalizados, semente CPU 12345",
                   "permutacao_produto_marginais": "randperm por coluna, gerador semeado em 500000 + doc",
                   "colisao": "estimador U: Σ n_b(n_b−1) / (N(N−1))"},
        "resumo": res, "por_posicao": linhas})
    print("salvo em", args.saida, f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
