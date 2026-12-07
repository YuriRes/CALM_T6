"""F-dispersao-vs-margem (rodada 1, N1): a nuvem da cabeça é larga demais para a margem do decoder, e o ES não liga?

Teacher forcing no WikiText-103 (teste), 16 posições por documento (amostrador compartilhado com C-quimeras-pmi),
64 amostras da cabeça oficial por posição, 3 sementes de ruído. Para cada posição:
  (a) distância de cada amostra ao μ do encoder do bloco verdadeiro, em unidades de σ do encoder
      (d = sqrt(média_d ((z − μ)/σ)²), a unidade "k" do E01);
  (b) X' = m + a(X − m), m = média das 64 amostras, a em {0, 0,6, ..., 1,4}; a = 0 é decodificar a média.
      Mede acurácia por token e de bloco, Brier-1/Brier-4 de amostra única (estimador U), e o energy score
      ES = E||X' − y|| − ½ E||X' − X''|| contra y = μ (determinístico) e contra y = μ + σε (100 sorteios fixos).
Ver PLANO.md. Uso: python3 rodar.py --saida X.json [--modelo m] [--rapido]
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

ESCALAS = [0.0, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4]
METRICAS = ("acc_tok", "acc_bloco", "brier1", "brier4", "es_mu", "es_ruidoso")


@torch.no_grad()
def amostrar_cabeca(cabeca, h, ruido):
    """Igual a MLPGenerator.sample, mas com o ruído dado. h (P, H), ruido (P, N, ruido) -> z (P, N, latente)."""
    ne = cabeca.norm_noise(cabeca.noise_embd(ruido))
    hs = cabeca.norm_hidden(cabeca.hidden_embd(h)).unsqueeze(1).expand(-1, ruido.shape[1], -1)
    for bloco in cabeca.mlp_blocks:
        ne = bloco(ne, hs)
    return cabeca.final_layer(ne)


def colisao(t):
    """t (P, M, d) inteiros -> taxa de pares (i != j) idênticos por posição (P,)."""
    m = t.shape[1]
    eq = (t[:, :, None, :] == t[:, None, :, :]).all(-1).float().sum((1, 2)) - m
    return eq / (m * (m - 1))


def energy_score(x, y):
    """x (P, M, D) amostras, y (P, R, D) alvos -> E||x − y|| − ½ E_{i≠j}||x_i − x_j|| (P,)."""
    m = x.shape[1]
    termo_y = torch.cdist(x, y).mean((1, 2))
    termo_x = torch.cdist(x, x).sum((1, 2)) / (m * (m - 1))
    return termo_y - 0.5 * termo_x


def bootstrap(por_doc: dict, estat, n=10000, semente=0):
    docs = list(por_doc)
    rng = np.random.default_rng(semente)
    est = [estat(np.concatenate([por_doc[docs[i]] for i in rng.choice(len(docs), len(docs))])) for _ in range(n)]
    return [float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", default="m")
    ap.add_argument("--saida", required=True)
    ap.add_argument("--rapido", action="store_true", help="teste: 2 documentos, 4 posições, 16 amostras, 1 semente")
    ap.add_argument("--amostras", type=int, default=64)
    ap.add_argument("--por-doc", type=int, default=16)
    ap.add_argument("--sementes", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--alvos-ruidosos", type=int, default=100)
    ap.add_argument("--pedaco-dec", type=int, default=1024)
    ap.add_argument("--n-bootstrap", type=int, default=10000)
    args = ap.parse_args()
    if args.rapido:
        args.amostras, args.por_doc, args.sementes, args.pedaco_dec, args.n_bootstrap = 16, 4, [0], 128, 500
    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = carregar_tokenizer(args.modelo)
    modelo = carregar_calm(args.modelo, device=dev)
    cab, ae = modelo.generative_head, modelo.ae_model
    itens = posicoes_wikitext(tok, por_doc=args.por_doc)
    if args.rapido:
        itens = itens[:2]
    t_carga = time.time() - t0
    M, nA = args.amostras, len(ESCALAS)

    linhas = []          # uma por posição (média das sementes)
    for item in itens:
        ids = torch.tensor([item["ids"]], device=dev)
        h = estados_ocultos(modelo, ids)[0]
        js = item["posicoes"]
        P = len(js)
        hsel = h[[j - 1 for j in js]]
        y = torch.tensor(np.asarray(item["ids"]).reshape(-1, 4)[js], device=dev)            # (P, 4)
        lat = ae.encoder(input_ids=y.reshape(1, -1))[0]                                       # (P, 2·latente)
        mu, log_std = torch.chunk(lat, 2, dim=-1)
        sig = torch.exp(log_std)
        acum = {k: torch.zeros(P, nA, device=dev) for k in METRICAS}
        dist_med = torch.zeros(P, device=dev)
        dist_media_m = torch.zeros(P, device=dev)
        frac_dentro = torch.zeros(P, device=dev)
        for s in args.sementes:
            g = torch.Generator(device=dev).manual_seed(1000 * s + item["doc"])
            ruido = torch.rand((P, M, cab.noise_size), generator=g, device=dev) - 0.5
            eps = torch.randn((P, args.alvos_ruidosos, mu.shape[-1]), generator=g, device=dev)
            alvo_ruidoso = mu[:, None] + sig[:, None] * eps
            X = amostrar_cabeca(cab, hsel, ruido)                                             # (P, M, D)
            m = X.mean(1, keepdim=True)
            d = (((X - mu[:, None]) / sig[:, None]) ** 2).mean(-1).sqrt()                      # (P, M)
            dist_med += d.median(1).values
            dist_media_m += (((m[:, 0] - mu) / sig) ** 2).mean(-1).sqrt()
            frac_dentro += (d <= 1.5).float().mean(1)
            for ia, a in enumerate(ESCALAS):
                Xa = m + a * (X - m)
                if a == 0.0:                     # todas as amostras viram a média: decodifica uma vez
                    t = decodificar_argmax(ae, m[:, 0], args.pedaco_dec).reshape(P, 1, 4).expand(P, M, 4)
                else:
                    t = decodificar_argmax(ae, Xa.reshape(-1, Xa.shape[-1]), args.pedaco_dec).reshape(P, M, 4)
                acerto = (t == y[:, None])
                acum["acc_tok"][:, ia] += acerto.float().mean((1, 2))
                acum["acc_bloco"][:, ia] += acerto.all(-1).float().mean(1)
                acum["brier1"][:, ia] += 2 * acerto[..., 0].float().mean(1) - colisao(t[..., :1])
                acum["brier4"][:, ia] += 2 * acerto.all(-1).float().mean(1) - colisao(t)
                if a == 0.0:
                    acum["es_mu"][:, ia] += (m[:, 0] - mu).norm(dim=-1)
                    acum["es_ruidoso"][:, ia] += torch.cdist(m, alvo_ruidoso).mean((1, 2))
                else:
                    acum["es_mu"][:, ia] += energy_score(Xa, mu[:, None])
                    acum["es_ruidoso"][:, ia] += energy_score(Xa, alvo_ruidoso)
        ns = len(args.sementes)
        for i, j in enumerate(js):
            linhas.append({"doc": item["doc"], "j": j,
                           "dist_sigma_mediana": float(dist_med[i] / ns), "dist_sigma_da_media": float(dist_media_m[i] / ns),
                           "frac_amostras_dentro_1_5sigma": float(frac_dentro[i] / ns),
                           **{k: (acum[k][i] / ns).tolist() for k in METRICAS}})
        print(f"doc {item['doc']:2d}: {P} posições ({time.time() - t0:.0f}s)", flush=True)

    # ---------------- análise ----------------
    por_doc = {}
    for l in linhas:
        por_doc.setdefault(l["doc"], []).append(l)
    arr = lambda chave, docs: {d: np.asarray([l[chave] for l in por_doc[d]]) for d in docs}
    todos = list(por_doc)
    ia1, ia0 = ESCALAS.index(1.0), ESCALAS.index(0.0)
    nb = args.n_bootstrap
    res = {"posicoes": len(linhas), "documentos": len(todos), "escalas": ESCALAS}
    dm = np.asarray([l["dist_sigma_mediana"] for l in linhas])
    res["a_dist_sigma_mediana"] = {"mediana_das_posicoes": float(np.median(dm)), "media": float(dm.mean()),
                                   "frac_posicoes_mediana_maior_igual_1_5": float((dm >= 1.5).mean()),
                                   "frac_amostras_dentro_1_5sigma_media": float(np.mean([l["frac_amostras_dentro_1_5sigma"] for l in linhas])),
                                   "dist_sigma_da_media_mediana": float(np.median([l["dist_sigma_da_media"] for l in linhas]))}
    acc = arr("acc_tok", todos)
    razao = lambda a: a[:, ia0].mean() / max(a[:, ia1].mean(), 1e-12)
    dif = lambda a: (a[:, ia0] - a[:, ia1]).mean()
    tudo = np.concatenate(list(acc.values()))
    res["a_media_vs_amostra"] = {"acc_tok_media_decodificada": float(tudo[:, ia0].mean()),
                                 "acc_tok_amostra_isolada": float(tudo[:, ia1].mean()),
                                 "razao": float(razao(tudo)), "ic95_razao": bootstrap(acc, razao, nb),
                                 "diferenca": float(dif(tudo)), "ic95_diferenca": bootstrap(acc, dif, nb)}
    curvas = {}
    for k in METRICAS:
        a = np.concatenate(list(arr(k, todos).values()))
        curvas[k] = a.mean(0).tolist()
    curvas["es_mu_relativo_a1"] = [(v - curvas["es_mu"][ia1]) / abs(curvas["es_mu"][ia1]) for v in curvas["es_mu"]]
    curvas["es_ruidoso_relativo_a1"] = [(v - curvas["es_ruidoso"][ia1]) / abs(curvas["es_ruidoso"][ia1]) for v in curvas["es_ruidoso"]]
    curvas["acc_bloco_relativa_a1"] = [(v - curvas["acc_bloco"][ia1]) / max(curvas["acc_bloco"][ia1], 1e-12) for v in curvas["acc_bloco"]]
    nz = [i for i, a in enumerate(ESCALAS) if a > 0]
    curvas["a_min_es_ruidoso"] = ESCALAS[min(nz, key=lambda i: curvas["es_ruidoso"][i])]
    curvas["a_min_es_mu"] = ESCALAS[min(nz, key=lambda i: curvas["es_mu"][i])]
    curvas["a_max_acc_bloco"] = ESCALAS[max(nz, key=lambda i: curvas["acc_bloco"][i])]
    res["b_curvas"] = curvas
    faixa = [i for i, a in enumerate(ESCALAS) if 0.8 <= a <= 1.2]
    res["b_previsao"] = {"max_var_rel_es_ruidoso_0_8_a_1_2": float(max(abs(curvas["es_ruidoso_relativo_a1"][i]) for i in faixa)),
                         "max_var_rel_acc_bloco_0_8_a_1_2": float(max(abs(curvas["acc_bloco_relativa_a1"][i]) for i in faixa)),
                         "es_ruidoso_rel_em_1_2": float(curvas["es_ruidoso_relativo_a1"][ESCALAS.index(1.2)])}
    # promoção: a* < 1 escolhido nos documentos pares, avaliado nos ímpares
    A = [d for d in todos if d % 2 == 0]
    B = [d for d in todos if d % 2 == 1]
    abl = np.concatenate(list(arr("acc_bloco", A).values())).mean(0)
    menores = [i for i, a in enumerate(ESCALAS) if 0 < a < 1]
    ia_star = max(menores, key=lambda i: abl[i])
    acc_b = arr("acc_bloco", B)
    acct_b = arr("acc_tok", B)
    br1_b = arr("brier1", B)
    esr_b = np.concatenate(list(arr("es_ruidoso", B).values())).mean(0)
    d_bloco = lambda a: (a[:, ia_star] - a[:, ia1]).mean()
    res["promocao"] = {"a_estrela_metade_A": ESCALAS[ia_star],
                       "dif_acc_bloco_B": float(d_bloco(np.concatenate(list(acc_b.values())))),
                       "ic95_dif_acc_bloco_B": bootstrap(acc_b, d_bloco, nb),
                       "dif_acc_tok_B": float(d_bloco(np.concatenate(list(acct_b.values())))),
                       "ic95_dif_acc_tok_B": bootstrap(acct_b, d_bloco, nb),
                       "dif_brier1_B": float(d_bloco(np.concatenate(list(br1_b.values())))),
                       "ic95_dif_brier1_B": bootstrap(br1_b, d_bloco, nb),
                       "var_rel_es_ruidoso_B": float((esr_b[ia_star] - esr_b[ia1]) / abs(esr_b[ia1]))}
    p = res["promocao"]
    p["promove"] = bool(p["ic95_dif_acc_bloco_B"][0] > 0 and abs(p["var_rel_es_ruidoso_B"]) <= 0.02 and p["ic95_dif_brier1_B"][0] > 0)
    print(json.dumps(res, indent=1), flush=True)
    salvar_json(Path(args.saida), {
        "meta": metadados("r1 F-dispersao-vs-margem: dispersão da cabeça vs margem do decoder; ES vs acurácia",
                          revisao_hf={"modelo": revisao_checkpoint(args.modelo), "autoencoder": revisao_checkpoint("autoencoder")},
                          dispositivo=dev, segundos_total=time.time() - t0, segundos_carga=t_carga,
                          pico_memoria_gpu_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2) if dev == "cuda" else None),
        "config": {**vars(args), "escalas": ESCALAS, "precisao": "fp32",
                   "distancia": "sqrt(média_d ((z − μ)/σ)²), μ e σ do encoder no bloco verdadeiro (unidade k do E01)",
                   "es": "E||X' − y|| − ½ E_{i≠j}||X'_i − X'_j|| (β = 1; o loss oficial é 2× isto com sinal trocado); a = 0: ||m − y||",
                   "brier": "estimador U com as M amostras: 2·acerto − colisão (pares i ≠ j)",
                   "ruido": "torch.rand(P, M, 64) − 0.5 e eps ~ N(0, I) com gerador semeado em 1000*semente + doc",
                   "divisao_promocao": "a* escolhido nos documentos de índice par, avaliado nos ímpares"},
        "resumo": res, "por_posicao": linhas})
    print("salvo em", args.saida, f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
