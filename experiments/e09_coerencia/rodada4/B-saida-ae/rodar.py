"""r4_B-saida-ae (rodada 4, N0, CPU): tokens especiais na saída do AE e métrica euclidiana × geometria do decoder.

(a) taxa de ids ≥ 128000 em blocos amostrados pela cabeça do CALM-M (500 posições × 64), nos ids salvos da R2 e controles;
(b) ρ Spearman(‖Δμ‖, Hamming) em 20k pares estratificados do WikiText-103 train; distância à fronteira do decoder nas
direções da cabeça × aleatórias. Ver PLANO.md. Uso: python rodar.py --saida X.json [--rapido]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

AQUI = Path(__file__).resolve().parent
LACO = AQUI.parents[1]
EXP = LACO.parent
sys.path.insert(0, str(AQUI))
sys.path.insert(0, str(LACO / "rodada2" / "H-sonda-cabeca"))
from posicoes import posicoes_wikitext  # noqa: E402  (cópia de rodada3/C-calibracao-orcamento-M)

from calm_t6.brier import decodificar_argmax, estados_ocultos  # noqa: E402
from calm_t6.registro import metadados, salvar_json  # noqa: E402
from calm_t6.upstream import carregar_calm, carregar_tokenizer  # noqa: E402

FILA = EXP / "_spark" / "calm-fila"
PARQUET = (LACO / "rodada2/H-sonda-cabeca/_saida_dados/hf/datasets--EleutherAI--wikitext_document_level/snapshots/"
           "647234772b9554e208af6c826f23b99e3cac88c8/wikitext-103-raw-v1/wikitext-103-raw-v1-train.parquet")
ESP = 128000


def boot_ci(vals_por_grupo, fn, B=2000, semente=0):
    """vals_por_grupo: lista de arrays (um por grupo); fn(lista de grupos) -> escalar. Percentis 2,5/97,5."""
    rng = np.random.default_rng(semente)
    G = len(vals_por_grupo)
    est = [fn([vals_por_grupo[i] for i in rng.integers(0, G, G)]) for _ in range(B)]
    return [float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5))]


def spearman(x, y):
    from scipy.stats import spearmanr
    return float(spearmanr(x, y).correlation)


def categoria(t):
    return "bos" if t == 128000 else "eos" if t == 128001 else "pad" if t == 128256 else "reservado"


def taxa_ids_salvos(listas):
    """listas: [lista de ids da continuação]. -> blocos com especial, continuações com BOS após o 1º bloco, contagem por id."""
    nb = nesp = ncont = nbos = 0
    por_id = Counter()
    for ids in listas:
        ids = list(ids)
        ncont += 1
        nbos += int(128000 in ids[4:])
        for i in range(0, len(ids) - len(ids) % 4, 4):
            b = ids[i:i + 4]
            nb += 1
            e = [t for t in b if t >= ESP]
            nesp += int(bool(e))
            por_id.update(e)
    return {"blocos": nb, "blocos_com_especial": nesp, "frac_blocos": nesp / max(nb, 1), "continuacoes": ncont,
            "continuacoes_com_bos_apos_1o_bloco": nbos, "frac_continuacoes_bos": nbos / max(ncont, 1),
            "por_id": {str(k): v for k, v in por_id.most_common(20)}}


def ids_salvos():
    out = {}
    for esc in ("m", "l", "xl"):
        f = FILA / f"r2_G-busca-x-modelo-v2_{esc}.json"
        if f.exists():
            d = json.loads(f.read_text())
            ls = [t["continuacoes"][v]["tokens"] for t in d["textos"] for v in ("T1_s0", "T1_s1", "T1_s2")
                  if v in t["continuacoes"]]
            out[f"G-busca-v2_{esc}_T1"] = taxa_ids_salvos(ls)
    for nome in ("r2_D-penalidade-latente", "r2_G-ancora-pythia"):
        f = FILA / f"{nome}.json"
        if f.exists():
            d = json.loads(f.read_text())
            grupos = {}
            for g in d["geracoes"]:
                chave = str(g.get("condicao", "todas"))
                grupos.setdefault(chave, []).append(g["tokens"])
            out[nome] = {k: taxa_ids_salvos(v) for k, v in grupos.items()}
            out[nome]["_todas"] = taxa_ids_salvos([g["tokens"] for g in d["geracoes"]])
    return out


@torch.no_grad()
def amostrar_cabeca(cab, h, ruido):
    ne = cab.norm_noise(cab.noise_embd(ruido))
    hs = cab.norm_hidden(cab.hidden_embd(h)).unsqueeze(1).expand(-1, ruido.shape[1], -1)
    for bloco in cab.mlp_blocks:
        ne = bloco(ne, hs)
    return cab.final_layer(ne)


@torch.no_grad()
def logits_dec(ae, z):
    return ae.decoder(latent_states=z.unsqueeze(0))[0].reshape(z.shape[0], 4, -1)


@torch.no_grad()
def fronteira(ae, mu, alvo, dirs, tmax=40.0, grade=20, bis=8, pedaco=160):
    """mu (D,), alvo (4,), dirs (M, D) unitárias -> t* (M,), censurado (M,) bool. Bissecção vetorizada nas M direções."""
    ts = torch.linspace(tmax / grade, tmax, grade)
    M = dirs.shape[0]
    pts = (mu[None, None] + ts[None, :, None] * dirs[:, None]).reshape(-1, mu.shape[0])
    dec = decodificar_argmax(ae, pts, pedaco).reshape(M, grade, 4)
    muda = (dec != alvo[None, None]).any(-1)                                # (M, grade)
    cens = ~muda.any(1)
    i = muda.float().argmax(1)
    hi = ts[i].clone()
    lo = torch.where(i == 0, torch.zeros(M), ts[(i - 1).clamp(min=0)])
    for _ in range(bis):
        md = 0.5 * (lo + hi)
        d = decodificar_argmax(ae, mu[None] + md[:, None] * dirs, pedaco)
        troca = (d != alvo[None]).any(-1)
        hi = torch.where(troca, md, hi)
        lo = torch.where(troca, lo, md)
    tstar = torch.where(cens, torch.full((M,), tmax), hi)
    return tstar, cens


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--saida", required=True)
    ap.add_argument("--rapido", action="store_true")
    ap.add_argument("--posicoes", type=int, default=500)
    ap.add_argument("--amostras", type=int, default=64)
    ap.add_argument("--pares-por-h", type=int, default=5000)
    ap.add_argument("--docs-train", type=int, default=400)
    ap.add_argument("--pos-fronteira", type=int, default=60)
    ap.add_argument("--threads", type=int, default=10)
    args = ap.parse_args()
    if args.rapido:
        args.posicoes, args.pares_por_h, args.docs_train, args.pos_fronteira = 16, 200, 30, 4
    torch.set_num_threads(args.threads)
    t0 = time.time()
    log = lambda s: print(f"[{time.time() - t0:6.0f}s] {s}", flush=True)
    tok = carregar_tokenizer("m")
    modelo = carregar_calm("m", device="cpu")
    cab, ae = modelo.generative_head, modelo.ae_model
    W = ae.decoder.lm_head_weight.detach().float()
    log(f"CALM-M carregado; lm_head {tuple(W.shape)}")
    res = {}

    # ---------------- (a) normas das linhas
    nrm = W.norm(dim=1)
    med = float(nrm[:ESP].median())
    res["a3_normas"] = {"mediana_linhas_lt_128000": med, "bos_128000": float(nrm[128000]), "eos_128001": float(nrm[128001]),
                        "pad_128256": float(nrm[128256]), "pad_sobre_mediana": float(nrm[128256] / med),
                        "reservados_128002_128255_mediana": float(nrm[128002:128256].median()),
                        "reservados_sobre_mediana": float(nrm[128002:128256].median() / med),
                        "reservados_max": float(nrm[128002:128256].max()), "min_linhas_lt_128000": float(nrm[:ESP].min()),
                        "quantil_1pc_linhas_lt_128000": float(nrm[:ESP].quantile(0.01))}
    log(f"normas: {res['a3_normas']}")

    # ---------------- (a) amostras da cabeça nas posições
    itens = posicoes_wikitext(tok, por_doc=8)
    pos = [(it, j) for it in itens for j in it["posicoes"]][:args.posicoes]
    bos_tokens = sum(it["ids"].count(128000) for it in itens)
    tot_tokens = sum(len(it["ids"]) for it in itens)
    por_doc = {}
    for it, j in pos:
        por_doc.setdefault(it["doc"], (it, []))[1].append(j)
    linhas = []
    Z_guard = []          # (mu_verdadeiro, alvo, amostras) para a fronteira
    for d, (it, js) in por_doc.items():
        ids = torch.tensor([it["ids"]])
        h = estados_ocultos(modelo, ids)[0].float()
        hsel = h[[j - 1 for j in js]]
        y = torch.tensor(np.asarray(it["ids"]).reshape(-1, 4)[js])
        g = torch.Generator().manual_seed(4040 + d)
        ruido = torch.rand((len(js), args.amostras, cab.noise_size), generator=g) - 0.5
        X = amostrar_cabeca(cab, hsel, ruido).float()                                   # (P, N, D)
        lat = ae.encoder(input_ids=y.reshape(1, -1))[0].float()
        mu, log_std = torch.chunk(lat, 2, dim=-1)
        for i, j in enumerate(js):
            lg = logits_dec(ae, X[i])                                                    # (N, 4, V)
            T = lg.argmax(-1)
            top10 = lg.topk(10, dim=-1).indices
            pad_top10 = float((top10 == 128256).any(-1).any(-1).float().mean())
            rec = decodificar_argmax(ae, mu[i][None], 8)[0]
            esp = (T >= ESP)
            linhas.append({"doc": d, "j": j, "frac_blocos_especial": float(esp.any(-1).float().mean()),
                           "frac_tokens_especial": float(esp.float().mean()),
                           "ids_especiais": [int(t) for t in T[esp].tolist()],
                           "frac_pad_top10": pad_top10, "rec_mu_especial": int((rec >= ESP).any()),
                           "rec_mu_correto": int((rec == y[i]).all())})
            Z_guard.append((mu[i], y[i], X[i, :8], bool((rec == y[i]).all())))
        log(f"doc {d}: {len(js)} posições (total {len(linhas)})")
    fb = np.array([l["frac_blocos_especial"] for l in linhas])
    cont = Counter(t for l in linhas for t in l["ids_especiais"])
    res["a1_cabeca_M"] = {
        "posicoes": len(linhas), "amostras_por_posicao": args.amostras, "frac_blocos_com_especial": float(fb.mean()),
        "ic95_por_posicao": boot_ci([np.array([v]) for v in fb], lambda gs: float(np.mean(np.concatenate(gs)))),
        "posicoes_com_algum_especial": int((fb > 0).sum()),
        "por_categoria": dict(Counter(categoria(t) for t in cont.elements())), "por_id": {str(k): v for k, v in cont.most_common(20)},
        "frac_amostras_pad_no_top10": float(np.mean([l["frac_pad_top10"] for l in linhas])),
        "controle_encode_decode_mu_especial": int(sum(l["rec_mu_especial"] for l in linhas)),
        "controle_encode_decode_mu_correto": float(np.mean([l["rec_mu_correto"] for l in linhas])),
        "controle_bos_por_token_wikitext_teste": bos_tokens / tot_tokens,
        "previsao_a1_le_0_5pc": bool(fb.mean() <= 0.005)}
    log(f"a1: {res['a1_cabeca_M']['frac_blocos_com_especial']:.5f}")
    res["a1_a2_ids_salvos"] = ids_salvos()
    todas_frac = [v["frac_continuacoes_bos"] for k, v in res["a1_a2_ids_salvos"].items() if "frac_continuacoes_bos" in v]
    todas_frac += [v["_todas"]["frac_continuacoes_bos"] for v in res["a1_a2_ids_salvos"].values() if "_todas" in v]
    res["a2_max_frac_continuacoes_bos"] = float(max(todas_frac)) if todas_frac else None
    log(f"ids salvos: max frac continuações com BOS {res['a2_max_frac_continuacoes_bos']}")

    # ---------------- (b1, b2) pares estratificados por Hamming no train
    from dados import documentos_teste, hash_texto, ler_paginas
    paginas = ler_paginas(str(PARQUET))
    hteste = {hash_texto(t) for t in documentos_teste()}
    blocos, doc_de = [], []
    nd = 0
    for p in paginas:
        if nd >= args.docs_train:
            break
        if hash_texto(p) in hteste:
            continue
        ids = tok(p)["input_ids"][:1024]
        if len(ids) < 64:
            continue
        ids = ids[: len(ids) - len(ids) % 4]
        arr = np.asarray(ids).reshape(-1, 4)[1:]          # descarta o bloco com BOS
        blocos.append(arr)
        doc_de += [nd] * len(arr)
        nd += 1
    blocos = np.concatenate(blocos)
    doc_de = np.asarray(doc_de)
    log(f"train: {nd} documentos, {len(blocos)} blocos")
    rng = np.random.default_rng(777)
    A, Bp, Hs, Ds = [], [], [], []
    for hdist in (1, 2, 3, 4):
        for _ in range(args.pares_por_h):
            ia = int(rng.integers(len(blocos)))
            a = blocos[ia].copy()
            b = a.copy()
            for k in rng.choice(4, hdist, replace=False):
                while True:
                    t = blocos[int(rng.integers(len(blocos))), k]
                    if t != a[k]:
                        break
                b[k] = t
            A.append(a); Bp.append(b); Hs.append(hdist); Ds.append(doc_de[ia])
    A, Bp, Hs, Ds = map(np.asarray, (A, Bp, Hs, Ds))

    @torch.no_grad()
    def enc(x, pedaco=2048):
        mus, sig = [], []
        for i in range(0, len(x), pedaco):
            lat = ae.encoder(input_ids=torch.tensor(x[i:i + pedaco]).reshape(1, -1))[0].float()
            m, ls = torch.chunk(lat, 2, dim=-1)
            mus.append(m); sig.append(ls.exp())
        return torch.cat(mus), torch.cat(sig)

    muA, sA = enc(A)
    muB, sB = enc(Bp)
    dist = (muA - muB).norm(dim=1).numpy()
    sbar = (sA * sB).sqrt()
    dist_sig = (((muA - muB) / sbar) ** 2).mean(1).sqrt().numpy()
    E = ae.encoder.embed_tokens.weight.detach().float()
    demb = (E[torch.tensor(A)] - E[torch.tensor(Bp)]).reshape(len(A), -1).norm(dim=1).numpy()
    # decodificação de μ(b): o par continua decodificável?
    decB = decodificar_argmax(ae, muB, 500).numpy()
    hd_dec = (decB != A).sum(1)
    grupos = [np.where(Ds == d)[0] for d in np.unique(Ds)]

    def rho_de(idx_grupos, x):
        idx = np.concatenate(idx_grupos)
        return spearman(x[idx], Hs[idx])

    def razao_med(idx_grupos, x):
        idx = np.concatenate(idx_grupos)
        return float(np.median(x[idx][Hs[idx] == 1]) / np.median(x[idx][Hs[idx] == 4]))

    res["b_pares"] = {
        "n_pares": int(len(A)), "documentos": int(nd), "blocos_train": int(len(blocos)),
        "rho_spearman_dist_mu": spearman(dist, Hs), "ic95_doc": boot_ci(grupos, lambda gs: rho_de(gs, dist)),
        "rho_spearman_dist_sigma": spearman(dist_sig, Hs), "ic95_doc_sigma": boot_ci(grupos, lambda gs: rho_de(gs, dist_sig), B=1000),
        "rho_controle_emb_concat": spearman(demb, Hs),
        "mediana_dist_por_h": {int(h): float(np.median(dist[Hs == h])) for h in (1, 2, 3, 4)},
        "quantis_10_90_dist_por_h": {int(h): np.percentile(dist[Hs == h], [10, 90]).tolist() for h in (1, 2, 3, 4)},
        "mediana_dist_sigma_por_h": {int(h): float(np.median(dist_sig[Hs == h])) for h in (1, 2, 3, 4)},
        "mediana_emb_por_h": {int(h): float(np.median(demb[Hs == h])) for h in (1, 2, 3, 4)},
        "razao_mediana_h1_h4": razao_med(grupos, dist), "ic95_razao_h1_h4": boot_ci(grupos, lambda gs: razao_med(gs, dist)),
        "razao_mediana_h1_h4_sigma": razao_med(grupos, dist_sig),
        "razao_mediana_h1_h4_emb": razao_med(grupos, demb),
        "mu_b_decodifica_b_exato": float((decB == Bp).all(1).mean()),
        "mu_a_raio_medio_norma": float(muA.norm(dim=1).median()),
        "sigma_media": float(sA.mean()),
        "hamming_decod_mu_b_vs_a_por_h": {int(h): float(hd_dec[Hs == h].mean()) for h in (1, 2, 3, 4)}}
    rb = res["b_pares"]
    rb["previsao_b1_rho_lt_0_35"] = bool(rb["ic95_doc"][1] < 0.35)
    rb["previsao_b2_razao_ge_0_7"] = bool(rb["razao_mediana_h1_h4"] >= 0.7)
    rb["falsifica_b_rho_ge_0_6_e_razao_le_0_4"] = bool(rb["rho_spearman_dist_mu"] >= 0.6 and rb["razao_mediana_h1_h4"] <= 0.4)
    log(f"b pares: rho {rb['rho_spearman_dist_mu']:.3f} {rb['ic95_doc']} razão h1/h4 {rb['razao_mediana_h1_h4']:.3f}")

    # ---------------- (b3) fronteira do decoder
    gdir = torch.Generator().manual_seed(9090)
    ok = [z for z in Z_guard if z[3]]
    sel = ok[:: max(1, len(ok) // args.pos_fronteira)][:args.pos_fronteira]
    t_head, t_rand, c_head, c_rand, raio = [], [], [], [], []
    for mu, alvo, Xs, _ in sel:
        dv = Xs - Xs.mean(0, keepdim=True)
        raio.append(float(dv.norm(dim=1).median()))
        uh = dv / dv.norm(dim=1, keepdim=True)
        ur = torch.randn(uh.shape, generator=gdir)
        ur = ur / ur.norm(dim=1, keepdim=True)
        tt, cc = fronteira(ae, mu, alvo, torch.cat([uh, ur]))
        th, tr, ch, cr = tt[:8], tt[8:], cc[:8], cc[8:]
        t_head.append(th.numpy()); t_rand.append(tr.numpy()); c_head.append(ch.numpy()); c_rand.append(cr.numpy())
    t_head, t_rand = np.asarray(t_head), np.asarray(t_rand)

    def razao_front(gs):
        idx = np.concatenate(gs)
        return float(np.median(t_head[idx]) / np.median(t_rand[idx]))
    gpos = [np.array([i]) for i in range(len(sel))]
    res["b3_fronteira"] = {
        "posicoes": len(sel), "direcoes_por_tipo": 8, "tmax": 40.0,
        "mediana_t_cabeca": float(np.median(t_head)), "mediana_t_aleatoria": float(np.median(t_rand)),
        "razao_cabeca_sobre_aleatoria": razao_front(gpos), "ic95_pos": boot_ci(gpos, razao_front),
        "frac_censurado_cabeca": float(np.mean(c_head)), "frac_censurado_aleatoria": float(np.mean(c_rand)),
        "raio_mediano_nuvem_cabeca": float(np.median(raio)),
        "previsao_b3_lt_0_5": None}
    res["b3_fronteira"]["previsao_b3_lt_0_5"] = bool(res["b3_fronteira"]["ic95_pos"][1] < 0.5)
    log(f"b3: {res['b3_fronteira']}")

    vered = {
        "a": ("bug_candidato_N1_R5" if (res["a1_cabeca_M"]["frac_blocos_com_especial"] > 0.005
                                         or (res["a2_max_frac_continuacoes_bos"] or 0) >= 0.05) else "nula_mantida"),
        "b": ("falsificada" if rb["falsifica_b_rho_ge_0_6_e_razao_le_0_4"] else
              "condicao_brinquedo_R5" if rb["previsao_b1_rho_lt_0_35"] else "intermediario")}
    res["veredito_mecanico"] = vered
    print(json.dumps(vered), flush=True)
    salvar_json(Path(args.saida), {
        "meta": metadados("r4 B-saida-ae: tokens especiais na saída do AE e métrica z × decoder (CALM-M, CPU)",
                          dispositivo="cpu", segundos_total=time.time() - t0, threads=args.threads),
        "config": {**vars(args), "ruido_cabeca": "torch.rand − 0,5, gerador CPU semente 4040 + doc", "posicoes": "posicoes_wikitext(por_doc=8)",
                   "pares": "a real (train, grade 4, sem o bloco do BOS); b = a com h posições trocadas por token de outro bloco real na mesma posição; semente 777",
                   "fronteira": "grade 20 passos em (0, 40] + bissecção 8; dirs cabeça = (z_i − z̄)/‖·‖ de 8 amostras; aleatórias N(0,I) semente 9090",
                   "parquet": str(PARQUET)},
        "resultados": res, "por_posicao": linhas})
    log(f"salvo em {args.saida}")


if __name__ == "__main__":
    main()
