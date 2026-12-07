"""r5_B-cabeca-vs-decoder (N1, 3050): separar cabeça × decoder nas 60 posições abertas (CALM-M fp32, depois Pythia-1b).

Braços (blocos decodificados por argmax e pontuados pela Pythia-1b): (a) dec(m_cab); (b) μ_true + ruído isotrópico de
norma 9,2; (b2) μ_true + N(0, tr Σ_cab/D · I); (c) amostras da cabeça (as 64 do r4_C); (d) μ_true + σ_true⊙ε;
(e) μ_true + (x_i − m_cab); (f, condicional) desconvolução; (f_iso) régua isotrópica. Decomposição do raio,
fronteira a partir de μ_true e de m_cab, reprojeção, cobertura n=128 e Δrep4 do braço (f). Ver PLANO.md.
Uso: $PY rodada5/r5_B-cabeca-vs-decoder/rodar.py --saida X.json [--rapido]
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
from scipy.stats import spearmanr  # noqa: E402

import comum as C  # noqa: E402

RAIO_B = 9.2
N_MOM = 2000
GATE_F = 0.7
PARQUET = (C.LACO / "rodada2/H-sonda-cabeca/_saida_dados/hf/datasets--EleutherAI--wikitext_document_level/snapshots/"
           "647234772b9554e208af6c826f23b99e3cac88c8/wikitext-103-raw-v1/wikitext-103-raw-v1-train.parquet")


def sigma2_medio_train(tl, ae, dev, n_docs=400, por_doc=5):
    """σ̄²_post,d: média sobre 2.000 blocos do WikiText-103 train (mesmos do r5_C-alvo-modo-treino)."""
    from dados import documentos_teste, hash_texto, ler_paginas
    paginas = ler_paginas(str(PARQUET))
    hteste = {hash_texto(t) for t in documentos_teste()}
    rng = np.random.default_rng(2026)
    X, nd = [], 0
    for p in paginas:
        if nd >= n_docs:
            break
        if hash_texto(p) in hteste:
            continue
        ids = tl(p)["input_ids"][:1024]
        if len(ids) < 64:
            continue
        ids = ids[: len(ids) - len(ids) % 4]
        arr = np.asarray(ids).reshape(-1, 4)[1:]
        X.append(arr[np.sort(rng.choice(len(arr), size=min(por_doc, len(arr)), replace=False))])
        nd += 1
    _, ls = C.codificar(ae, np.concatenate(X), dev)
    return (2 * ls).exp().mean(0), int(sum(len(x) for x in X))


@torch.no_grad()
def fronteira(ae, mu, alvo, dirs, tmax=40.0, grade=20, bis=8):
    """Cópia do r4_B-saida-ae (bissecção vetorizada). -> t* (M,), censurado (M,)."""
    dev = mu.device
    ts = torch.linspace(tmax / grade, tmax, grade, device=dev)
    M = dirs.shape[0]
    pts = (mu[None, None] + ts[None, :, None] * dirs[:, None]).reshape(-1, mu.shape[0])
    dec = C.decodificar(ae, pts).reshape(M, grade, 4)
    muda = (dec != alvo[None, None]).any(-1)
    cens = ~muda.any(1)
    i = muda.float().argmax(1)
    hi = ts[i].clone()
    lo = torch.where(i == 0, torch.zeros(M, device=dev), ts[(i - 1).clamp(min=0)])
    for _ in range(bis):
        md = 0.5 * (lo + hi)
        d = C.decodificar(ae, mu[None] + md[:, None] * dirs)
        troca = (d != alvo[None]).any(-1)
        hi = torch.where(troca, md, hi)
        lo = torch.where(troca, lo, md)
    return torch.where(cens, torch.full((M,), tmax, device=dev), hi).cpu().numpy(), cens.cpu().numpy()


def desconv(X, m, var, s2):
    fat = torch.sqrt(torch.clamp(1 - s2 / var.clamp(min=1e-12), min=0))
    return m + (X - m) * fat, float(fat.mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--saida", required=True)
    ap.add_argument("--rapido", action="store_true", help="6 posições, cobertura em 20, geração 2×4 blocos, B=200")
    ap.add_argument("--B", type=int, default=5000)
    ap.add_argument("--prompts", type=int, default=32)
    ap.add_argument("--blocos-geracao", type=int, default=16)
    args = ap.parse_args()
    if args.rapido:
        args.B, args.prompts, args.blocos_geracao = 200, 2, 4
    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    log = lambda s: print(f"[{time.time() - t0:6.0f}s] {s}", flush=True)
    from calm_t6.registro import metadados, salvar_json
    from calm_t6.upstream import carregar_calm, carregar_tokenizer, revisao_checkpoint
    tl = carregar_tokenizer("m")
    sel, pos500, h_pos, conf60 = C.posicoes_60(tl)
    if args.rapido:
        sel = sel[:6]
    modelo = carregar_calm("m", device=dev)
    cab, ae = modelo.generative_head, modelo.ae_model
    D = modelo.config.latent_size
    docs_ids = {p["doc"]: p["ids_doc"] for p in pos500}
    H = C.h_por_doc(modelo, docs_ids, dev)
    s2bar, n_s2 = sigma2_medio_train(tl, ae, dev)
    log(f"CALM-M + h de {len(H)} docs; σ̄² de {n_s2} blocos train (média {float(s2bar.mean()):.4f})")

    X64 = C.amostras_r4(cab, H, sel, dev)
    r4m = C.blocos_r4_m()
    ident, ident_pos = None, None
    if r4m is not None:
        ident_pos = [float((C.decodificar(ae, X64[(p["doc"], p["j"])]).cpu().numpy() == np.array(r4m[(p["doc"], p["j"])])).all(1).mean())
                     for p in sel]
        ident = float(np.mean(ident_pos))
    log(f"amostras r4 reproduzidas: fração de blocos idênticos ao JSON da Spark = {ident}")

    gb = torch.Generator(device=dev).manual_seed(5151)
    stats, bracos_por_pos = [], []
    for p in sel:
        d, j = p["doc"], p["j"]
        y = torch.tensor(p["y"], device=dev)
        mu, ls = C.codificar(ae, y[None], dev)
        mu, sg = mu[0], ls[0].exp()
        X = X64[(d, j)]
        g = torch.Generator(device=dev).manual_seed(70000 + 1000 * d + j)
        Xm = C.amostrar_cabeca(cab, H[d][[j - 1]], torch.rand((1, N_MOM, cab.noise_size), generator=g, device=dev) - 0.5)[0]
        m = Xm.mean(0)
        Xc = Xm - m
        cov = Xc.T @ Xc / N_MOM
        var = cov.diagonal()
        trS = float(var.sum())
        pr = float(trS ** 2 / (cov ** 2).sum())
        vies2 = float(((m - mu) ** 2).sum())
        e_dist2 = float(((Xm - mu) ** 2).sum(1).mean())
        trP = float((sg ** 2).sum())
        rho = float(spearmanr(var.cpu().numpy(), (sg ** 2).cpu().numpy()).correlation)
        # controle interno: μ + σ ε
        Yc = mu + sg * torch.randn((N_MOM, D), generator=gb, device=dev)
        mc = Yc.mean(0)
        vc = ((Yc - mc) ** 2).sum(1).mean()
        ctrl = {"vies_frac": float(((mc - mu) ** 2).sum() / ((Yc - mu) ** 2).sum(1).mean()), "razao_tr": float(vc / trP)}
        # braços
        u = torch.randn((64, D), generator=gb, device=dev)
        b = mu + RAIO_B * u / u.norm(dim=1, keepdim=True)
        b2 = mu + torch.randn((64, D), generator=gb, device=dev) * (trS / D) ** 0.5
        dd = mu + sg * torch.randn((64, D), generator=gb, device=dev)
        e = mu + (X - m)
        f, fat_med = desconv(X, m, var, s2bar)
        f_iso = m + (X - m) * fat_med
        Z = {"a": m[None], "b": b, "b2": b2, "c": X, "d": dd, "e": e, "f": f, "f_iso": f_iso}
        blocos = {k: C.decodificar(ae, z).cpu().numpy() for k, z in Z.items()}
        blocos["verdadeiro"] = np.array([p["y"]])
        # reprojeção das amostras da cabeça
        mu_rep, _ = C.codificar(ae, torch.as_tensor(blocos["c"], device=dev), dev)
        reproj = (X - mu_rep).norm(dim=1).cpu().numpy()
        # fronteira a partir de μ_true e de m_cab (8 direções da cabeça + 8 aleatórias)
        dh = (X[:8] - m); dh = dh / dh.norm(dim=1, keepdim=True)
        dr = torch.randn((8, D), generator=gb, device=dev); dr = dr / dr.norm(dim=1, keepdim=True)
        dirs = torch.cat([dh, dr])
        t_mu, c_mu = fronteira(ae, mu, C.decodificar(ae, mu[None])[0], dirs)
        t_m, c_m = fronteira(ae, m, torch.as_tensor(blocos["a"][0], device=dev), dirs)
        y_np = np.array(p["y"])
        stats.append({"doc": d, "j": j, "trS_cab": trS, "trS_post": trP, "razao_tr": trS / trP, "vies2": vies2, "e_dist2": e_dist2,
                      "vies_frac": vies2 / e_dist2, "pr": pr, "spearman_var_sigma2": rho, "controle": ctrl,
                      "raio_med_x_m": float((X - m).norm(dim=1).median()), "raio_med_x_mu": float((X - mu).norm(dim=1).median()),
                      "fat_desconv_medio": fat_med,
                      "fronteira_mu_cabeca": float(np.median(t_mu[:8])), "fronteira_mu_aleat": float(np.median(t_mu[8:])),
                      "fronteira_m_cabeca": float(np.median(t_m[:8])), "fronteira_m_aleat": float(np.median(t_m[8:])),
                      "censura_mu": float(c_mu.mean()), "censura_m": float(c_m.mean()),
                      "dec_mu_correto": bool((C.decodificar(ae, mu[None])[0].cpu().numpy() == y_np).all()),
                      "dec_m_correto": bool((blocos["a"][0] == y_np).all()),
                      "exato": {k: float((v == y_np[None]).all(1).mean()) for k, v in blocos.items() if k != "verdadeiro"},
                      "reproj": reproj.tolist()})
        bracos_por_pos.append(blocos)
    rz = np.array([s["razao_tr"] for s in stats])
    roda_f = bool(np.median(rz) >= GATE_F)
    log(f"decomposição: mediana tr Σ_cab/tr Σ_post = {np.median(rz):.2f} → braço (f) {'roda' if roda_f else 'NÃO roda'}")

    # cobertura n=128 nas 500 posições (oficial × f × f_iso)
    cob = None
    if roda_f:
        pc = pos500[:20] if args.rapido else pos500
        cob = []
        for p in pc:
            d, j = p["doc"], p["j"]
            g = torch.Generator(device=dev).manual_seed(90000 + 1000 * d + j)
            Xm = C.amostrar_cabeca(cab, H[d][[j - 1]], torch.rand((1, N_MOM + 128, cab.noise_size), generator=g, device=dev) - 0.5)[0]
            Xmom, X128 = Xm[:N_MOM], Xm[N_MOM:]
            m, var = Xmom.mean(0), Xmom.var(0, unbiased=False)
            f, fm = desconv(X128, m, var, s2bar)
            y = np.array(p["y"])
            hit = {k: bool((C.decodificar(ae, z).cpu().numpy() == y[None]).all(1).any())
                   for k, z in (("oficial", X128), ("f", f), ("f_iso", m + (X128 - m) * fm))}
            cob.append({"doc": d, "j": j, "estrato": p["estrato"], **hit})
        log(f"cobertura n=128 em {len(cob)} posições: " + json.dumps({k: float(np.mean([c[k] for c in cob])) for k in ("oficial", "f", "f_iso")}))

    # geração curta: oficial × f (mesmo ruído), Δrep4
    ger = None
    if roda_f:
        ger = []
        for d in sorted(docs_ids)[:args.prompts]:
            pr_ids = docs_ids[d][:64]
            conts = {}
            for braco in ("oficial", "f"):
                ids = list(pr_ids)
                g = torch.Generator(device=dev).manual_seed(123000 + d)
                for _ in range(args.blocos_geracao):
                    h = C.h_por_doc(modelo, {0: ids + [0, 0, 0, 0]}, dev)[0][-1:]
                    rz_ = torch.rand((1, N_MOM + 1, cab.noise_size), generator=g, device=dev) - 0.5
                    Xs = C.amostrar_cabeca(cab, h, rz_)[0]
                    x = Xs[-1:]
                    if braco == "f":
                        m, var = Xs[:N_MOM].mean(0), Xs[:N_MOM].var(0, unbiased=False)
                        x, _ = desconv(x, m, var, s2bar)
                    ids += C.decodificar(ae, x)[0].tolist()
                conts[braco] = tl.decode(ids[64:], skip_special_tokens=True)
            ger.append({"doc": d, "oficial": conts["oficial"], "f": conts["f"],
                        "rep4_oficial": C.rep4(conts["oficial"]), "rep4_f": C.rep4(conts["f"])})
        log(f"geração: rep4 oficial {np.mean([g['rep4_oficial'] for g in ger]):.3f}, f {np.mean([g['rep4_f'] for g in ger]):.3f}")
    t_calm = time.time() - t0
    pico_calm = round(torch.cuda.max_memory_allocated() / 1e9, 2) if dev == "cuda" else None
    del modelo, cab, ae, H, X64
    if dev == "cuda":
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()

    # Pythia-1b
    sc = C.Pontuador(dev)
    lex = C.lexico()
    nomes = ["verdadeiro", "a", "b", "b2", "c", "d", "e"] + (["f", "f_iso"] if roda_f else [])
    pontos, guard = [], {k: {"ntok": [], "oov": 0, "pal": 0, "invalidos": 0, "total": 0} for k in nomes}
    for p, bl, s in zip(sel, bracos_por_pos, stats):
        r = sc.pontuar(tl, p["ctx"], {k: bl[k] for k in nomes})
        med = {}
        for k in nomes:
            lp = [x for x in r[k]["lp"] if x is not None]
            med[k] = float(np.median(lp)) if len(lp) >= (1 if k in ("a", "verdadeiro") else 8) else np.nan
            guard[k]["ntok"] += [x for x in r[k]["ntok"] if x is not None]
            guard[k]["invalidos"] += sum(x is None for x in r[k]["lp"]); guard[k]["total"] += len(r[k]["lp"])
            pal = [w for t in r[k]["txt"] if t is not None for w in C.palavras_completas(p["ctx"], t)]
            guard[k]["pal"] += len(pal); guard[k]["oov"] += sum(w.lower() not in lex for w in pal)
        lpc = np.array([np.nan if x is None else x for x in r["c"]["lp"]], float)
        ok = np.isfinite(lpc)
        rho_rep = float(spearmanr(np.array(s["reproj"])[ok], lpc[ok]).correlation) if ok.sum() >= 8 else np.nan
        pontos.append({"doc": p["doc"], "j": p["j"], "med": med, "rho_reproj": rho_rep, "lp_c": lpc.tolist()})
    t_pont = time.time() - t0 - t_calm
    pico_py = round(torch.cuda.max_memory_allocated() / 1e9, 2) if dev == "cuda" else None
    val = sc.val
    del sc

    docs = [p["doc"] for p in pontos]
    media, razao, mediana = C.boot_docs(docs, B=args.B)
    M = {k: np.array([p["med"][k] for p in pontos]) for k in nomes}
    an = {"mediana_por_braco": {k: float(np.nanmedian(M[k])) for k in nomes}}
    for a, b in (("e", "c"), ("d", "verdadeiro"), ("b", "c"), ("b2", "c"), ("a", "c"), ("c", "verdadeiro"), ("e", "verdadeiro"),
                 ("e", "b2"), ("b", "b2"),  # revisor: forma × isotrópico no mesmo raio (secundário, fora do veredito)
                 ("f", "c"), ("f", "f_iso"), ("f_iso", "c")):
        if a in M and b in M:
            an[f"{a}-{b}"] = media(M[a] - M[b])
    S = stats
    arr = lambda k: np.array([s[k] for s in S])
    rad = {"razao_tr_mediana": mediana(arr("razao_tr")), "razao_tr_somas": razao(arr("trS_cab"), arr("trS_post")),
           "vies_frac_mediana": mediana(arr("vies_frac")), "vies_frac_somas": razao(arr("vies2"), arr("e_dist2")),
           "spearman_var_sigma2_media": media(arr("spearman_var_sigma2")), "pr_mediana": float(np.median(arr("pr"))),
           "trS_cab_mediana": float(np.median(arr("trS_cab"))), "trS_post_mediana": float(np.median(arr("trS_post"))),
           "e_dist2_mediana": float(np.median(arr("e_dist2"))),
           "controle_vies_frac_mediana": float(np.median([s["controle"]["vies_frac"] for s in S])),
           "controle_razao_tr_mediana": float(np.median([s["controle"]["razao_tr"] for s in S])),
           "raio_med_x_m": float(np.median(arr("raio_med_x_m"))), "raio_med_x_mu": float(np.median(arr("raio_med_x_mu"))),
           "fronteira": {k: float(np.median(arr(k))) for k in ("fronteira_mu_cabeca", "fronteira_mu_aleat", "fronteira_m_cabeca",
                                                                 "fronteira_m_aleat", "censura_mu", "censura_m")},
           "frac_dec_mu_true_correto": float(np.mean(arr("dec_mu_correto"))), "frac_dec_m_cab_correto": float(np.mean(arr("dec_m_correto"))),
           "exato_por_braco": {k: float(np.mean([s["exato"][k] for s in S])) for k in S[0]["exato"]},
           "fat_desconv_medio_mediana": float(np.median(arr("fat_desconv_medio")))}
    reproj = {"spearman_intra_posicao_media": media([p["rho_reproj"] for p in pontos])}
    allr = np.concatenate([np.array(s["reproj"]) for s in S]); alll = np.concatenate([np.array(p["lp_c"]) for p in pontos])
    ok = np.isfinite(alll)
    reproj["spearman_agrupado"] = float(spearmanr(allr[ok], alll[ok]).correlation)
    gq = {k: {"tokens_por_bloco": float(np.mean(v["ntok"])) if v["ntok"] else None, "frac_oov": v["oov"] / max(v["pal"], 1),
              "frac_invalidos_especiais_ou_vazios": v["invalidos"] / max(v["total"], 1)} for k, v in guard.items()}

    # vereditos registrados
    ec, bc, dv = an["e-c"], an["b-c"], an["d-verdadeiro"]
    pont_ok = rad["exato_por_braco"]["d"] >= 0.95
    if ec["ponto"] >= 10 and ec["ic95"][0] > 0:
        v_ab = "localizacao"
    elif ec["ponto"] <= 3 and abs(bc["ponto"]) <= 5:
        v_ab = "dispersao_decoder"
    elif ec["ponto"] <= 3 and bc["ponto"] > 5 and bc["ic95"][0] > 0:
        v_ab = "forma"
    else:
        v_ab = "intermediario"
    vered = {"a_e": v_ab, "pontuador_confirmado_d_exato_ge_0_95": bool(pont_ok),
             "d_a_1_nat_do_verdadeiro": bool(abs(dv["ponto"]) <= 1),
             "localizacao_falsificada_e_c_le_3": bool(ec["ponto"] <= 3),
             "b_a_5_nats_de_c": bool(abs(bc["ponto"]) <= 5),
             "raio_razao_em_0_7_1_4": bool(0.7 <= rad["razao_tr_mediana"]["ponto"] <= 1.4),
             "dispersao_excessiva_razao_ge_2_ic_gt_1_4": bool(rad["razao_tr_mediana"]["ponto"] >= 2 and rad["razao_tr_mediana"]["ic95"][0] > 1.4),
             "spearman_var_ge_0_5": bool(rad["spearman_var_sigma2_media"]["ponto"] >= 0.5),
             "vies_ge_50pc": bool(rad["vies_frac_mediana"]["ponto"] >= 0.5),
             "pr_le_64": bool(rad["pr_mediana"] <= 64),
             "reprojecao_rho_lt_0_ic": bool(reproj["spearman_intra_posicao_media"]["ic95"][1] < 0),
             "roda_f": roda_f}
    if roda_f:
        fc, ff = an["f-c"], an["f-f_iso"]
        co = {k: float(np.mean([c[k] for c in cob])) for k in ("oficial", "f", "f_iso")}
        drep = float(np.mean([g["rep4_f"] - g["rep4_oficial"] for g in ger]))
        vered.update({"f_ganho_ge_3_ic_gt_0": bool(fc["ponto"] >= 3 and fc["ic95"][0] > 0),
                      "f_supera_iso_ic_gt_0": bool(ff["ic95"][0] > 0),
                      "f_cobertura_razao": co["f"] / max(co["oficial"], 1e-12), "f_cobertura_ge_0_8": bool(co["f"] >= 0.8 * co["oficial"]),
                      "f_delta_rep4": drep, "f_delta_rep4_le_0_05": bool(drep <= 0.05),
                      "f_falsifica_ganho_lt_1_ou_igual_iso": bool(fc["ponto"] < 1 or ff["ic95"][0] <= 0 <= ff["ic95"][1])})
        vered["f_candidata_N2_R6"] = bool(vered["f_ganho_ge_3_ic_gt_0"] and vered["f_supera_iso_ic_gt_0"]
                                          and vered["f_cobertura_ge_0_8"] and vered["f_delta_rep4_le_0_05"])
    print(json.dumps({"vered": vered, "dif": {k: v for k, v in an.items() if "-" in k}, "mediana": an["mediana_por_braco"]},
                     ensure_ascii=False, default=str), flush=True)
    print(json.dumps(rad, default=str), flush=True)
    salvar_json(Path(args.saida), {
        "meta": metadados("r5 B-cabeca-vs-decoder: braços (a)–(f) nas 60 posições abertas (CALM-M fp32 + Pythia-1b)",
                          dispositivo=dev, segundos_total=time.time() - t0, segundos_calm=t_calm, segundos_pontuacao=t_pont,
                          pico_memoria_gpu_gb_calm=pico_calm, pico_memoria_gpu_gb_pythia=pico_py,
                          revisao_hf={"m": revisao_checkpoint("m"), "autoencoder": revisao_checkpoint("autoencoder")}),
        "config": {**vars(args), "precisao": "fp32 (CALM-M) / fp16 (Pythia-1b)", "sha256_posicoes": h_pos, "posicoes_60_conferidas": conf60,
                   "raio_b": RAIO_B, "n_momentos": N_MOM, "gate_f": GATE_F, "sigma2_bar_blocos_train": n_s2,
                   "ruidos": "c: r4 (cuda 7000+doc); momentos: cuda 70000+1000·doc+j; b,b2,d,controle,dirs: cuda 5151; "
                             "cobertura: cuda 90000+1000·doc+j; geração: cuda 123000+doc"},
        "guardas": {"amostras_r4_identicas_frac": ident, "amostras_r4_identicas_por_posicao": ident_pos, "validacao_passo_neox": val, "por_braco": gq},
        "analise": an, "raio": rad, "reprojecao": reproj, "veredito": vered,
        "cobertura_128": ({"por_estrato": {e: {k: float(np.mean([c[k] for c in cob if c["estrato"] == e])) for k in ("oficial", "f", "f_iso")}
                                           for e in ("aberta", "intermediaria", "topo") if any(c["estrato"] == e for c in cob)},
                           "todas": {k: float(np.mean([c[k] for c in cob])) for k in ("oficial", "f", "f_iso")}, "n": len(cob)} if cob else None),
        "geracao": ger,
        "por_posicao": [{**{k: v for k, v in s.items() if k != "reproj"}, "med": {k: (None if not np.isfinite(x) else x) for k, x in p["med"].items()},
                         "rho_reproj": p["rho_reproj"]} for s, p in zip(stats, pontos)],
        "textos_exemplo": [{"doc": p["doc"], "j": p["j"], "ctx_cauda": p["ctx"][-100:],
                            **{k: [tl.decode([int(t) for t in b], clean_up_tokenization_spaces=False) for b in bl[k][:4]] for k in nomes}}
                           for p, bl in list(zip(sel, bracos_por_pos))[::6]]})
    log(f"salvo em {args.saida}")


if __name__ == "__main__":
    main()
