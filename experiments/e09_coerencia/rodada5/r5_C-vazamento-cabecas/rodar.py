"""r5_C-vazamento-cabecas — vazamento reverso (60 posições abertas) e cobertura n=128 (610 holdout) das cabeças (b), (c) da R4
contra a cabeça oficial do CALM-M. Ver PLANO.md (registrado antes da fila).

Etapa 1 (CALM-M fp32): amostras dos 3 braços com ruído idêntico → blocos (vazamento) e acertos/c4/ES (cobertura).
Etapa 2 (Pythia-1b fp16): pontuação reversa dos blocos, igual à R4 (pontuar.pontuar_blocos).
Uso (de experimentos/_laco): $PY rodada5/r5_C-vazamento-cabecas/rodar.py --saida X.json [--modelo m] [--rapido] [--n-cob 512]
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import sys
import time
from pathlib import Path

AQUI = Path(__file__).resolve().parent
EXP = AQUI.parents[2]
os.environ.setdefault("HF_HOME", str(AQUI.parents[3] / "_dados" / "hf"))
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
sys.path.insert(0, str(AQUI))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.special import gammaln  # noqa: E402

PT = {"b": (EXP / "_spark/calm-fila/r4_C-subtreino-cabeca-M_cabeca_final.pt",
            "24e58c20013cb9c1f3c16a9a712599d4bd06553b027e32458c25191dfa982e52"),
      "c": (EXP / "_spark/calm-fila/r4_F-dominio-continuacao_cabeca_final.pt",
            "439722c59e03234b6879f7bb0ad91232643c37f6aafdbdd1804ed563893808dc")}
R4_CALM = EXP / "_spark/calm-fila/r4_C-vazamento-reverso_calm.json"
R4_VAZ = AQUI.parents[1] / "fila3050/saidas/r4_C-vazamento-reverso.json"
BRACOS = ("oficial", "b", "c")


def sha256_arquivo(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for bl in iter(lambda: f.read(1 << 20), b""):
            h.update(bl)
    return h.hexdigest()


def hash_estado(m):
    h = hashlib.sha1()
    for k, v in sorted(m.state_dict().items()):
        h.update(k.encode())
        h.update(v.detach().float().cpu().numpy().tobytes())
    return h.hexdigest()


@torch.no_grad()
def amostrar_cabeca(cabeca, h, ruido, pedaco=8):
    """Igual a MLPGenerator.sample, com ruído dado (cópia do r4). h (P, H), ruido (P, N, r) -> (P, N, D)."""
    saidas = []
    for i in range(0, h.shape[0], pedaco):
        ne = cabeca.norm_noise(cabeca.noise_embd(ruido[i:i + pedaco]))
        hs = cabeca.norm_hidden(cabeca.hidden_embd(h[i:i + pedaco])).unsqueeze(1).expand(-1, ruido.shape[1], -1)
        for bloco in cabeca.mlp_blocks:
            ne = bloco(ne, hs)
        saidas.append(cabeca.final_layer(ne))
    return torch.cat(saidas)


@torch.no_grad()
def encoder_mu_logstd(ae, blocos):
    lat = ae.encoder(input_ids=blocos.reshape(1, -1))[0].float()
    mu, ls = torch.chunk(lat, 2, dim=-1)
    return mu, ls


def colisao_linhas(t):
    n = t.shape[0]
    _, cont = torch.unique(t, dim=0, return_counts=True)
    cont = cont.double()
    return float((cont * (cont - 1)).sum() / (n * (n - 1)))


def p_cobre(K, n, N):
    K = np.asarray(K, dtype=np.float64)
    ok = (N - K) >= n
    lz = np.where(ok, gammaln(N - K + 1) - gammaln(np.maximum(N - K - n + 1, 1)) - gammaln(N + 1) + gammaln(N - n + 1), -np.inf)
    return np.where(K <= 0, 0.0, 1.0 - np.exp(lz))


class Boot:
    def __init__(self, docs, B, semente=0):
        docs = np.asarray(docs)
        self.n = len(docs)
        ud = np.unique(docs)
        idx = {d: np.where(docs == d)[0] for d in ud}
        rng = np.random.default_rng(semente)
        self.W = np.zeros((B, self.n))
        for b in range(B):
            for d, c in zip(*np.unique(rng.choice(ud, len(ud)), return_counts=True)):
                self.W[b, idx[d]] = c

    def media(self, v):
        v = np.asarray(v, float)
        ok = np.isfinite(v)
        vv = np.where(ok, v, 0.0)
        reps = (self.W * vv * ok).sum(1) / np.maximum((self.W * ok).sum(1), 1e-12)
        return {"ponto": float(vv[ok].mean()) if ok.any() else None, "n": int(ok.sum()),
                "ic95": [float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5))]}

    def razao(self, num, den):
        num, den = np.asarray(num, float), np.asarray(den, float)
        rn, rd = self.W @ num, self.W @ den
        reps = np.where(rd > 0, rn / np.where(rd > 0, rd, 1), np.nan)
        reps = reps[np.isfinite(reps)]
        return {"ponto": float(num.sum() / den.sum()) if den.sum() > 0 else None,
                "ic95": [float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5))] if len(reps) else [None, None]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--saida", required=True)
    ap.add_argument("--modelo", default="m", choices=["m"], help="as cabeças (b, c) são do CALM-M")
    ap.add_argument("--n-vaz", type=int, default=64)
    ap.add_argument("--n-cob", type=int, default=512)
    ap.add_argument("--n-alvos-es", type=int, default=64)
    ap.add_argument("--pedaco-dec", type=int, default=128)
    ap.add_argument("--B", type=int, default=5000)
    ap.add_argument("--rapido", action="store_true", help="5 posições de vazamento, 2 docs de cobertura, N=128, B=200")
    args = ap.parse_args()
    if args.rapido:
        args.n_cob, args.B = 128, 200
    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    from calm_t6.brier import decodificar_argmax, estados_ocultos
    from calm_t6.registro import metadados, salvar_json
    from calm_t6.upstream import carregar_calm, carregar_tokenizer, revisao_checkpoint
    import posicoes_c
    import posicoes_holdout
    from amostrador_lm import AmostradorLM
    from pontuar import pontuar_blocos, palavras_completas, PALAVRA, PONTUADOR, MIN_VALIDAS

    # ------------------------------------------------------------------ guardas de entrada
    pesos = {}
    for k, (p, esperado) in PT.items():
        s = sha256_arquivo(p)
        pesos[k] = {"arquivo": str(p.relative_to(EXP)), "sha256": s, "sha256_registrado": esperado, "confere": s == esperado}
        if s != esperado:
            raise SystemExit(f"sha256 do .pt ({k}) não confere: {s}")
    tl = carregar_tokenizer("m")
    itens_c, h_c = posicoes_c.carregar_conferido(tl)
    V60 = json.loads((AQUI / "posicoes_vaz60.json").read_text())
    if hashlib.sha256(json.dumps(V60["doc_j"], separators=(",", ":")).encode()).hexdigest() != V60["sha256"]:
        raise SystemExit("posicoes_vaz60.json corrompido")
    sel = [tuple(x) for x in V60["doc_j"]]
    if args.rapido:
        sel = sel[:5]
    sel_set = set(sel)
    itens_h, h_h = posicoes_holdout.carregar_conferido(tl)
    itens_h = [it for it in itens_h if it["posicoes"]]
    if args.rapido:
        itens_h = itens_h[:2]

    # ------------------------------------------------------------------ etapa 1: CALM-M
    t1 = time.time()
    modelo = carregar_calm(args.modelo, device=dev)
    ae = modelo.ae_model
    D = modelo.config.latent_size
    cabs = {"oficial": modelo.generative_head}
    hashes = {"oficial": hash_estado(modelo.generative_head)}
    for k in ("b", "c"):
        ck = torch.load(PT[k][0], map_location="cpu")
        c = copy.deepcopy(modelo.generative_head)
        c.load_state_dict(ck["estado"])
        c.eval()
        cabs[k] = c
        hashes[k] = hash_estado(c)
        pesos[k]["passos"] = ck.get("passos")
    for k in ("b", "c"):
        pesos[k]["difere_da_oficial"] = hashes[k] != hashes["oficial"]
        pesos[k]["passos_2000"] = pesos[k]["passos"] == 2000
    noise = modelo.generative_head.noise_size
    t_carga = time.time() - t1
    print(f"CALM-M carregado ({t_carga:.0f}s); hashes {hashes}", flush=True)

    # vazamento: blocos dos 3 braços
    vaz = {}
    t2 = time.time()
    for it in itens_c:
        js = it["posicoes"]
        rows = [r for r, j in enumerate(js) if (it["doc"], j) in sel_set]
        if not rows:
            continue
        ids = torch.tensor([it["ids"]], device=dev)
        h = estados_ocultos(modelo, ids)[0].float()
        g = torch.Generator(device=dev).manual_seed(7000 + it["doc"])
        ruido = torch.rand((len(js), args.n_vaz, noise), generator=g, device=dev) - 0.5
        hsel = h[[js[r] - 1 for r in rows]]
        for b in BRACOS:
            X = amostrar_cabeca(cabs[b], hsel, ruido[rows]).float()
            T = decodificar_argmax(ae, X.reshape(-1, D), args.pedaco_dec).reshape(len(rows), args.n_vaz, 4).cpu().tolist()
            for r, t in zip(rows, T):
                vaz.setdefault((it["doc"], js[r]), {"doc": it["doc"], "j": js[r], "ids": it["ids"]})[b] = t
    t_vaz = time.time() - t2
    print(f"vazamento: {len(vaz)} posições ({t_vaz:.0f}s)", flush=True)

    # cobertura + ES
    cob = []
    t3 = time.time()
    N = args.n_cob
    for it in itens_h:
        js = it["posicoes"]
        P = len(js)
        ids = torch.tensor([it["ids"]], device=dev)
        h = estados_ocultos(modelo, ids)[0].float()
        hsel = h[[j - 1 for j in js]]
        y = torch.tensor(np.asarray(it["ids"]).reshape(-1, 4)[js], device=dev)
        mu, ls = encoder_mu_logstd(ae, y)
        g = torch.Generator(device=dev).manual_seed(it["doc"])
        ruido = torch.rand((P, N, noise), generator=g, device=dev) - 0.5
        ge = torch.Generator(device=dev).manual_seed(900000 + it["doc"])
        alvos = mu[:, None] + torch.exp(ls)[:, None] * torch.randn((P, args.n_alvos_es, D), generator=ge, device=dev)
        linhas = [{"doc": it["doc"], "j": j} for j in js]
        for b in BRACOS:
            X = amostrar_cabeca(cabs[b], hsel, ruido).float()
            T = decodificar_argmax(ae, X.reshape(-1, D), args.pedaco_dec).reshape(P, N, 4)
            dxy = torch.cdist(X, alvos).mean((1, 2))
            dxx = torch.cdist(X, X).sum((1, 2)) / (N * (N - 1))
            es = (dxy - 0.5 * dxx).tolist()
            for i in range(P):
                t = T[i]
                ac = t == y[i][None]
                linhas[i][b] = {"K": int(ac.all(-1).sum()), "acc_tok_k": [float(v) for v in ac.float().mean(0)],
                                "c4": colisao_linhas(t), "distintos": int(torch.unique(t, dim=0).shape[0]), "es": es[i]}
        cob += linhas
    t_cob = time.time() - t3
    print(f"cobertura: {len(cob)} posições, N={N} ({t_cob:.0f}s)", flush=True)
    pico_calm = round(torch.cuda.max_memory_allocated() / 1e9, 2) if dev == "cuda" else None
    del modelo, cabs, ae
    if dev == "cuda":
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------ etapa 2: Pythia-1b
    t4 = time.time()
    sc = AmostradorLM(PONTUADOR, dev)
    val = sc.validar_neox("The quick brown fox jumps over the lazy dog. It was", [257, 1077, 285, 13])
    lex = set()
    try:
        lex |= {w.strip().lower() for w in open("/usr/share/dict/american-english", encoding="utf-8", errors="ignore")}
    except OSError:
        pass
    from calm_t6.paths import WIKITEXT_TESTE
    for l in WIKITEXT_TESTE.read_text(encoding="utf-8").splitlines():
        lex |= {w.lower() for w in PALAVRA.findall(json.loads(l)["text"])}
    pos = []
    for key in sel:
        if key not in vaz:
            continue
        p = vaz[key]
        ids = p["ids"]
        j = p["j"]
        ctx = tl.decode(ids[:4 * j], skip_special_tokens=True, clean_up_tokenization_spaces=False)
        p["verdadeiro"] = [list(ids[4 * j:4 * j + 4])]
        txt = {}
        for b in BRACOS + ("verdadeiro",):
            lst = []
            for bl in p[b]:
                if any(t >= 128000 for t in bl):
                    lst.append(None)
                    continue
                s = tl.decode(bl, clean_up_tokenization_spaces=False)
                lst.append(s if s.strip() else None)
            txt[b] = lst
        uniq = list(dict.fromkeys(s for b in txt for s in txt[b] if s is not None))
        lps, toks = pontuar_blocos(sc, ctx, uniq) if uniq else ([], [])
        mp = dict(zip(uniq, lps))
        mt = dict(zip(uniq, [len(t) for t in toks]))
        r = {"doc": p["doc"], "j": j}
        for b in BRACOS + ("verdadeiro",):
            v = [s for s in txt[b] if s is not None]
            lp = np.array([mp[s] for s in v])
            nt = np.array([mt[s] for s in v])
            pal = [w for s in v for w in palavras_completas(ctx, s)]
            minimo = 1 if b == "verdadeiro" else MIN_VALIDAS
            r[b] = {"n_validas": len(v), "especiais_ou_vazios": sum(s is None for s in txt[b]),
                    "med": float(np.median(lp)) if len(lp) >= minimo else None,
                    "med_por_token": float(np.median(lp / np.maximum(nt, 1))) if len(lp) >= minimo else None,
                    "tokens_por_bloco": float(nt.mean()) if len(nt) else None,
                    "oov": int(sum(w.lower() not in lex for w in pal)), "palavras": len(pal),
                    "distintos": len(set(v)) / max(len(v), 1)}
        r["exemplos"] = {b: txt[b][:5] for b in BRACOS}
        r["blocos"] = {b: p[b] for b in BRACOS}
        pos.append(r)
    t_pont = time.time() - t4
    print(f"pontuação Pythia-1b: {len(pos)} posições ({t_pont:.0f}s); passo NeoX max|Δlogit| {val:.4f}", flush=True)
    del sc

    # ------------------------------------------------------------------ análise
    docs_v = np.array([r["doc"] for r in pos])
    bv = Boot(docs_v, args.B)
    gm = lambda b, k="med": np.array([np.nan if r[b][k] is None else r[b][k] for r in pos])
    an_v = {"n_posicoes": len(pos), "n_documentos": int(len(np.unique(docs_v))),
            "mediana_logp_por_braco": {b: float(np.nanmedian(gm(b))) for b in BRACOS + ("verdadeiro",)}}
    for a, b in (("b", "oficial"), ("c", "oficial"), ("c", "b"), ("oficial", "verdadeiro")):
        d = gm(a) - gm(b)
        dt = gm(a, "med_por_token") - gm(b, "med_por_token")
        an_v[f"{a}-{b}"] = {"media": bv.media(d), "mediana_das_dif": float(np.nanmedian(d)),
                            "frac_posicoes_melhor": float(np.nanmean(d > 0)), "por_token": bv.media(dt)}
    tpb = {b: float(np.nanmean(gm(b, "tokens_por_bloco"))) for b in BRACOS}
    oov = {b: (np.array([r[b]["oov"] for r in pos], float), np.array([r[b]["palavras"] for r in pos], float)) for b in BRACOS}
    frac_oov = {b: float(oov[b][0].sum() / max(oov[b][1].sum(), 1)) for b in BRACOS}
    an_v["guardas"] = {"tokens_por_bloco": tpb, "frac_oov": frac_oov,
                       "razao_oov_sobre_oficial": {b: (frac_oov[b] / frac_oov["oficial"] if frac_oov["oficial"] > 0 else None)
                                                   for b in ("b", "c")},
                       "distintos": {b: float(np.mean([r[b]["distintos"] for r in pos])) for b in BRACOS},
                       "especiais_ou_vazios": {b: int(sum(r[b]["especiais_ou_vazios"] for r in pos)) for b in BRACOS},
                       "delta_tokens_bloco_max": float(max(abs(tpb["b"] - tpb["oficial"]), abs(tpb["c"] - tpb["oficial"])))}
    # reprodução da R4
    repro = {}
    try:
        C4 = json.load(open(R4_CALM))
        r4m = {(l["doc"], l["j"]): l["blocos"] for l in C4["resultado"]["m"]}
        iguais = [np.mean([list(a) == list(b) for a, b in zip(r["blocos"]["oficial"], r4m[(r["doc"], r["j"])])]) for r in pos]
        repro["frac_blocos_identicos_oficial_vs_r4_m"] = float(np.mean(iguais))
        VZ = {(l["doc"], l["j"]): l for l in json.load(open(R4_VAZ))["por_posicao"]}
        a = gm("oficial")
        b = np.array([np.nan if VZ[(r["doc"], r["j"])]["med_m"] is None else VZ[(r["doc"], r["j"])]["med_m"] for r in pos])
        ok = np.isfinite(a) & np.isfinite(b)
        repro["pearson_med_oficial_vs_r4_med_m"] = float(np.corrcoef(a[ok], b[ok])[0, 1]) if ok.sum() > 2 else None
        repro["delta_medio_oficial_menos_r4_med_m"] = float(np.mean(a[ok] - b[ok]))
    except Exception as e:  # noqa: BLE001
        repro["erro"] = repr(e)
    an_v["reproducao_r4"] = repro

    docs_c = np.array([r["doc"] for r in cob])
    bc = Boot(docs_c, args.B)
    K = {b: np.array([r[b]["K"] for r in cob]) for b in BRACOS}
    an_c = {"n_posicoes": len(cob), "n_documentos": int(len(np.unique(docs_c))), "N": N}
    for n in (8, 64, 128):
        cv = {b: p_cobre(K[b], n, N) for b in BRACOS}
        an_c[f"cobertura_n{n}"] = {"media_por_braco": {b: float(cv[b].mean()) for b in BRACOS},
                                   "b/oficial": bc.razao(cv["b"], cv["oficial"]), "c/oficial": bc.razao(cv["c"], cv["oficial"]),
                                   "c/b": bc.razao(cv["c"], cv["b"])}
    acc = {b: K[b] / N for b in BRACOS}
    es = {b: np.array([r[b]["es"] for r in cob]) for b in BRACOS}
    c4 = {b: np.array([r[b]["c4"] for r in cob]) for b in BRACOS}
    dist = {b: np.array([r[b]["distintos"] for r in cob], float) for b in BRACOS}
    for b in ("b", "c"):
        an_c[f"{b}/oficial"] = {"acc_bloco": bc.razao(acc[b], acc["oficial"]), "es": bc.razao(es[b], es["oficial"]),
                                "c4": bc.razao(c4[b], c4["oficial"]), "distintos": bc.razao(dist[b], dist["oficial"]),
                                "delta_es": bc.media(es[b] - es["oficial"])}
    an_c["por_braco"] = {b: {"acc_bloco": float(acc[b].mean()), "es": float(es[b].mean()), "c4": float(c4[b].mean()),
                             "frac_K_zero": float((K[b] == 0).mean()), "distintos": float(dist[b].mean())} for b in BRACOS}

    # veredito registrado
    dvb, dvc = an_v["b-oficial"]["media"], an_v["c-oficial"]["media"]
    cb128, cc128 = an_c["cobertura_n128"]["b/oficial"], an_c["cobertura_n128"]["c/oficial"]
    contem0 = lambda x: x["ic95"][0] <= 0 <= x["ic95"][1]
    contem1 = lambda x: x["ic95"][0] is not None and x["ic95"][0] <= 1 <= x["ic95"][1]
    v = {"prev_vaz_b_ic_contem_0_e_abs_lt_1": bool(contem0(dvb) and abs(dvb["ponto"]) < 1),
         "prev_vaz_c_ic_contem_0_e_abs_lt_1": bool(contem0(dvc) and abs(dvc["ponto"]) < 1),
         "prev_cob128_b_ic_contem_1": bool(contem1(cb128)), "prev_cob128_c_ic_contem_1": bool(contem1(cc128)),
         "b_melhora_ge_2_nats_ic_gt_0": bool(dvb["ponto"] >= 2 and dvb["ic95"][0] > 0),
         "acc_bloco_b_ic_gt_1": bool(an_c["b/oficial"]["acc_bloco"]["ic95"][0] > 1)}
    if v["b_melhora_ge_2_nats_ic_gt_0"]:
        v["leitura"] = "dominio_move_plausibilidade (N3-s volta à pauta como 'domínio')"
    elif contem0(dvb):
        v["leitura"] = "acc_bloco_nao_e_metrica_de_sucesso_N3" if v["acc_bloco_b_ic_gt_1"] else "vazamento_nulo (acc_bloco b também sem IC>1 aqui)"
    else:
        v["leitura"] = "intermediario (IC exclui 0, |Δ|<2: registrar tamanho)"
    salvar_json(Path(args.saida), {
        "meta": metadados("r5 C-vazamento-cabecas: vazamento reverso e cobertura das cabeças (b), (c) da R4 vs oficial (CALM-M)",
                          dispositivo=dev, segundos_total=time.time() - t0,
                          segundos={"carga_calm": t_carga, "vazamento_calm": t_vaz, "cobertura_calm": t_cob, "pontuacao": t_pont},
                          revisao_hf={"modelo": revisao_checkpoint("m"), "autoencoder": revisao_checkpoint("autoencoder")},
                          pico_memoria_gpu_gb_calm=pico_calm,
                          pico_memoria_gpu_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2) if dev == "cuda" else None),
        "config": {**vars(args), "sha256_posicoes_c": h_c, "sha256_posicoes_vaz60": V60["sha256"], "sha256_posicoes_holdout": h_h,
                   "precisao_calm": "fp32 sem autocast", "pontuador": PONTUADOR, "min_validas": MIN_VALIDAS,
                   "ruido_vazamento": "gerador cuda 7000+doc: rand(P_doc_500,64,64)−0,5, linhas das 60 posições (como a R4)",
                   "ruido_cobertura": "gerador cuda doc: rand(P,N,64)−0,5; comum aos 3 braços",
                   "alvos_es": "gerador cuda 900000+doc: μ+σ·randn(P,64,D); ES = E‖X−y‖ − ½E‖X−X′‖",
                   "cobertura": "1 − C(N−K,n)/C(N,n); razão de somas, bootstrap por documento"},
        "guardas": {"pesos": pesos, "hash_state_dict_sha1": hashes, "validacao_passo_neox_max_dlogit": val},
        "vazamento": an_v, "cobertura": an_c, "veredito": v,
        "por_posicao_vazamento": [{k: r[k] for k in r if k != "blocos"} | {"blocos": r["blocos"]} for r in pos],
        "por_posicao_cobertura": cob})
    print(json.dumps({"veredito": v, "b-oficial": an_v["b-oficial"]["media"], "c-oficial": an_v["c-oficial"]["media"],
                      "cob128": {"b": cb128, "c": cc128}, "acc_b": an_c["b/oficial"]["acc_bloco"], "repro": repro},
                     ensure_ascii=False, indent=1))
    print("salvo em", args.saida, f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
