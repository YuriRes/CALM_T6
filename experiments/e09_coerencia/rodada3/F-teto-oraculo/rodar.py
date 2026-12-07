"""r3_F-teto-oraculo (rodada 3, N1): quanto da variância de z é incerteza intrínseca do texto?

Posições de AVALIAÇÃO do H-sonda (WikiText-103 train, divisão por documento com semente 0: 160 documentos, 512 tokens
Llama com BOS); `--por-doc` posições por documento (permutação fixa, semente = índice do documento).
Etapa 1 (GPU, RTX 3050): Pythia-410m amostra 64 continuações de 8 tokens a partir do texto do prefixo, em duas
variantes com o mesmo prefill: T = 1 puro e top-p 0,9 (decodificação com prefixo compartilhado, amostrador_lm.py,
validada contra o forward HF: max |Δlogit| 0,0024 em fp32). Cada continuação é retokenizada em 4 tokens Llama
(amostrador_lm.py); fração válida é guarda (≥ 90%).
Etapa 2 (CPU): encoder do autoencoder (idêntico ao embutido, r3_B) → μ de cada continuação válida; média m̂ por
posição; R²_oráculo = 1 − Σ‖m̂ − μ_verdadeiro‖² / Σ‖μ_verdadeiro − μ̄_treino‖² (SST como no H-sonda: média de μ nos
3150 documentos de treino), com e sem correção do ruído de MC (− tr Var̂/n_válidas). Na MESMA amostra de posições, a
cabeça oficial do CALM-M (CPU, fp32, 64 amostras, mesma correção) dá o R² de referência; os valores do H-sonda no
conjunto todo (oficial 0,110, ridge 0,118, MLP 0,142) entram como referência externa.
Também: E[tr Var(μ|c)] / Var(μ) (fração intrínseca) e, nas posições abertas (p̂ do bloco verdadeiro no oráculo < 0,5),
Σ tr Var_oráculo / Σ SSE_oficial (quanto do erro da média da oficial a incerteza intrínseca explicaria).
Uso: $PY rodada3/F-teto-oraculo/rodar.py --saida X.json [--rapido] [--por-doc 3] [--parquet P]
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

import dados  # noqa: E402
from amostrador_lm import AmostradorLM, preparar_cauda, retokenizar  # noqa: E402

K = 4
PARQUET_PADRAO = (AQUI.parents[1] / "rodada2/H-sonda-cabeca/_saida_dados/hf/datasets--EleutherAI--wikitext_document_level/"
                  "snapshots/647234772b9554e208af6c826f23b99e3cac88c8/wikitext-103-raw-v1/wikitext-103-raw-v1-train.parquet")
VARIANTES = {"t1": None, "topp09": 0.9}
REF_HSONDA = {"oficial": 0.1095982465293529, "ridge": 0.11803683139456933, "mlp": 0.1418840946251515,
              "oficial_corrigida_mc_aprox": "≈ +0,016 (validação da R2)"}


@torch.no_grad()
def encoder_mu_logstd(ae, blocos: torch.Tensor, pedaco: int = 8192):
    mus, lss = [], []
    for i in range(0, blocos.shape[0], pedaco):
        lat = ae.encoder(input_ids=blocos[i:i + pedaco].reshape(1, -1))[0].float()
        mu, ls = torch.chunk(lat, 2, dim=-1)
        mus.append(mu)
        lss.append(ls)
    return torch.cat(mus), torch.cat(lss)


class Boot:
    def __init__(self, docs, n, semente=0):
        self.u, self.inv = np.unique(docs, return_inverse=True)
        rng = np.random.default_rng(semente)
        self.W = np.zeros((n, len(self.u)))
        for r in range(n):
            np.add.at(self.W[r], rng.integers(0, len(self.u), len(self.u)), 1)

    def s(self, v):
        return self.W @ np.bincount(self.inv, weights=v, minlength=len(self.u))

    def r2(self, sse, sst):
        e = 1 - self.s(sse) / self.s(sst)
        return {"r2": float(1 - sse.sum() / sst.sum()), "ic95": [float(np.percentile(e, 2.5)), float(np.percentile(e, 97.5))]}

    def razao(self, a, b):
        e = self.s(a) / self.s(b)
        return {"razao": float(a.sum() / b.sum()), "ic95": [float(np.percentile(e, 2.5)), float(np.percentile(e, 97.5))]}

    def dif_r2(self, sse_a, sse_b, sst):
        e = (self.s(sse_b) - self.s(sse_a)) / self.s(sst)
        return {"dif": float((sse_b.sum() - sse_a.sum()) / sst.sum()), "ic95": [float(np.percentile(e, 2.5)), float(np.percentile(e, 97.5))]}


CACHE_MU_BAR = AQUI / "_cache_mu_bar_treino.pt"


def calcular_mu_bar(ae, tl, paginas, treino, max_tokens, D, rapido):
    """revisor r3: μ̄ do treino (blocos 1..127 dos docs de treino do H-sonda), com cache em disco (só fora do --rapido)
    para tirar ~10 min de CPU do item da fila 3050 (timeout 40 min). O cache guarda a lista de docs e é conferido."""
    if not rapido and CACHE_MU_BAR.exists():
        c = torch.load(CACHE_MU_BAR)
        if c["treino"] == list(map(int, treino)) and c["max_tokens"] == max_tokens:
            return c["mu_bar"], True
    soma, cnt = torch.zeros(D, dtype=torch.float64), 0
    lote = []
    for d in treino:
        ids = tl(paginas[d][:12000])["input_ids"][:max_tokens]
        if len(ids) < max_tokens:
            continue
        lote.append(torch.tensor(ids).reshape(-1, K)[1:])
        if len(lote) == 64:
            m, _ = encoder_mu_logstd(ae, torch.cat(lote))
            soma += m.double().sum(0); cnt += m.shape[0]; lote = []
    if lote:
        m, _ = encoder_mu_logstd(ae, torch.cat(lote))
        soma += m.double().sum(0); cnt += m.shape[0]
    mu_bar = (soma / cnt).float()
    if not rapido:
        torch.save({"mu_bar": mu_bar, "treino": list(map(int, treino)), "max_tokens": max_tokens, "n_blocos": cnt}, CACHE_MU_BAR)
    return mu_bar, False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--saida", required=True)
    ap.add_argument("--rapido", action="store_true", help="4 docs, 2 posições, 16 continuações, 40 docs de treino p/ μ̄")
    ap.add_argument("--parquet", default=str(PARQUET_PADRAO))
    ap.add_argument("--por-doc", type=int, default=3)
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--g", type=int, default=8)
    ap.add_argument("--ctx-max", type=int, default=1024, help="tokens Pythia de contexto (512 tokens Llama ≈ 600 Pythia: sem corte)")
    ap.add_argument("--pedaco", type=int, default=128, help="linhas por lote (as duas variantes juntas)")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--amostras-oficial", type=int, default=64)
    ap.add_argument("--n-bootstrap", type=int, default=5000)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--sem-oficial", action="store_true")
    ap.add_argument("--so-mu-bar", action="store_true", help="revisor r3: só calcula e guarda o μ̄ do treino (CPU) e sai")
    args = ap.parse_args()
    if args.rapido:
        args.por_doc, args.n, args.n_bootstrap = 2, 16, 200
    torch.set_num_threads(args.threads)
    t0 = time.time()
    tempos = {}
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    from calm_t6.registro import metadados, salvar_json
    from calm_t6.upstream import carregar_autoencoder, carregar_tokenizer, revisao_checkpoint
    tl = carregar_tokenizer("m")
    paginas = dados.ler_paginas(args.parquet)
    teste = dados.documentos_teste()
    div = dados.dividir(paginas, teste, 160, 150, 3150, semente=0)       # = H-sonda
    aval = div["aval"][:4] if args.rapido else div["aval"]
    treino = div["treino"][:40] if args.rapido else div["treino"]
    if args.so_mu_bar:                                   # revisor r3
        ae = carregar_autoencoder(device="cpu")
        mb, cache = calcular_mu_bar(ae, tl, paginas, treino, args.max_tokens, encoder_mu_logstd(ae, torch.tensor([[1, 2, 3, 4]]))[0].shape[1], args.rapido)
        print("mu_bar", tuple(mb.shape), "cache" if cache else "calculado", CACHE_MU_BAR, f"({time.time() - t0:.0f}s)")
        return

    # ---------------- posições (mesmo recorte do extrair_docs do H-sonda: página[:12000], 512 tokens, j = 1..127)
    pos = []
    for d in aval:
        ids = tl(paginas[d][:12000])["input_ids"][:args.max_tokens]
        if len(ids) < args.max_tokens:
            continue
        nb = len(ids) // K
        perm = np.random.default_rng(d).permutation(np.arange(1, nb))
        dec = lambda k, ids=ids: tl.decode(ids[:k], skip_special_tokens=True, clean_up_tokenization_spaces=False)
        for j in sorted(int(x) for x in perm[:args.por_doc]):
            cauda, ids_cauda = preparar_cauda(tl, ids[:K * j], dec)
            pos.append({"doc": int(d), "j": j, "ids": ids, "ctx": dec(K * j), "cauda": cauda, "ids_cauda": ids_cauda,
                        "bloco": tuple(ids[K * j:K * j + K])})
    print(f"{len(pos)} posições em {len(set(p['doc'] for p in pos))} docs; sem cauda: {sum(p['cauda'] is None for p in pos)} "
          f"({time.time() - t0:.0f}s)", flush=True)

    # ---------------- etapa 1: oráculo Pythia-410m (GPU)
    t1 = time.time()
    lm = AmostradorLM("EleutherAI/pythia-410m", dev)
    g = torch.Generator(device=dev).manual_seed(31337)
    blocos_or = {v: [] for v in VARIANTES}
    for i, p in enumerate(pos):
        if p["cauda"] is None:
            for v in VARIANTES:
                blocos_or[v].append([])
            continue
        conts = lm.amostrar(p["ctx"], args.n, args.g, args.ctx_max, args.pedaco, g, variantes=tuple(VARIANTES.values()))
        for v, tp in VARIANTES.items():
            blocos_or[v].append([b for b in retokenizar(tl, p["cauda"], p["ids_cauda"], conts[tp]) if b is not None])
        if i % 100 == 0:
            print(f"oráculo {i}/{len(pos)} ({time.time() - t0:.0f}s)", flush=True)
    pico_gpu = round(torch.cuda.max_memory_allocated() / 1e9, 2) if dev == "cuda" else None
    del lm
    if dev == "cuda":
        torch.cuda.empty_cache()
    tempos["oraculo_gpu"] = time.time() - t1

    # ---------------- etapa 2: CPU (encoder, μ̄ do treino, cabeça oficial)
    t2 = time.time()
    cpu = "cpu"
    ae = carregar_autoencoder(device=cpu)
    mu_v, ls_v = encoder_mu_logstd(ae, torch.tensor([p["bloco"] for p in pos]))
    # μ̄ do treino como no H-sonda (todos os blocos 1..127 dos 3150 docs de treino)
    mu_bar, tempos["mu_bar_do_cache"] = calcular_mu_bar(ae, tl, paginas, treino, args.max_tokens, mu_v.shape[1], args.rapido)
    tempos["mu_bar_treino"] = time.time() - t2
    sst = ((mu_v - mu_bar) ** 2).sum(-1).double().numpy()
    por_var = {}
    for v in VARIANTES:
        sse, sse_c, trvar, nval, phat = [], [], [], [], []
        for i, p in enumerate(pos):
            bl = blocos_or[v][i]
            nval.append(len(bl))
            phat.append(float(np.mean([b == p["bloco"] for b in bl])) if bl else np.nan)
            if len(bl) < 2:
                sse.append(np.nan); sse_c.append(np.nan); trvar.append(np.nan)
                continue
            mu_o, _ = encoder_mu_logstd(ae, torch.tensor(bl))
            mh = mu_o.mean(0)
            tv = float(mu_o.var(0, unbiased=True).sum())
            e = float(((mh - mu_v[i]) ** 2).sum())
            sse.append(e); sse_c.append(e - tv / len(bl)); trvar.append(tv)
        por_var[v] = {"sse": np.asarray(sse), "sse_c": np.asarray(sse_c), "trvar": np.asarray(trvar),
                      "n_validas": np.asarray(nval), "p_hat": np.asarray(phat)}
    tempos["encoder_oraculo"] = time.time() - t2 - tempos["mu_bar_treino"]

    of = None
    if not args.sem_oficial:
        t3 = time.time()
        from calm_t6.brier import estados_ocultos
        from calm_t6.upstream import carregar_calm
        modelo = carregar_calm("m", device=cpu)
        cab = modelo.generative_head
        D = mu_v.shape[1]
        of_sse, of_sse_c, of_tr = np.zeros(len(pos)), np.zeros(len(pos)), np.zeros(len(pos))
        por_doc_idx = {}
        for i, p in enumerate(pos):
            por_doc_idx.setdefault(p["doc"], []).append(i)
        with torch.no_grad():
            for d, idxs in por_doc_idx.items():
                ids = torch.tensor([pos[idxs[0]]["ids"]])
                h = estados_ocultos(modelo, ids)[0]
                gq = torch.Generator().manual_seed(1000 + d)
                for i in idxs:
                    j = pos[i]["j"]
                    ruido = torch.rand((1, args.amostras_oficial, cab.noise_size), generator=gq) - 0.5
                    ne = cab.norm_noise(cab.noise_embd(ruido))
                    hs = cab.norm_hidden(cab.hidden_embd(h[j - 1][None])).unsqueeze(1).expand(-1, args.amostras_oficial, -1)
                    for b in cab.mlp_blocks:
                        ne = b(ne, hs)
                    X = cab.final_layer(ne)[0].float()
                    m = X.mean(0)
                    tv = float(X.var(0, unbiased=True).sum())
                    e = float(((m - mu_v[i]) ** 2).sum())
                    of_sse[i], of_sse_c[i], of_tr[i] = e, e - tv / args.amostras_oficial, tv
        of = {"sse": of_sse, "sse_c": of_sse_c, "trvar": of_tr}
        del modelo
        tempos["oficial_cpu"] = time.time() - t3

    # ---------------- análise
    docs = np.asarray([p["doc"] for p in pos])
    res = {"posicoes": len(pos), "documentos": int(len(np.unique(docs))), "referencia_hsonda_conjunto_todo": REF_HSONDA}
    for v, r in por_var.items():
        ok = ~np.isnan(r["sse"])
        bs = Boot(docs[ok], args.n_bootstrap)
        frac_val = float(r["n_validas"].sum() / (args.n * len(pos)))
        aberta = ok & (np.nan_to_num(r["p_hat"], nan=0.0) < 0.5)
        d = {"frac_validas": frac_val, "guarda_validas_ge_0_9": bool(frac_val >= 0.9), "posicoes_usadas": int(ok.sum()),
             "r2_oraculo_bruto": bs.r2(r["sse"][ok], sst[ok]),
             "r2_oraculo_corrigido_mc": bs.r2(r["sse_c"][ok], sst[ok]),
             "fracao_intrinseca_E_trVar_sobre_Var": bs.razao(r["trvar"][ok], sst[ok]),
             "posicoes_abertas_p_hat_lt_0_5": int(aberta.sum()),
             "mediana_p_hat": float(np.nanmedian(r["p_hat"]))}
        if of is not None:
            d["r2_oficial_mesmas_posicoes_bruto"] = bs.r2(of["sse"][ok], sst[ok])
            d["r2_oficial_mesmas_posicoes_corrigido_mc"] = bs.r2(of["sse_c"][ok], sst[ok])
            d["r2_oraculo_menos_oficial_corrigidos"] = bs.dif_r2(r["sse_c"][ok], of["sse_c"][ok], sst[ok])
            ba = Boot(docs[aberta], args.n_bootstrap)
            d["abertas_trVar_oraculo_sobre_sse_oficial_corrigido"] = ba.razao(r["trvar"][aberta], of["sse_c"][aberta])
        r2c = d["r2_oraculo_corrigido_mc"]
        d["leitura"] = ("teto_intrinseco" if r2c["ic95"][1] <= 0.15 else
                        "h_ou_objetivo_desperdicam" if (r2c["r2"] >= 0.25 and r2c["ic95"][0] > 0.15) else "intermediario")
        if not d["guarda_validas_ge_0_9"]:
            d["leitura"] += " (GUARDA FALHOU: <90% válidas)"
        res[v] = d
    tempos["total"] = time.time() - t0
    res["tempos_s"] = tempos
    print(json.dumps(res, indent=1, ensure_ascii=False), flush=True)
    linhas = []
    for i, p in enumerate(pos):
        l = {"doc": p["doc"], "j": p["j"], "sst": float(sst[i]), "tr_sigma_post": float(torch.exp(2 * ls_v[i]).sum())}
        for v, r in por_var.items():
            l[v] = {k: (None if np.isnan(r[k][i]) else float(r[k][i])) for k in ("sse", "sse_c", "trvar", "p_hat")} | {"n_validas": int(r["n_validas"][i])}
        if of is not None:
            l["oficial"] = {k: float(of[k][i]) for k in of}
        linhas.append(l)
    salvar_json(Path(args.saida), {
        "meta": metadados("r3 F-teto-oraculo: R² do oráculo Pythia-410m (média de μ de 64 continuações) contra o μ verdadeiro",
                          revisao_hf={"modelo_m": revisao_checkpoint("m"), "autoencoder": revisao_checkpoint("autoencoder")},
                          dispositivo=f"{dev} (oráculo) + cpu (encoder, oficial)", segundos_total=tempos["total"],
                          pico_memoria_gpu_gb=pico_gpu),
        "config": {**vars(args), "variantes": VARIANTES, "posicoes": "aval do H-sonda (dados.dividir semente 0), página[:12000], "
                   "512 tokens com BOS, permutação semente = índice do documento, primeiras --por-doc",
                   "sst": "‖μ − μ̄_treino‖², μ̄ sobre os blocos 1..127 dos docs de treino do H-sonda",
                   "correcao_mc": "SSE − tr Var̂ / n (Var̂ não viesada das amostras da posição)",
                   "aberta": "p̂ do bloco verdadeiro entre as continuações válidas do oráculo < 0,5"},
        "divisao": {"aval": aval, "n_treino_mu_bar": len(treino)}, "resumo": res, "por_posicao": linhas})
    print("salvo em", args.saida, f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
