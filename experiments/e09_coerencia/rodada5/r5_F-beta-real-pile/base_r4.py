"""Rodada 4 — continuação da cabeça OFICIAL do CALM-M com ES puro (backbone congelado).

Dois modos (o mesmo arquivo é copiado nas duas pastas):
  --modo subtreino  (r4_C-subtreino-cabeca-M): paridade (3 checagens) → braço (a) oficial, braço lr=0 (200 passos),
                    braço (b) continuado em WikiText-103 train, avaliado a 2k e 8k passos nas 1959 posições do
                    C-calibração (WikiText-103 teste, posicoes_wikitext(por_doc=32)).
  --modo dominio    (r4_F-dominio-continuacao): braço (c) continuado em pile-uncopyrighted (shard partial-train/0000
                    do conversor parquet do HF; o CALM foi treinado nos shards 02–29, então é Pile não visto pela
                    cabeça) com os MESMOS passos, lote, lr, semente e número de vetores do braço (b); avalia (c) no
                    WikiText teste (pareado com (a) e (b) do JSON do item C, mesmo ruído) e (a), (b), (c) num holdout
                    do Pile (500 posições).

Avaliação (fp32, sem autocast, regra do C-bf16): por posição, N amostras da cabeça com ruído fixo por (semente, doc, j)
e 100 alvos μ+σε fixos → ES (E‖X−y‖ − ½E‖X−X′‖, menor é melhor), R² da média, decodificação argmax de todas as N
amostras → acc_bloco, acc_tok, colisão conjunta C4, colisões marginais c_k, C4 do braço embaralhado (colunas
permutadas entre amostras), blocos distintos, fração no bloco-moda e Brier-k (estimador U) para o BrierLM aproximado.
Treino: perda oficial −score (β=1, 8 amostras, 100 alvos ruidosos), reimplementada e checada contra o forward oficial;
AdamW β(0,9; 0,95), wd 0,1, clip 1, aquecimento linear e lr constante (como o treino oficial), autocast bf16 (como o
treino oficial, --bf16) só no treino.
Uso: python3 rodar.py --saida X.json [--modo subtreino|dominio] [--rapido] [--parquet-wikitext P] ...
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import dados  # noqa: E402
from posicoes import posicoes_wikitext  # noqa: E402

from calm_t6.brier import decodificar_argmax, estados_ocultos  # noqa: E402
from calm_t6.registro import metadados, salvar_json  # noqa: E402
from calm_t6.upstream import carregar_calm, carregar_tokenizer, revisao_checkpoint  # noqa: E402

K = 4
N_ALVOS = 100
PILE_REPO = "monology/pile-uncopyrighted"
PILE_ARQ = "default/partial-train/0000.parquet"
PILE_REV = "refs/convert/parquet"


# ------------------------------------------------------------------------------------------------ dados
def seqs_wikitext(tok, caminho, n_treino, n_val, max_tokens, semente):
    paginas = dados.ler_paginas(caminho)
    teste = dados.documentos_teste()
    div = dados.dividir(paginas, teste, 0, n_val, n_treino, semente=semente)
    vaz = dados.checar_vazamento(paginas, div, teste)

    def tk(idx):
        out = []
        for i in idx:
            ids = tok(paginas[i][:12000])["input_ids"][:max_tokens]
            if len(ids) == max_tokens:
                out.append((int(i), ids))
        return out
    return tk(div["treino"]), tk(div["val"]), {"divisao": {k: (len(v) if isinstance(v, list) else v) for k, v in div.items()},
                                               "vazamento": vaz}


def seqs_pile(tok, n_treino, n_val, n_holdout_docs, max_tokens, cache_dir=None):
    """Lê o shard em ordem (o Pile já vem embaralhado) e divide por documento: treino | val | holdout."""
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq
    caminho = hf_hub_download(repo_id=PILE_REPO, filename=PILE_ARQ, repo_type="dataset", revision=PILE_REV, cache_dir=cache_dir)
    pf = pq.ParquetFile(caminho)
    treino, val, hold, vistos, nomes = [], [], [], 0, {}
    alvo = n_treino + n_val + n_holdout_docs
    cols = ["text", "meta"] if "meta" in pf.schema_arrow.names else ["text"]
    for lote in pf.iter_batches(batch_size=1000, columns=cols):
        textos = lote.column(0).to_pylist()
        metas = lote.column(1).to_pylist() if len(cols) > 1 else [None] * len(textos)
        for t, m in zip(textos, metas):
            idx = vistos
            vistos += 1
            if not t or len(t) < 1500:
                continue
            ids = tok(t[:12000])["input_ids"][:max_tokens]
            if len(ids) < max_tokens:
                continue
            n_ok = len(treino) + len(val) + len(hold)
            destino = treino if n_ok < n_treino else (val if n_ok < n_treino + n_val else hold)
            destino.append((idx, ids))
            if destino is hold:
                nome = (m or {}).get("pile_set_name", "?") if isinstance(m, dict) else str(m)[:40]
                nomes[nome] = nomes.get(nome, 0) + 1
            if n_ok + 1 >= alvo:
                return treino, val, hold, {"arquivo": f"{PILE_REPO}@{PILE_REV}:{PILE_ARQ}", "caminho_local": caminho,
                                           "docs_lidos": vistos, "subconjuntos_holdout": nomes}
    raise RuntimeError(f"shard do Pile com poucos documentos elegíveis: {len(treino)}/{len(val)}/{len(hold)}")


@torch.no_grad()
def encoder_mu_logstd(ae, blocos, pedaco=8192):
    mus, lss = [], []
    for i in range(0, blocos.shape[0], pedaco):
        lat = ae.encoder(input_ids=blocos[i:i + pedaco].reshape(1, -1))[0].float()
        mu, ls = torch.chunk(lat, 2, dim=-1)
        mus.append(mu)
        lss.append(ls)
    return torch.cat(mus), torch.cat(lss)


@torch.no_grad()
def extrair_pares(modelo, seqs, lote_docs, dev):
    """Todos os pares (h[j−1], bloco j), j = 1..nb−1, das sequências (BOS incluso)."""
    Hs, Bs, Ds = [], [], []
    for s in range(0, len(seqs), lote_docs):
        parte = seqs[s:s + lote_docs]
        ids = torch.tensor([x[1] for x in parte], device=dev)
        b, L = ids.shape
        h = estados_ocultos(modelo, ids)
        Hs.append(h.reshape(-1, h.shape[-1]).float())
        Bs.append(ids.reshape(b, L // K, K)[:, 1:].reshape(-1, K))
        Ds.append(torch.tensor([x[0] for x in parte], device=dev).repeat_interleave(L // K - 1))
    H, B, D = torch.cat(Hs), torch.cat(Bs), torch.cat(Ds)
    mu, ls = encoder_mu_logstd(modelo.ae_model, B)
    return {"h": H, "blocos": B, "doc": D, "mu": mu, "logstd": ls}


@torch.no_grad()
def extrair_posicoes(modelo, itens, dev):
    """itens: [{doc, ids, posicoes}] → h[j−1], bloco j, μ, logσ por posição (mesmo extrator do C-calibração)."""
    out = {"h": [], "blocos": [], "doc": [], "j": []}
    for it in itens:
        ids = torch.tensor([it["ids"]], device=dev)
        h = estados_ocultos(modelo, ids)[0].float()
        js = it["posicoes"]
        out["h"].append(h[[j - 1 for j in js]])
        out["blocos"].append(torch.tensor(np.asarray(it["ids"]).reshape(-1, K)[js], device=dev))
        out["doc"] += [it["doc"]] * len(js)
        out["j"] += list(js)
    r = {"h": torch.cat(out["h"]), "blocos": torch.cat(out["blocos"]), "doc": np.asarray(out["doc"]), "j": np.asarray(out["j"])}
    r["mu"], r["logstd"] = encoder_mu_logstd(modelo.ae_model, r["blocos"])
    return r


def posicoes_holdout(hold, por_doc, semente=7):
    """Holdout do Pile: por documento (512 tokens com BOS), `por_doc` blocos-alvo sorteados (semente + índice)."""
    itens = []
    for n, (idx, ids) in enumerate(hold):
        nb = len(ids) // K
        perm = np.random.default_rng(semente + n).permutation(np.arange(1, nb))
        itens.append({"doc": 100000 + n, "doc_pile": idx, "ids": ids, "posicoes": sorted(int(j) for j in perm[:por_doc])})
    return itens


# ------------------------------------------------------------------------------------------------ cabeça
def amostrar_com_ruido(cab, h, ruido):
    """Igual a MLPGenerator.sample com ruído dado. h (P, H), ruido (P, N, noise) → (P, N, D)."""
    ne = cab.norm_noise(cab.noise_embd(ruido))
    hs = cab.norm_hidden(cab.hidden_embd(h)).unsqueeze(1).expand(-1, ruido.shape[1], -1)
    for bloco in cab.mlp_blocks:
        ne = bloco(ne, hs)
    return cab.final_layer(ne)


def perda_es(x, mu, ls, eps):
    """Nossa reimplementação da perda oficial (−energy_score, β=1). x (P, n, D), eps (P, R, D) → (P,)."""
    n = x.shape[1]
    dxx = torch.cdist(x, x).sum((1, 2)) / (n * (n - 1))
    y = mu[:, None] + torch.exp(ls)[:, None] * eps
    dxy = torch.cdist(x, y).mean((1, 2))
    return 2 * dxy - dxx


def hash_estado(m):
    h = hashlib.sha1()
    for k, v in sorted(m.state_dict().items()):
        h.update(k.encode())
        h.update(v.detach().float().cpu().numpy().tobytes())
    return h.hexdigest()


# --------------------------------------------------------------------------------------------- paridade
def checagem_forward_oficial(modelo, seqs, dev, semente=1234):
    """(1) perda do forward oficial (modelo(input_ids, labels), modo treino) × nosso laço, com o MESMO ruído e alvo:
    reproduzimos a ordem de sorteios do forward (rand do ruído (8, P, 64) e depois randn (100, P, D))."""
    ids = torch.tensor([x[1] for x in seqs], device=dev)
    estava = modelo.training
    modelo.train()
    modelo.ae_model.eval()
    modelo.transformer.eval()
    torch.manual_seed(semente)
    with torch.no_grad():
        perda_of = float(modelo(input_ids=ids, labels=ids.clone()).loss)
    modelo.train(estava)
    modelo.eval()
    with torch.no_grad():
        b, L = ids.shape
        h = estados_ocultos(modelo, ids).reshape(-1, modelo.config.hidden_size).float()
        mu, ls = encoder_mu_logstd(modelo.ae_model, ids.reshape(b, L // K, K)[:, 1:].reshape(-1, K))
        P, D = h.shape[0], mu.shape[1]
        torch.manual_seed(semente)
        ruido = (torch.rand((modelo.num_samples, P, modelo.noise_size), dtype=h.dtype, device=dev) - 0.5).transpose(0, 1)
        eps = torch.randn((N_ALVOS, P, D), device=dev).transpose(0, 1)
        cab = modelo.generative_head
        x = amostrar_com_ruido(cab, h, ruido).float()
        nosso = float(perda_es(x, mu, ls, eps).mean())
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(dev == "cuda")):
            xb = amostrar_com_ruido(cab, h, ruido)
        nosso_bf16 = float(perda_es(xb.float(), mu, ls, eps).mean())
    d = abs(nosso - perda_of) / abs(perda_of)
    return {"perda_forward_oficial_fp32": perda_of, "perda_nosso_laco_fp32": nosso, "delta_rel": d,
            "perda_nosso_laco_autocast_bf16": nosso_bf16, "delta_rel_bf16": abs(nosso_bf16 - perda_of) / abs(perda_of),
            "posicoes": int(P), "num_samples": int(modelo.num_samples), "passa": bool(d < 0.01)}


# ------------------------------------------------------------------------------------------------ treino
def treinar(cab, ref, T, V, args, dev, passos, lr, marcos=(), t_limite=None, rotulo=""):
    """Continua `cab` com ES puro. `ref` (cabeça oficial congelada) mede a perda nos mesmos lotes nos 50 primeiros
    passos (checagem 3). Devolve curvas, estados nos marcos e o passo efetivamente alcançado."""
    cab.train()
    for p in cab.parameters():
        p.requires_grad_(True)
    opt = torch.optim.AdamW(cab.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1)
    g = torch.Generator(device=dev).manual_seed(args.semente + 4242)
    n = T["h"].shape[0]
    D = T["mu"].shape[1]
    curva, val, primeiros, estados = [], [], [], {}
    ema, t0 = None, time.time()
    usar_bf16 = dev == "cuda"
    gv = torch.Generator(device=dev).manual_seed(777)
    ruido_v = torch.rand((V["h"].shape[0], 16, cab.noise_size), generator=gv, device=dev) - 0.5
    eps_v = torch.randn((V["h"].shape[0], N_ALVOS, D), generator=gv, device=dev)
    pval = sorted(set([0] + [int(round(f * passos)) for f in np.linspace(0.1, 1.0, 10)]) | set(marcos))
    passo = 0
    parou = None
    for passo in range(passos):
        if passo in pval:
            val.append([passo, es_val(cab, V, ruido_v, eps_v)])
            cab.train()
        fator = min(1.0, (passo + 1) / max(1, args.aquecimento))
        for gr in opt.param_groups:
            gr["lr"] = lr * fator
        idx = torch.randint(0, n, (args.lote,), generator=g, device=dev)
        ruido = torch.rand((args.lote, args.amostras_treino, cab.noise_size), generator=g, device=dev) - 0.5
        eps = torch.randn((args.lote, N_ALVOS, D), generator=g, device=dev)
        h, mu, ls = T["h"][idx], T["mu"][idx], T["logstd"][idx]
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=usar_bf16):
            x = amostrar_com_ruido(cab, h, ruido)
        perda = perda_es(x.float(), mu, ls, eps).mean()
        if passo < 50 and ref is not None:
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=usar_bf16):
                xr = amostrar_com_ruido(ref, h, ruido)
            primeiros.append([passo, float(perda), float(perda_es(xr.float(), mu, ls, eps).mean())])
        opt.zero_grad(set_to_none=True)
        perda.backward()
        torch.nn.utils.clip_grad_norm_(cab.parameters(), 1.0)
        opt.step()
        v = float(perda)
        ema = v if ema is None else 0.98 * ema + 0.02 * v
        if passo % max(1, passos // 200) == 0:
            curva.append([passo, v, ema])
        if (passo + 1) in marcos:
            estados[passo + 1] = {k: t.detach().clone() for k, t in cab.state_dict().items()}
            print(f"[{rotulo}] marco {passo + 1}: ema {ema:.4f} ({time.time() - t0:.0f}s)", flush=True)
        if t_limite is not None and time.time() > t_limite and (passo + 1) >= min(marcos or [0]):
            parou = passo + 1
            print(f"[{rotulo}] TIMEBOX: parou no passo {parou}", flush=True)
            break
    alcancado = parou or passos
    cab.eval()
    val.append([alcancado, es_val(cab, V, ruido_v, eps_v)])
    for p in cab.parameters():
        p.requires_grad_(False)
    if dev == "cuda":
        torch.cuda.synchronize()
    seg = time.time() - t0
    return {"segundos": seg, "segundos_por_passo": seg / max(1, alcancado), "passos_pedidos": passos,
            "passos_alcancados": alcancado, "parou_por_timebox": parou is not None, "lr": lr, "curva_treino": curva,
            "validacao_es": val, "primeiros_50": primeiros, "vetores_vistos": int(alcancado * args.lote),
            "tokens_vistos": int(alcancado * args.lote * K)}, estados


@torch.no_grad()
def es_val(cab, V, ruido, eps):
    cab.eval()
    x = amostrar_com_ruido(cab, V["h"], ruido).float()
    y = V["mu"][:, None] + torch.exp(V["logstd"])[:, None] * eps
    m = x.shape[1]
    return float((torch.cdist(x, y).mean((1, 2)) - 0.5 * torch.cdist(x, x).sum((1, 2)) / (m * (m - 1))).mean())


# --------------------------------------------------------------------------------------------- avaliação
def colisao_linhas(t):
    n = t.shape[0]
    _, cont = torch.unique(t, dim=0, return_counts=True)
    cont = cont.double()
    return float((cont * (cont - 1)).sum() / (n * (n - 1))), int(cont.numel()), float(cont.max() / n)


@torch.no_grad()
def avaliar(cab, E, ae, N, semente, dev, pedaco_pos=16, pedaco_dec=4096, max_pos=None):
    """Métricas por posição, fp32. Ruído/alvos/permutação fixos por (semente, doc, j) → pareado entre braços."""
    cab.eval()
    P = E["h"].shape[0] if max_pos is None else min(max_pos, E["h"].shape[0])
    D = E["mu"].shape[1]
    nomes = ("es", "es_mu", "sse_media", "sse_media_corr", "acc_tok", "acc_bloco", "c4", "c4_emb", "c1", "c2", "c3", "c4m",
             "distintos", "moda", "b1", "b2", "b3", "b4")
    out = {k: np.zeros(P) for k in nomes}
    for i in range(0, P, pedaco_pos):
        sl = range(i, min(P, i + pedaco_pos))
        rs, es, perms = [], [], []
        for p in sl:
            g = torch.Generator(device=dev).manual_seed(1_000_003 * semente + 4099 * int(E["doc"][p]) + int(E["j"][p]))
            rs.append(torch.rand((N, cab.noise_size), generator=g, device=dev) - 0.5)
            es.append(torch.randn((N_ALVOS, D), generator=g, device=dev))
            perms.append(torch.stack([torch.randperm(N, generator=g, device=dev) for _ in range(K)]))
        ruido, eps = torch.stack(rs), torch.stack(es)
        h, mu, sig = E["h"][i:i + len(sl)], E["mu"][i:i + len(sl)], torch.exp(E["logstd"][i:i + len(sl)])
        X = amostrar_com_ruido(cab, h, ruido).float()
        y = mu[:, None] + sig[:, None] * eps
        dxx = torch.cdist(X, X).sum((1, 2)) / (N * (N - 1))
        es_r = torch.cdist(X, y).mean((1, 2)) - 0.5 * dxx
        es_m = (X - mu[:, None]).norm(dim=-1).mean(1) - 0.5 * dxx
        m = X.mean(1)
        trc = X.var(1, unbiased=True).sum(-1)
        sse = ((m - mu) ** 2).sum(-1)
        T = decodificar_argmax(ae, X.reshape(-1, D), pedaco_dec).reshape(len(sl), N, K)
        alvo = E["blocos"][i:i + len(sl)]
        for q, p in enumerate(sl):
            t = T[q]
            ac = t == alvo[q][None]
            out["es"][p], out["es_mu"][p] = float(es_r[q]), float(es_m[q])
            out["sse_media"][p], out["sse_media_corr"][p] = float(sse[q]), float(sse[q] - trc[q] / N)
            out["acc_tok"][p], out["acc_bloco"][p] = float(ac.float().mean()), float(ac.all(-1).float().mean())
            c4, nd, moda = colisao_linhas(t)
            out["c4"][p], out["distintos"][p], out["moda"][p] = c4, nd, moda
            for k in range(K):
                out[f"c{k + 1}" if k < 3 else "c4m"][p] = colisao_linhas(t[:, k:k + 1])[0]
                pref_hit = ac[:, :k + 1].all(-1).float().mean()
                out[f"b{k + 1}"][p] = float(2 * pref_hit) - colisao_linhas(t[:, :k + 1])[0]
            temb = torch.stack([t[perms[q][k], k] for k in range(K)], 1)
            out["c4_emb"][p] = colisao_linhas(temb)[0]
    out["pi_ck"] = out["c1"] * out["c2"] * out["c3"] * out["c4m"]
    return out


# ------------------------------------------------------------------------------------------- estatística
class Boot:
    """Bootstrap por documento, estatísticas como razão de somas; mesmas reamostras para todas as comparações."""

    def __init__(self, docs, n, semente=0):
        self.u, self.inv = np.unique(docs, return_inverse=True)
        rng = np.random.default_rng(semente)
        self.W = np.zeros((n, len(self.u)))
        for r in range(n):
            np.add.at(self.W[r], rng.integers(0, len(self.u), len(self.u)), 1)

    def s(self, v):
        return self.W @ np.bincount(self.inv, weights=np.asarray(v, dtype=np.float64), minlength=len(self.u))

    def ic(self, e):
        return [float(np.nanpercentile(e, 2.5)), float(np.nanpercentile(e, 97.5))]

    def razao(self, a, b):
        return {"valor": float(np.sum(a) / np.sum(b)), "ic95": self.ic(self.s(a) / self.s(b))}

    def media(self, v, mask=None):
        v = np.asarray(v, dtype=np.float64)
        w = np.ones_like(v) if mask is None else mask.astype(np.float64)
        return {"valor": float((v * w).sum() / w.sum()) if w.sum() else float("nan"), "ic95": self.ic(self.s(v * w) / self.s(w)),
                "n": int(w.sum())}

    def exp_media(self, v, mask):
        r = self.media(v, mask)
        return {"valor": float(np.exp(r["valor"])), "ic95": [float(np.exp(x)) for x in r["ic95"]], "n": r["n"]}

    def razao_ganhos(self, num, den, mask=None):
        """(Σ num)/(Σ den) pareado (num = c−a, den = b−a), sob máscara."""
        w = np.ones(len(num)) if mask is None else mask.astype(np.float64)
        sn, sd = self.s(num * w), self.s(den * w)
        return {"valor": float((num * w).sum() / (den * w).sum()), "ic95": self.ic(sn / sd), "n": int(w.sum())}


def brierlm(m, idx=None):
    idx = slice(None) if idx is None else idx
    bs = [max(float(m[f"b{k}"][idx].mean()), 1e-12) for k in range(1, 5)]
    return 100 * float(np.exp(np.mean(np.log(bs)))), bs


def comparar(X, A, docs, sst, nb, estrato_pi=1e-4):
    """Braço X contra o oficial A, pareado por posição."""
    b = Boot(docs, nb)
    r = {"es_rel": b.razao(X["es"], A["es"]), "acc_bloco_rel": b.razao(X["acc_bloco"], A["acc_bloco"]),
         "acc_tok_rel": b.razao(X["acc_tok"], A["acc_tok"]),
         "dif_acc_bloco": b.media(X["acc_bloco"] - A["acc_bloco"]),
         "distintos_rel": b.razao(X["distintos"], A["distintos"]), "c4_rel": b.razao(X["c4"], A["c4"]),
         "moda_rel": b.razao(X["moda"], A["moda"])}
    s1, s2, s3 = b.s(X["sse_media"]), b.s(A["sse_media"]), b.s(sst)
    r["dif_r2"] = {"valor": float((A["sse_media"].sum() - X["sse_media"].sum()) / sst.sum()), "ic95": b.ic((s2 - s1) / s3)}
    r["r2_X"] = float(1 - X["sse_media"].sum() / sst.sum())
    r["r2_A"] = float(1 - A["sse_media"].sum() / sst.sum())
    # lift geométrico com controle embaralhado: ℓ = log C4 − log C4_emb (onde ambos > 0 nos dois braços)
    ok = (X["c4"] > 0) & (X["c4_emb"] > 0) & (A["c4"] > 0) & (A["c4_emb"] > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        lX = np.where(ok, np.log(np.where(ok, X["c4"], 1)) - np.log(np.where(ok, X["c4_emb"], 1)), 0.0)
        lA = np.where(ok, np.log(np.where(ok, A["c4"], 1)) - np.log(np.where(ok, A["c4_emb"], 1)), 0.0)
        okb = (X["c4"] > 0) & (X["pi_ck"] > 0) & (A["c4"] > 0) & (A["pi_ck"] > 0)
        gX = np.where(okb, np.log(np.where(okb, X["c4"], 1)) - np.log(np.where(okb, X["pi_ck"], 1)), 0.0)
        gA = np.where(okb, np.log(np.where(okb, A["c4"], 1)) - np.log(np.where(okb, A["pi_ck"], 1)), 0.0)
    est = {"todas": np.ones(len(ok), bool), "pi_ck_baixo_le_1e-4": A["pi_ck"] <= estrato_pi,
           "pi_ck_alto_gt_1e-4": A["pi_ck"] > estrato_pi}
    r["lift_geo_controle_razao"] = {k: b.exp_media(lX - lA, ok & m) for k, m in est.items()}
    r["lift_geo_controle_X"] = {k: b.exp_media(lX, ok & m) for k, m in est.items()}
    r["lift_geo_controle_A"] = {k: b.exp_media(lA, ok & m) for k, m in est.items()}
    r["lift_geo_sem_controle_razao"] = {k: b.exp_media(gX - gA, okb & m) for k, m in est.items()}
    bx, ba = brierlm(X)[0], brierlm(A)[0]
    est_b = []
    for w in b.W[:500]:
        sel = np.repeat(np.arange(len(b.u)), w.astype(int))
        idx = np.concatenate([np.where(b.inv == d)[0] for d in sel])
        est_b.append(brierlm(X, idx)[0] / brierlm(A, idx)[0])
    r["brierlm_aprox_X"], r["brierlm_aprox_A"] = bx, ba
    r["brierlm_rel"] = {"valor": bx / ba, "ic95": b.ic(np.asarray(est_b))}
    return r


def resumo_braco(m, sst):
    return {"es": float(m["es"].mean()), "r2": float(1 - m["sse_media"].sum() / sst.sum()), "acc_bloco": float(m["acc_bloco"].mean()),
            "acc_tok": float(m["acc_tok"].mean()), "c4": float(m["c4"].mean()), "distintos": float(m["distintos"].mean()),
            "lift_soma": float(m["c4"].sum() / max(m["pi_ck"].sum(), 1e-300)),
            "lift_emb_soma": float(m["c4_emb"].sum() / max(m["pi_ck"].sum(), 1e-300)), "brierlm_aprox": brierlm(m)[0],
            "brier_k": brierlm(m)[1]}


def lista(m):
    return {k: [float(x) for x in v] for k, v in m.items()}


def sst_de(E, mu_treino):
    return ((E["mu"] - mu_treino) ** 2).sum(-1).cpu().numpy().astype(np.float64)


# ------------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modo", choices=["subtreino", "dominio"], default="subtreino")
    ap.add_argument("--modelo", default="m")
    ap.add_argument("--saida", required=True)
    ap.add_argument("--rapido", action="store_true")
    ap.add_argument("--parquet-wikitext", default=None, help="parquet local do WikiText-103 train (senão baixa)")
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--docs-treino", type=int, default=4000)
    ap.add_argument("--docs-val", type=int, default=100)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--lote-docs", type=int, default=32)
    ap.add_argument("--passos", type=int, default=8000)
    ap.add_argument("--marcos", type=int, nargs="+", default=[2000, 8000])
    ap.add_argument("--passos-lr0", type=int, default=200)
    ap.add_argument("--lote", type=int, default=512)
    ap.add_argument("--amostras-treino", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--aquecimento", type=int, default=100)
    ap.add_argument("--n-aval", type=int, default=512, help="amostras por posição na avaliação")
    ap.add_argument("--por-doc", type=int, default=32, help="posições do C-calibração (32 → 1959)")
    ap.add_argument("--pos-lr0", type=int, default=300, help="posições usadas para reavaliar o braço lr=0")
    ap.add_argument("--holdout-docs", type=int, default=125)
    ap.add_argument("--holdout-por-doc", type=int, default=4)
    ap.add_argument("--pedaco-dec", type=int, default=4096)
    ap.add_argument("--n-bootstrap", type=int, default=2000)
    ap.add_argument("--semente", type=int, default=0)
    ap.add_argument("--timebox-min", type=float, default=12.0)
    ap.add_argument("--ref-json", default=None, help="(dominio) JSON do item C (braços a e b no WikiText)")
    ap.add_argument("--cabeca-b", default=None, help="(dominio) checkpoint final do braço b")
    ap.add_argument("--dir-temp", default=os.environ.get("T"), help="checkpoints intermediários (padrão: $T)")
    args = ap.parse_args()
    if args.rapido:
        args.docs_treino, args.docs_val, args.lote_docs = 24, 4, 4
        args.passos, args.marcos, args.passos_lr0, args.lote = 30, [10, 30], 5, 32
        args.n_aval, args.por_doc, args.pos_lr0, args.holdout_docs = 64, 2, 8, 6
        args.pedaco_dec, args.n_bootstrap = min(args.pedaco_dec, 512), 100
    t0 = time.time()
    t_limite = t0 + 60 * args.timebox_min
    tempos = {}
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.semente)
    saida = Path(args.saida)
    base = saida.with_suffix("")
    dir_temp = Path(args.dir_temp) if args.dir_temp else saida.parent
    dir_temp.mkdir(parents=True, exist_ok=True)

    tok = carregar_tokenizer(args.modelo)
    ref = None
    if args.modo == "dominio":
        if args.ref_json is None or args.cabeca_b is None:
            raise SystemExit("modo dominio precisa de --ref-json e --cabeca-b (saídas do item C)")
        ref = json.load(open(args.ref_json))
        rc = ref["config"]
        b_passos = ref["resumo"]["passos_braco_final"]
        # gate do revisor (R4): a razão (c−a)/(b−a) só tem sentido se o item C for válido e (b) tiver ganho de acc_bloco
        # com IC > 0 no WikiText; senão o braço (c) não é treinado (economiza ~10 min de GPU) e o item fica "nao_aplicavel".
        vr_c = ref["resumo"]["veredito"]
        g_b = ref["resumo"]["comparacoes"][str(b_passos)]["dif_acc_bloco"]
        if not args.rapido and (vr_c.startswith("INVALIDO") or not g_b["ic95"][0] > 0):
            salvar_json(saida, {"meta": metadados("r4 F-dominio-continuacao: NÃO APLICÁVEL (item C inválido ou braço b sem ganho "
                                                  "de acc_bloco com IC > 0)"),
                                "veredito": "nao_aplicavel", "veredito_item_C": vr_c, "ganho_b_acc_bloco_wikitext": g_b,
                                "passos_braco_b": b_passos})
            print("nao_aplicavel:", vr_c, g_b, flush=True)
            return
        for k in ("lote", "lr", "semente", "amostras_treino", "aquecimento", "max_tokens", "docs_treino", "n_aval", "por_doc"):
            if not args.rapido and rc[k] != getattr(args, k):
                print(f"AVISO: ajustando {k} = {rc[k]} (do item C)", flush=True)
                setattr(args, k, rc[k])
        args.passos = b_passos if not args.rapido else args.passos
        args.marcos = [args.passos]
    # ---------------- dados
    info_dados = {}
    if args.modo == "subtreino":
        caminho = args.parquet_wikitext or dados.baixar(dados.ARQ_TREINO, args.cache_dir)
        tr, va, info_dados = seqs_wikitext(tok, caminho, args.docs_treino, args.docs_val, args.max_tokens, args.semente)
        info_dados["fonte"] = f"{dados.REPO}:{dados.ARQ_TREINO}"
        hold = []
    else:
        try:
            tr, va, hold, info_dados = seqs_pile(tok, args.docs_treino, args.docs_val, args.holdout_docs, args.max_tokens, args.cache_dir)
        except Exception as e:  # guarda registrada: NÃO trocar de corpus
            salvar_json(saida, {"meta": metadados("r4 F-dominio-continuacao: NÃO RODOU (download/leitura do Pile falhou)"),
                                "erro": repr(e), "veredito": "nao_rodou"})
            raise
    tempos["dados"] = time.time() - t0
    print("dados:", len(tr), len(va), len(hold), info_dados, f"{tempos['dados']:.0f}s", flush=True)

    modelo = carregar_calm(args.modelo, device=dev)
    modelo.eval()
    ae, oficial = modelo.ae_model, modelo.generative_head
    for p in modelo.parameters():
        p.requires_grad_(False)
    tempos["carga"] = time.time() - t0 - tempos["dados"]
    t1 = time.time()
    paridade_1 = checagem_forward_oficial(modelo, tr[:4], dev) if args.modo == "subtreino" else None
    if paridade_1:
        print("paridade 1 (forward oficial):", paridade_1, flush=True)
    T = extrair_pares(modelo, [x for x in tr], args.lote_docs, dev)
    V = extrair_pares(modelo, [x for x in va], args.lote_docs, dev)
    itens = posicoes_wikitext(tok, por_doc=args.por_doc)
    if args.rapido:
        itens = itens[:3]
    E = extrair_posicoes(modelo, itens, dev)
    Eh = extrair_posicoes(modelo, posicoes_holdout(hold, args.holdout_por_doc), dev) if hold else None
    tempos["extracao"] = time.time() - t1
    tam = {"treino": int(T["h"].shape[0]), "val": int(V["h"].shape[0]), "aval_wikitext": int(E["h"].shape[0]),
           "aval_pile_holdout": int(Eh["h"].shape[0]) if Eh else 0, "docs_treino": len(tr)}
    print("posições:", tam, f"extração {tempos['extracao']:.0f}s", flush=True)
    modelo.transformer = None
    if dev == "cuda":
        torch.cuda.empty_cache()
    mu_treino = T["mu"].mean(0)
    sst = sst_de(E, mu_treino)
    sst_h = sst_de(Eh, mu_treino) if Eh else None
    nb = args.n_bootstrap
    av = lambda c, X, mp=None: avaliar(c, X, ae, args.n_aval, args.semente, dev, pedaco_dec=args.pedaco_dec, max_pos=mp)
    res, braços, treinos = {}, {}, {}

    if args.modo == "subtreino":
        # ---------------- braço (a): oficial
        t2 = time.time()
        braços["a_oficial"] = av(oficial, E)
        tempos["aval_a"] = time.time() - t2
        print(f"(a) oficial: {resumo_braco(braços['a_oficial'], sst)} ({tempos['aval_a']:.0f}s)", flush=True)
        # ---------------- braço lr=0 (checagem 2)
        c0 = copy.deepcopy(oficial)
        h_antes = hash_estado(c0)
        treinos["lr0"], _ = treinar(c0, None, T, V, args, dev, args.passos_lr0, 0.0, rotulo="lr0")
        h_depois = hash_estado(c0)
        m0 = av(c0, E, args.pos_lr0)
        A0 = {k: v[:len(m0["es"])] for k, v in braços["a_oficial"].items()}
        b0 = Boot(E["doc"][:len(m0["es"])], nb)
        dif0 = {k: b0.media(m0[k] - A0[k]) for k in ("es", "acc_bloco", "sse_media", "c4")}
        paridade_2 = {"hash_identico": h_antes == h_depois, "diferencas": dif0, "posicoes": len(m0["es"]),
                      "passa": bool(h_antes == h_depois and all(d["ic95"][0] <= 0 <= d["ic95"][1] for d in dif0.values()))}
        print("paridade 2 (lr=0):", {k: v for k, v in paridade_2.items() if k != "diferencas"}, flush=True)
        del c0
        # ---------------- braço (b): continuação em WikiText
        cb = copy.deepcopy(oficial)
        reserva = tempos["aval_a"] * len(args.marcos) + 30
        treinos["b"], estados = treinar(cb, oficial, T, V, args, dev, args.passos, args.lr, marcos=tuple(args.marcos),
                                        t_limite=t_limite - reserva, rotulo="b")
        pr = np.asarray(treinos["b"]["primeiros_50"])
        r10 = float(pr[:10, 1].mean() / pr[:10, 2].mean())
        janelas = [float(pr[i:i + 10, 1].mean() / pr[i:i + 10, 2].mean()) for i in range(0, len(pr) - 9)]
        paridade_3 = {"razao_inicio_10_passos_vs_oficial_mesmos_lotes": r10,
                      "max_razao_janelas_10_vs_oficial_mesmos_lotes": max(janelas),
                      "razao_por_passo_nosso_sobre_oficial": [float(x) for x in pr[:, 1] / pr[:, 2]],
                      "passa": bool(abs(r10 - 1) <= 0.02 and max(janelas) <= 1.03)}
        print("paridade 3 (início do treino):", {k: v for k, v in paridade_3.items() if "por_passo" not in k}, flush=True)
        # ---------------- avaliar marcos
        alc = treinos["b"]["passos_alcancados"]
        avaliar_marcos = [mk for mk in args.marcos if mk in estados and (alc >= args.passos or mk == min(args.marcos))]
        for mk in avaliar_marcos:
            cb.load_state_dict(estados[mk])
            torch.save({k: v.cpu() for k, v in estados[mk].items()}, dir_temp / f"{base.name}_cabeca_{mk}.pt")
            t3 = time.time()
            braços[f"b_{mk}"] = av(cb, E)
            print(f"(b) {mk} passos: {resumo_braco(braços[f'b_{mk}'], sst)} ({time.time() - t3:.0f}s)", flush=True)
        final = max(avaliar_marcos)
        caminho_final = Path(str(base) + "_cabeca_final.pt")
        torch.save({"estado": {k: v.cpu() for k, v in estados[final].items()}, "passos": final,
                    "config": vars(args)}, caminho_final)
        paridade = {"1_forward_oficial": paridade_1, "2_lr0": paridade_2, "3_inicio": paridade_3,
                    "todas_passam": bool(paridade_1["passa"] and paridade_2["passa"] and paridade_3["passa"])}
        comp = {mk: comparar(braços[f"b_{mk}"], braços["a_oficial"], E["doc"], sst, nb) for mk in avaliar_marcos}
        cf = comp[final]
        es_q = 1 - cf["es_rel"]["valor"]
        acc_ok = cf["acc_bloco_rel"]["valor"] >= 1.05 and cf["acc_bloco_rel"]["ic95"][0] > 1
        lift = cf["lift_geo_controle_razao"]["todas"]
        lift_ok = lift["valor"] >= 1.10 and lift["ic95"][0] > 1
        acc_nulo = cf["acc_bloco_rel"]["ic95"][0] <= 1 <= cf["acc_bloco_rel"]["ic95"][1]
        lift_nulo = lift["ic95"][0] <= 1 <= lift["ic95"][1]
        guardas = {"brierlm_nao_piora_1pc": bool(cf["brierlm_rel"]["valor"] >= 0.99),
                   "distintos_nao_caem_10pc": bool(cf["distintos_rel"]["valor"] >= 0.90),
                   "timebox": {"segundos": time.time() - t0, "estourou": treinos["b"]["parou_por_timebox"]}}
        if not paridade["todas_passam"]:
            vered = "INVALIDO (paridade falhou)"
        elif es_q <= 0.001:
            vered = "cabeca_no_otimo_do_ES (queda de ES <= 0,1%: N3-s sem base)"
        elif acc_ok and lift_ok and es_q >= 0.003:
            vered = "subtreino" + ("" if all(v for k, v in guardas.items() if k != "timebox") else " (guarda violada)")
        elif es_q >= 0.003 and acc_nulo and lift_nulo:
            vered = "cegueira_do_objetivo"
        else:
            vered = "intermediario"
        if treinos["b"]["parou_por_timebox"]:
            vered += f" [timebox: só {final} passos avaliados]"
        res = {"veredito": vered, "passos_braco_final": final, "paridade": paridade, "comparacoes": comp,
               "guardas": guardas, "queda_es_rel_final": es_q,
               "por_braco": {k: resumo_braco(v, sst) for k, v in braços.items()}}
    else:
        # ---------------- modo domínio: braço (c) em Pile
        A_ref = ref["por_posicao_wikitext"]
        sst = np.asarray(A_ref["sst"], dtype=np.float64)[:E["h"].shape[0]]       # mesma SST do item C (μ médio do WikiText)
        if not (len(A_ref["doc"]) >= E["h"].shape[0] and A_ref["doc"][:len(E["doc"])] == E["doc"].tolist()
                and A_ref["j"][:len(E["j"])] == E["j"].tolist()):
            raise SystemExit("posições do WikiText diferem das do item C")
        cc = copy.deepcopy(oficial)
        treinos["c"], estados = treinar(cc, oficial, T, V, args, dev, args.passos, args.lr, marcos=(args.passos,),
                                        t_limite=None, rotulo="c")
        cc.load_state_dict(estados[args.passos])
        torch.save({"estado": {k: v.cpu() for k, v in estados[args.passos].items()}, "passos": args.passos},
                   Path(str(base) + "_cabeca_final.pt"))
        cb = copy.deepcopy(oficial)
        ck = torch.load(args.cabeca_b, map_location=dev)
        cb.load_state_dict(ck["estado"])
        P = E["h"].shape[0]
        braços["c_wikitext"] = av(cc, E)
        # (a) e (b) do item C no WikiText: mesmas posições e mesmo ruído; reprodução checada em 200 posições
        Aw = {k: np.asarray(v[:P]) for k, v in A_ref["a_oficial"].items()}
        Bw = {k: np.asarray(v[:P]) for k, v in A_ref[f"b_{ck['passos']}"].items()}
        a_chk = av(oficial, E, 200)
        repro = {k: float(np.max(np.abs(a_chk[k] - Aw[k][:len(a_chk[k])]))) for k in ("es", "acc_bloco", "c4")}
        repro["passa"] = bool(repro["es"] < 1e-3 and repro["acc_bloco"] < 0.01)
        braços["a_pile"] = av(oficial, Eh)
        braços["b_pile"] = av(cb, Eh)
        braços["c_pile"] = av(cc, Eh)
        out_c = {}
        for nome, (A, B, C, docs, s_) in {"wikitext": (Aw, Bw, braços["c_wikitext"], E["doc"], sst),
                                          "pile_holdout": (braços["a_pile"], braços["b_pile"], braços["c_pile"], Eh["doc"], sst_h)}.items():
            bt = Boot(docs, nb)
            okl = (A["c4"] > 0) & (A["c4_emb"] > 0) & (B["c4"] > 0) & (B["c4_emb"] > 0) & (C["c4"] > 0) & (C["c4_emb"] > 0)
            with np.errstate(divide="ignore", invalid="ignore"):
                L = {n: np.where(okl, np.log(np.where(okl, X["c4"], 1)) - np.log(np.where(okl, X["c4_emb"], 1)), 0.0)
                     for n, X in (("a", A), ("b", B), ("c", C))}
            out_c[nome] = {
                "razao_ganhos_acc_bloco_c_sobre_b": bt.razao_ganhos(C["acc_bloco"] - A["acc_bloco"], B["acc_bloco"] - A["acc_bloco"]),
                "razao_ganhos_lift_c_sobre_b": bt.razao_ganhos(L["c"] - L["a"], L["b"] - L["a"], okl),
                "ganho_b_acc_bloco": bt.media(B["acc_bloco"] - A["acc_bloco"]), "ganho_c_acc_bloco": bt.media(C["acc_bloco"] - A["acc_bloco"]),
                "ganho_b_lift_log": bt.media(L["b"] - L["a"], okl), "ganho_c_lift_log": bt.media(L["c"] - L["a"], okl),
                "b_vs_a": comparar(B, A, docs, s_, nb), "c_vs_a": comparar(C, A, docs, s_, nb)}
        w, p_ = out_c["wikitext"], out_c["pile_holdout"]
        rw, rp = w["razao_ganhos_acc_bloco_c_sobre_b"], p_["razao_ganhos_acc_bloco_c_sobre_b"]
        lw = w["razao_ganhos_lift_c_sobre_b"]
        b_pile_nulo = p_["ganho_b_acc_bloco"]["ic95"][0] <= 0 <= p_["ganho_b_acc_bloco"]["ic95"][1]
        if not repro["passa"]:
            vered = "INVALIDO (braço a não reproduz o item C)"
        elif rw["valor"] <= 1 / 3 and b_pile_nulo:
            vered = "dominio"
        elif rw["valor"] >= 0.5 and rp["valor"] >= 0.5 and w["ganho_c_acc_bloco"]["ic95"][0] > 0 and p_["ganho_c_acc_bloco"]["ic95"][0] > 0:
            vered = "subtreino"
        else:
            vered = "inconclusivo"
        guardas = {"brierlm_c_nao_piora_1pc_wikitext": bool(w["c_vs_a"]["brierlm_rel"]["valor"] >= 0.99),
                   "mesmos_tokens_b_c": {"b": ref["treino"]["b"]["tokens_vistos"], "c": treinos["c"]["tokens_vistos"],
                                         "iguais": ref["treino"]["b"]["tokens_vistos"] == treinos["c"]["tokens_vistos"]},
                   "reproducao_a": repro}
        res = {"veredito": vered, "passos_braco_final": args.passos, "razoes_e_ganhos": out_c, "guardas": guardas,
               "nota_razao_lift": f"lift: {lw}", "por_braco": {"c_wikitext": resumo_braco(braços["c_wikitext"], sst),
                                                               "a_pile": resumo_braco(braços["a_pile"], sst_h),
                                                               "b_pile": resumo_braco(braços["b_pile"], sst_h),
                                                               "c_pile": resumo_braco(braços["c_pile"], sst_h)}}
    tempos["total"] = time.time() - t0
    print(json.dumps({k: res[k] for k in ("veredito", "por_braco")}, indent=1, default=str), flush=True)
    salvar_json(saida, {
        "meta": metadados(f"r4 {'C-subtreino-cabeca-M' if args.modo == 'subtreino' else 'F-dominio-continuacao'}: continuação da "
                          "cabeça oficial do CALM-M com ES puro (backbone congelado)",
                          revisao_hf={"modelo": revisao_checkpoint(args.modelo), "autoencoder": revisao_checkpoint("autoencoder")},
                          dispositivo=dev, segundos_total=tempos["total"],
                          pico_memoria_gpu_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2) if dev == "cuda" else None),
        "config": {**vars(args), "precisao_avaliacao": "fp32 sem autocast", "precisao_treino": "autocast bf16, perda em fp32",
                   "ruido_avaliacao": "por posição: gerador semeado em 1_000_003·semente + 4099·doc + j → rand(N,64)−½, randn(100,D), "
                                      "4 randperm(N) (braço embaralhado); idêntico entre braços",
                   "es": "E‖X−y‖ − ½E_{i≠j}‖X_i−X_j‖, y = μ+σε (100 alvos); menor é melhor",
                   "lift_geo_controle": "exp(média por posição de [log C4 − log C4_emb]_X − [...]_A), posições com C4 e C4_emb > 0 nos "
                                        "braços comparados; estratos por Πc_k do oficial (≤1e-4 / >1e-4)",
                   "brierlm_aprox": "100·(Π_k Brier-k)^(1/4), Brier-k = 2·P(acerto do prefixo k) − colisão U do prefixo k, nas posições "
                                    "(não é o protocolo oficial de 8192 tokens)",
                   "dados": info_dados},
        "tamanhos": tam, "tempos_s": tempos, "resumo": res, "treino": treinos,
        "por_posicao_wikitext": {"doc": E["doc"].tolist(), "j": E["j"].tolist(), "sst": sst.tolist(),
                                 **{k: lista(v) for k, v in braços.items() if not k.endswith("_pile")}},
        "por_posicao_pile": ({"doc": Eh["doc"].tolist(), "j": Eh["j"].tolist(),
                              **{k: lista(v) for k, v in braços.items() if k.endswith("_pile")}} if Eh else None)})
    print("salvo em", saida, f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
