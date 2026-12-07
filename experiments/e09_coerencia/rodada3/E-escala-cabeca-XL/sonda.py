"""r3_E-escala-cabeca-XL — sonda h→z no XL (cópia do rodada2/H-sonda-cabeca/rodar.py, mudanças marcadas "r3").

r3: `--blocos` aceita lista vazia (só ridge + MLP + cabeça oficial; padrão vazio); guarda 1 só com o h deslocado
quando o modelo não é o M (a referência r1_F é do M); grava SST por documento (`sst_por_documento`, igual entre M e XL:
mesmo AE e mesma média de μ do treino) para o bootstrap pareado XL/M por documento contra o r2_H-sonda-cabeca.json.

Texto original:
H-sonda-cabeca (rodada 2, N2): uma cabeça maior extrai mais do MESMO h?

Backbone CALM-M congelado. Extrai pares (h_{j-1}, z_j) do WikiText-103 TRAIN (divisão por documento, sem o teste
do BrierLM), treina sondas de capacidade crescente e compara com a cabeça oficial nas mesmas posições:
  ridge (forma fechada) · MLP 2 camadas (MSE) · cabeça geradora 1× (arquitetura oficial reiniciada),
  2× e 4× (8 e 16 blocos), todas com a energy loss oficial e o mesmo orçamento · cabeça OFICIAL.
Métrica principal: energy score (β=1, 64 amostras, alvo ruidoso μ+σε com 100 sorteios fixos), pareado por posição,
IC95% por bootstrap sobre documentos. Ver PLANO.md.

Uso: python3 rodar.py --saida X.json [--modelo m] [--rapido] [--cache-dir D] [--parquet arquivo.parquet]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import dados  # noqa: E402
from posicoes import posicoes_wikitext  # noqa: E402

from calm_t6.brier import decodificar_argmax, estados_ocultos  # noqa: E402
from calm_t6.registro import metadados, salvar_json  # noqa: E402
from calm_t6.upstream import carregar_calm, carregar_tokenizer, revisao_checkpoint  # noqa: E402

K = 4
R1F_ACC_TOK_AMOSTRA = 0.09669061782907236      # r1_F-dispersao-vs-margem, a = 1 (amostra isolada), 983 posições
R1F_ACC_TOK_IC95 = None                          # preenchido pelo N0 (resultado_n0.json) se existir


# ------------------------------------------------------------------------------------------------ extração
@torch.no_grad()
def extrair_lote(modelo, ids: torch.Tensor, deslocamento: int = 0):
    """ids (B, L) com L múltiplo de K -> h (B·(nb−1), H), blocos-alvo (B·(nb−1), K).

    Par oficial: h[:, j−1] prevê o bloco j (j = 1..nb−1). deslocamento=1 usa h[:, j] para o bloco j (errado de
    propósito, só para a guarda de alinhamento; perde o último alvo).
    """
    b, L = ids.shape
    nb = L // K
    h = estados_ocultos(modelo, ids)                                   # (B, nb−1, H): h[:, i] vê blocos 0..i
    alvos = ids.reshape(b, nb, K)[:, 1:]                               # (B, nb−1, K): bloco j = i+1
    if deslocamento:
        h, alvos = h[:, 1:], alvos[:, :-1]
    return h.reshape(-1, h.shape[-1]), alvos.reshape(-1, K)


@torch.no_grad()
def encoder_mu_logstd(ae, blocos: torch.Tensor, pedaco: int = 8192):
    mus, lss = [], []
    for i in range(0, blocos.shape[0], pedaco):
        lat = ae.encoder(input_ids=blocos[i:i + pedaco].reshape(1, -1))[0].float()   # (m, 2D)
        mu, ls = torch.chunk(lat, 2, dim=-1)
        mus.append(mu)
        lss.append(ls)
    return torch.cat(mus), torch.cat(lss)


@torch.no_grad()
def extrair_docs(modelo, tok, paginas, indices, max_tokens, lote_docs, dev):
    """Todos os blocos-alvo 1..nb−1 dos primeiros max_tokens tokens (com BOS) de cada documento."""
    Hs, Bs, Ds = [], [], []
    seqs = []
    for i in indices:
        ids = tok(paginas[i][:12000])["input_ids"][:max_tokens]
        if len(ids) < max_tokens:
            continue
        seqs.append((i, ids))
    for s in range(0, len(seqs), lote_docs):
        parte = seqs[s:s + lote_docs]
        ids = torch.tensor([x[1] for x in parte], device=dev)
        h, alvos = extrair_lote(modelo, ids)
        Hs.append(h.float())
        Bs.append(alvos)
        Ds.append(torch.tensor([x[0] for x in parte], device=dev).repeat_interleave(max_tokens // K - 1))
    H, B, D = torch.cat(Hs), torch.cat(Bs), torch.cat(Ds)
    mu, ls = encoder_mu_logstd(modelo.ae_model, B)
    return {"h": H, "blocos": B, "doc": D, "mu": mu, "logstd": ls}


@torch.no_grad()
def extrair_posicoes_teste(modelo, tok, por_doc, dev, max_docs=None):
    """Posições do r1_F (WikiText-103 teste, 1024 tokens, 16 por doc), pelo mesmo extrator; e o deslocado."""
    itens = posicoes_wikitext(tok, por_doc=por_doc)
    if max_docs:
        itens = itens[:max_docs]
    out = {"h": [], "blocos": [], "doc": [], "h_desl": [], "blocos_desl": [], "doc_desl": []}
    for it in itens:
        ids = torch.tensor([it["ids"]], device=dev)
        nb = ids.shape[1] // K
        h, alvos = extrair_lote(modelo, ids)                       # índice i ↔ alvo j = i+1
        js = torch.tensor(it["posicoes"], device=dev)
        out["h"].append(h[js - 1].float())
        out["blocos"].append(alvos[js - 1])
        out["doc"].append(torch.full((len(js),), it["doc"], device=dev))
        hd, ad = extrair_lote(modelo, ids, deslocamento=1)          # índice i ↔ alvo j = i+1 com h[j]
        jd = js[js <= nb - 2]
        out["h_desl"].append(hd[jd - 1].float())
        out["blocos_desl"].append(ad[jd - 1])
        out["doc_desl"].append(torch.full((len(jd),), it["doc"], device=dev))
    r = {k: torch.cat(v) for k, v in out.items()}
    r["mu"], r["logstd"] = encoder_mu_logstd(modelo.ae_model, r["blocos"])
    return r


# --------------------------------------------------------------------------------------------------- sondas
def nova_cabeca(classe, n_blocos, hidden, latent, noise, dev):
    cfg = SimpleNamespace(noise_size=noise, hidden_size=hidden, num_mlp_layers=n_blocos, latent_size=latent)
    cab = classe(cfg)
    for m in cab.modules():                       # init do LlamaPreTrainedModel (std 0,02) + camada final zerada
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
    cab.initialize_weights()
    return cab.to(dev)


def amostrar_com_ruido(cab, h, ruido):
    """Igual a MLPGenerator.sample com ruído dado. h (P, H), ruido (P, N, noise) -> (P, N, D)."""
    ne = cab.norm_noise(cab.noise_embd(ruido))
    hs = cab.norm_hidden(cab.hidden_embd(h)).unsqueeze(1).expand(-1, ruido.shape[1], -1)
    for bloco in cab.mlp_blocks:
        ne = bloco(ne, hs)
    return cab.final_layer(ne)


class SondaMLP(nn.Module):
    def __init__(self, hidden, latent, largura):
        super().__init__()
        self.rede = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, largura), nn.SiLU(), nn.Linear(largura, latent))

    def forward(self, h):
        return self.rede(h)


def n_param(m):
    return int(sum(p.numel() for p in m.parameters()))


def energy_score(x, y):
    """x (P, M, D), y (P, R, D) -> E||x−y|| − ½ E_{i≠j}||x_i−x_j|| (P,). Menor é melhor (= −½ do score oficial)."""
    m = x.shape[1]
    termo_y = torch.cdist(x, y).mean((1, 2))
    termo_x = torch.cdist(x, x).sum((1, 2)) / (m * (m - 1)) if m > 1 else torch.zeros_like(termo_y)
    return termo_y - 0.5 * termo_x


def agenda(passo, passos, aquec=0.05, final=0.1):
    a = max(1, int(aquec * passos))
    if passo < a:
        return (passo + 1) / a
    t = (passo - a) / max(1, passos - a)
    return final + (1 - final) * 0.5 * (1 + math.cos(math.pi * t))


@torch.no_grad()
def es_validacao(cab, V, ruido_val, eps_val):
    x = amostrar_com_ruido(cab, V["h"], ruido_val).float()
    y = V["mu"][:, None] + torch.exp(V["logstd"])[:, None] * eps_val
    return float(energy_score(x, y).mean())


def treinar(sonda, tipo, T, V, modelo, args, dev, semente, ruido_val=None, eps_val=None):
    """tipo 'geradora' (energy loss oficial, args.amostras_treino amostras) ou 'mlp' (MSE). Mesmo orçamento."""
    torch.manual_seed(semente)
    lr = args.lr if tipo == "geradora" else args.lr_mlp
    opt = torch.optim.AdamW(sonda.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1)
    g = torch.Generator(device=dev).manual_seed(semente)
    n = T["h"].shape[0]
    curva, val, t0 = [], [], time.time()
    ema = None
    marcos = sorted({int(round(f * args.passos)) for f in np.linspace(0.1, 1.0, 10)} | {int(round(0.9 * args.passos))})
    usar_bf16 = dev == "cuda"
    for passo in range(args.passos):
        for gr in opt.param_groups:
            gr["lr"] = lr * agenda(passo, args.passos)
        idx = torch.randint(0, n, (args.lote,), generator=g, device=dev)
        h, mu, ls = T["h"][idx], T["mu"][idx], T["logstd"][idx]
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=usar_bf16):
            if tipo == "geradora":
                x = sonda.sample(h.unsqueeze(0).expand(args.amostras_treino, -1, -1))
            else:
                pred = sonda(h)
        if tipo == "geradora":
            perda = -modelo.energy_score(x.float(), mu, ls).mean()       # loss oficial (com alvo ruidoso, 100 sorteios)
        else:
            perda = ((pred.float() - mu) ** 2).sum(-1).mean()
        opt.zero_grad(set_to_none=True)
        perda.backward()
        torch.nn.utils.clip_grad_norm_(sonda.parameters(), 1.0)
        opt.step()
        v = float(perda)
        ema = v if ema is None else 0.98 * ema + 0.02 * v
        if passo % max(1, args.passos // 100) == 0 or passo == args.passos - 1:
            curva.append([passo, v, ema])
        if passo + 1 in marcos:
            sonda.eval()
            with torch.no_grad():
                if tipo == "geradora":
                    vv = es_validacao(sonda, V, ruido_val, eps_val)
                else:
                    vv = float(((sonda(V["h"]).float() - V["mu"]) ** 2).sum(-1).mean())
            sonda.train()
            val.append([passo + 1, vv])
    if dev == "cuda":
        torch.cuda.synchronize()
    seg = time.time() - t0
    v90 = [x[1] for x in val if x[0] == int(round(0.9 * args.passos))][0]
    v100 = val[-1][1]
    var = abs(v100 - v90) / max(abs(v100), 1e-12)
    ultimos = [c[1] for c in curva if c[0] >= 0.95 * args.passos]
    antes = [c[1] for c in curva if 0.9 * args.passos <= c[0] < 0.95 * args.passos]
    var_treino = abs(np.mean(ultimos) - np.mean(antes)) / max(abs(np.mean(ultimos)), 1e-12) if ultimos and antes else None
    return {"segundos": seg, "segundos_por_passo": seg / args.passos, "curva_treino": curva, "validacao": val,
            "val_90": v90, "val_100": v100, "var_rel_val_90_100": var,
            "var_rel_treino_90_95_vs_95_100": None if var_treino is None else float(var_treino), "estabilizada": bool(var < 0.01)}


@torch.no_grad()
def ridge(T, V, lambdas_rel, dev):
    """Forma fechada em float64 com λ escolhido na validação (λ = rel · traço(G)/dim)."""
    Hm = T["h"].double().mean(0)
    Ym = T["mu"].double().mean(0)
    G = torch.zeros(Hm.numel(), Hm.numel(), dtype=torch.float64, device=dev)
    C = torch.zeros(Hm.numel(), Ym.numel(), dtype=torch.float64, device=dev)
    for i in range(0, T["h"].shape[0], 32768):
        hc = T["h"][i:i + 32768].double() - Hm
        G += hc.T @ hc
        C += hc.T @ (T["mu"][i:i + 32768].double() - Ym)
    esc = float(torch.trace(G)) / G.shape[0]
    eye = torch.eye(G.shape[0], dtype=torch.float64, device=dev)
    res = []
    melhor = None
    for r in lambdas_rel:
        W = torch.linalg.solve(G + r * esc * eye, C)
        pv = (V["h"].double() - Hm) @ W + Ym
        mse = float(((pv - V["mu"].double()) ** 2).sum(-1).mean())
        res.append([r, mse])
        if melhor is None or mse < melhor[1]:
            melhor = (r, mse, W)
    W = melhor[2]
    return (lambda h: ((h.double() - Hm) @ W + Ym).float()), {"grade_lambda_rel_mse_val": res, "lambda_rel": melhor[0],
                                                         "lambda_na_borda_da_grade": melhor[0] in (lambdas_rel[0], lambdas_rel[-1])}


# --------------------------------------------------------------------------------------------- avaliação
@torch.no_grad()
def avaliar(nome, E, ae, n_amostras, n_decod, pedaco, semente, dev, cab=None, preditor=None, pedaco_dec=4096):
    """Métricas por posição. Cabeças geradoras: ruído e alvos ruidosos fixos por (semente, pedaço) = pareados."""
    P = E["h"].shape[0]
    out = {k: torch.zeros(P, device=dev) for k in
           ("es_ruidoso", "es_mu", "sse_media", "acc_tok_media", "acc_bloco_media", "acc_tok_amostra", "acc_bloco_amostra",
            "dist_sigma_media")}
    D = E["mu"].shape[1]
    for c, i in enumerate(range(0, P, pedaco)):
        sl = slice(i, i + pedaco)
        h, mu, sig, y = E["h"][sl], E["mu"][sl], torch.exp(E["logstd"][sl]), E["blocos"][sl]
        p = h.shape[0]
        g = torch.Generator(device=dev).manual_seed(semente * 100003 + c)
        ruido = torch.rand((p, n_amostras, 64), generator=g, device=dev) - 0.5
        eps = torch.randn((p, 100, D), generator=g, device=dev)
        alvo = mu[:, None] + sig[:, None] * eps
        if cab is not None:
            X = amostrar_com_ruido(cab, h, ruido).float()                        # (p, N, D)
            m = X.mean(1)
            out["es_ruidoso"][sl] = energy_score(X, alvo)
            out["es_mu"][sl] = energy_score(X, mu[:, None])
            ta = decodificar_argmax(ae, X[:, :n_decod].reshape(-1, D), pedaco_dec).reshape(p, n_decod, K)
            ac = ta == y[:, None]
            out["acc_tok_amostra"][sl] = ac.float().mean((1, 2))
            out["acc_bloco_amostra"][sl] = ac.all(-1).float().mean(1)
        else:
            m = preditor(h).float()
            out["es_ruidoso"][sl] = torch.cdist(m[:, None], alvo).mean((1, 2))
            out["es_mu"][sl] = (m - mu).norm(dim=-1)
        out["sse_media"][sl] = ((m - mu) ** 2).sum(-1)
        out["dist_sigma_media"][sl] = (((m - mu) / sig) ** 2).mean(-1).sqrt()
        tm = decodificar_argmax(ae, m, pedaco_dec)
        acm = tm == y
        out["acc_tok_media"][sl] = acm.float().mean(-1)
        out["acc_bloco_media"][sl] = acm.all(-1).float()
        if cab is None:
            out["acc_tok_amostra"][sl] = out["acc_tok_media"][sl]
            out["acc_bloco_amostra"][sl] = out["acc_bloco_media"][sl]
    return {k: v.cpu().numpy().astype(np.float64) for k, v in out.items()}


# ------------------------------------------------------------------------------------------- estatística
class Boot:
    """Bootstrap sobre documentos com somas por documento (estatísticas = razões de somas)."""

    def __init__(self, docs: np.ndarray, n: int, semente: int = 0):
        self.u, self.inv = np.unique(docs, return_inverse=True)
        rng = np.random.default_rng(semente)
        self.amostras = rng.integers(0, len(self.u), size=(n, len(self.u)))
        self.cont = np.bincount(self.inv, minlength=len(self.u)).astype(np.float64)
        # pesos: quantas vezes cada documento entra em cada reamostra
        self.W = np.zeros((n, len(self.u)))
        for r in range(n):
            np.add.at(self.W[r], self.amostras[r], 1)

    def somas(self, v):
        return np.bincount(self.inv, weights=v, minlength=len(self.u))

    def media(self, v):
        s = self.somas(v)
        est = (self.W @ s) / (self.W @ self.cont)
        return {"media": float(v.mean()), "ic95": [float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5))]}

    def razao(self, a, b):
        sa, sb = self.somas(a), self.somas(b)
        est = (self.W @ sa) / (self.W @ sb)
        return {"razao": float(a.sum() / b.sum()), "ic95": [float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5))]}

    def r2(self, sse, sst):
        s1, s2 = self.somas(sse), self.somas(sst)
        est = 1 - (self.W @ s1) / (self.W @ s2)
        return {"r2": float(1 - sse.sum() / sst.sum()), "ic95": [float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5))]}

    def dif_r2(self, sse_a, sse_b, sst):
        s1, s2, s3 = self.somas(sse_a), self.somas(sse_b), self.somas(sst)
        den = self.W @ s3
        est = (self.W @ s2 - self.W @ s1) / den                # R²_a − R²_b
        return {"dif": float((sse_b.sum() - sse_a.sum()) / sst.sum()),
                "ic95": [float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5))]}


def por_doc(docs, met):
    u = np.unique(docs)
    return {int(d): {k: float(v[docs == d].mean()) for k, v in met.items()} | {"n": int((docs == d).sum())} for d in u}


# ------------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", default="m")
    ap.add_argument("--saida", required=True)
    ap.add_argument("--rapido", action="store_true", help="teste: poucos docs, poucos passos")
    ap.add_argument("--cache-dir", default=None, help="cache do huggingface_hub (padrão: HF_HOME)")
    ap.add_argument("--parquet", default=None, help="parquet local do WikiText-103 train (pula o download)")
    ap.add_argument("--docs-aval", type=int, default=160)
    ap.add_argument("--docs-val", type=int, default=150)
    ap.add_argument("--docs-treino", type=int, default=3150)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--lote-docs", type=int, default=32)
    ap.add_argument("--passos", type=int, default=2500)
    ap.add_argument("--lote", type=int, default=512)
    ap.add_argument("--amostras-treino", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--lr-mlp", type=float, default=1e-3)
    ap.add_argument("--largura-mlp", type=int, default=2048)
    ap.add_argument("--blocos", type=int, nargs="*", default=[], help="r3: cabeças retreinadas (vazio = nenhuma)")
    ap.add_argument("--amostras-aval", type=int, default=64)
    ap.add_argument("--decod-amostras", type=int, default=16)
    ap.add_argument("--val-pos", type=int, default=2048)
    ap.add_argument("--pedaco-aval", type=int, default=512)
    ap.add_argument("--teste-por-doc", type=int, default=16)
    ap.add_argument("--n-bootstrap", type=int, default=2000)
    ap.add_argument("--semente", type=int, default=0)
    args = ap.parse_args()
    if args.rapido:
        args.docs_aval, args.docs_val, args.docs_treino = 4, 4, 24
        args.passos, args.lote, args.amostras_aval, args.decod_amostras = 10, 32, 16, 4
        args.val_pos, args.n_bootstrap, args.lote_docs = 128, 200, 4
    t0 = time.time()
    tempos = {}
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.semente)

    # ---------------- dados
    if args.parquet:
        caminho = args.parquet
    else:
        caminho = dados.baixar(dados.ARQ_TREINO, args.cache_dir)
    paginas = dados.ler_paginas(caminho)
    teste = dados.documentos_teste()
    div = dados.dividir(paginas, teste, args.docs_aval, args.docs_val, args.docs_treino, semente=args.semente)
    vaz = dados.checar_vazamento(paginas, div, teste)
    tempos["dados"] = time.time() - t0
    print("divisão:", {k: (len(v) if isinstance(v, list) else v) for k, v in div.items()}, vaz, flush=True)

    # ---------------- modelo e extração
    tok = carregar_tokenizer(args.modelo)
    modelo = carregar_calm(args.modelo, device=dev)
    modelo.eval()
    ae, oficial = modelo.ae_model, modelo.generative_head
    for p in modelo.parameters():
        p.requires_grad_(False)
    t1 = time.time()
    tempos["carga_modelo"] = t1 - t0 - tempos["dados"]
    A = extrair_docs(modelo, tok, paginas, div["aval"], args.max_tokens, args.lote_docs, dev)
    V = extrair_docs(modelo, tok, paginas, div["val"], args.max_tokens, args.lote_docs, dev)
    T = extrair_docs(modelo, tok, paginas, div["treino"], args.max_tokens, args.lote_docs, dev)
    Te = extrair_posicoes_teste(modelo, tok, args.teste_por_doc, dev, max_docs=4 if args.rapido else None)
    if dev == "cuda":
        torch.cuda.synchronize()
    tempos["extracao"] = time.time() - t1
    tamanhos = {"aval": int(A["h"].shape[0]), "val": int(V["h"].shape[0]), "treino": int(T["h"].shape[0]),
                "teste_r1F": int(Te["h"].shape[0]), "docs_aval_usados": int(len(torch.unique(A["doc"]))),
                "docs_val_usados": int(len(torch.unique(V["doc"]))), "docs_treino_usados": int(len(torch.unique(T["doc"])))}
    print("posições:", tamanhos, f"extração {tempos['extracao']:.0f}s", flush=True)
    modelo.transformer = None                       # libera o backbone (só cabeça + autoencoder daqui em diante)
    if dev == "cuda":
        torch.cuda.empty_cache()
    Vs = {k: V[k][:args.val_pos] for k in ("h", "mu", "logstd")}
    gv = torch.Generator(device=dev).manual_seed(777)
    ruido_val = torch.rand((Vs["h"].shape[0], 16, 64), generator=gv, device=dev) - 0.5
    eps_val = torch.randn((Vs["h"].shape[0], 16, Vs["mu"].shape[1]), generator=gv, device=dev)

    # ---------------- guarda 1 e 3: cabeça oficial nas posições do r1_F (teste), pelo mesmo extrator
    t2 = time.time()
    met_te = avaliar("oficial_teste", Te, ae, 64, 64, args.pedaco_aval, args.semente + 1, dev, cab=oficial)
    Te_d = {"h": Te["h_desl"], "blocos": Te["blocos_desl"]}
    Te_d["mu"], Te_d["logstd"] = encoder_mu_logstd(ae, Te_d["blocos"])
    met_te_d = avaliar("oficial_teste_deslocado", Te_d, ae, 16, 16, args.pedaco_aval, args.semente + 1, dev, cab=oficial)
    docs_te = Te["doc"].cpu().numpy()
    bt = Boot(docs_te, args.n_bootstrap)
    acc_te = bt.media(met_te["acc_tok_amostra"])
    acc_desl = float(met_te_d["acc_tok_amostra"].mean())
    guarda1 = {"acc_tok_amostra_oficial_teste": acc_te, "referencia_r1F": R1F_ACC_TOK_AMOSTRA,
               "r1F_dentro_do_ic": bool(acc_te["ic95"][0] <= R1F_ACC_TOK_AMOSTRA <= acc_te["ic95"][1]),
               "acc_tok_deslocado_h_j": acc_desl, "deslocado_menor_que_1_3": bool(acc_desl < acc_te["media"] / 3),
               "acc_tok_media64_oficial_teste": float(met_te["acc_tok_media"].mean())}
    if args.modelo == "m":
        guarda1["passa"] = bool(guarda1["r1F_dentro_do_ic"] and guarda1["deslocado_menor_que_1_3"])
    else:                                           # r3: a referência r1_F é do M; no XL só o deslocamento vale
        guarda1["passa"] = bool(guarda1["deslocado_menor_que_1_3"])
    print("guarda 1:", guarda1, flush=True)
    tempos["guarda_alinhamento"] = time.time() - t2

    # ---------------- sondas
    sst_mu = T["mu"].mean(0)
    resultados_treino, aval = {}, {}
    t3 = time.time()
    pred_ridge, info_ridge = ridge(T, V, [1e-5, 1e-4, 1e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0, 3.0, 10.0, 100.0], dev)
    resultados_treino["ridge"] = info_ridge | {"segundos": time.time() - t3}
    print("ridge:", info_ridge, flush=True)

    mlp = SondaMLP(T["h"].shape[1], T["mu"].shape[1], args.largura_mlp).to(dev)
    resultados_treino["mlp"] = treinar(mlp, "mlp", T, Vs, modelo, args, dev, args.semente + 11) | {"parametros": n_param(mlp)}
    mlp.eval()
    print("mlp:", {k: v for k, v in resultados_treino["mlp"].items() if k not in ("curva_treino",)}, flush=True)

    classe = type(oficial)
    cfg = modelo.config
    cabecas = {}
    for nb in args.blocos:
        nome = f"cabeca_{nb}blocos"
        cab = nova_cabeca(classe, nb, cfg.hidden_size, cfg.latent_size, cfg.noise_size, dev)
        resultados_treino[nome] = treinar(cab, "geradora", T, Vs, modelo, args, dev, args.semente + 100 + nb,
                                          ruido_val, eps_val) | {"parametros": n_param(cab), "blocos": nb,
                                                                 "multiplo_do_oficial": n_param(cab) / n_param(oficial)}
        cab.eval()
        cabecas[nome] = cab
        r = resultados_treino[nome]
        print(nome, {k: r[k] for k in ("parametros", "segundos", "val_90", "val_100", "var_rel_val_90_100")}, flush=True)
    val_oficial = es_validacao(oficial, Vs, ruido_val, eps_val)
    tempos["treino"] = time.time() - t3

    # ---------------- avaliação (mesmas posições, mesmo ruído)
    t4 = time.time()
    aval["oficial"] = avaliar("oficial", A, ae, args.amostras_aval, args.decod_amostras, args.pedaco_aval, args.semente, dev, cab=oficial)
    for nome, cab in cabecas.items():
        aval[nome] = avaliar(nome, A, ae, args.amostras_aval, args.decod_amostras, args.pedaco_aval, args.semente, dev, cab=cab)
    aval["ridge"] = avaliar("ridge", A, ae, 1, 1, args.pedaco_aval, args.semente, dev, preditor=pred_ridge)
    aval["mlp"] = avaliar("mlp", A, ae, 1, 1, args.pedaco_aval, args.semente, dev, preditor=mlp)
    tempos["avaliacao"] = time.time() - t4

    # ---------------- análise
    docs = A["doc"].cpu().numpy()
    sst = ((A["mu"] - sst_mu) ** 2).sum(-1).cpu().numpy().astype(np.float64)
    bs = Boot(docs, args.n_bootstrap)
    resumo = {}
    for nome, m in aval.items():
        resumo[nome] = {"es_ruidoso": bs.media(m["es_ruidoso"]), "es_mu": bs.media(m["es_mu"]),
                        "r2_media": bs.r2(m["sse_media"], sst),
                        "acc_tok_media": bs.media(m["acc_tok_media"]), "acc_bloco_media": bs.media(m["acc_bloco_media"]),
                        "acc_tok_amostra": bs.media(m["acc_tok_amostra"]), "acc_bloco_amostra": bs.media(m["acc_bloco_amostra"]),
                        "dist_sigma_media_mediana": float(np.median(m["dist_sigma_media"]))}
    nb_max, nb_min = (max(args.blocos), min(args.blocos)) if args.blocos else (0, 0)
    c_max, c_1 = f"cabeca_{nb_max}blocos", f"cabeca_{nb_min}blocos"
    of = aval["oficial"]
    comp = {}
    for nome in cabecas:
        comp[f"es_{nome}_sobre_oficial"] = bs.razao(aval[nome]["es_ruidoso"], of["es_ruidoso"])
    for nome in cabecas:
        if nome != c_1:
            comp[f"es_{nome}_sobre_{c_1}"] = bs.razao(aval[nome]["es_ruidoso"], aval[c_1]["es_ruidoso"])
    comp["r2_mlp_menos_ridge"] = bs.dif_r2(aval["mlp"]["sse_media"], aval["ridge"]["sse_media"], sst)
    comp["r2_mlp_menos_oficial_media64"] = bs.dif_r2(aval["mlp"]["sse_media"], of["sse_media"], sst)
    sondas_media = ["ridge", "mlp"] + list(cabecas)
    melhor = max(sondas_media, key=lambda s: aval[s]["acc_bloco_media"].mean())
    comp["melhor_sonda_media"] = melhor
    for s in sondas_media:
        comp[f"acc_bloco_media_{s}_menos_oficial_media64"] = bs.media(aval[s]["acc_bloco_media"] - of["acc_bloco_media"])
        comp[f"acc_tok_media_{s}_menos_oficial_media64"] = bs.media(aval[s]["acc_tok_media"] - of["acc_tok_media"])
    comp["acc_bloco_media_mlp_menos_oficial_amostra"] = bs.media(aval["mlp"]["acc_bloco_media"] - of["acc_bloco_amostra"])

    # guardas
    es_te = float(met_te["es_ruidoso"].mean())
    es_av = float(of["es_ruidoso"].mean())
    guardas = {
        "1_alinhamento": guarda1,
        "2_vazamento": vaz | {"passa": bool(all(v == 0 for v in vaz.values()))},
        "3_memorizacao": {"es_oficial_aval_train": es_av, "es_oficial_teste": es_te, "delta_rel": (es_av - es_te) / es_te,
                          "passa": bool(abs(es_av - es_te) / es_te < 0.05)},
        "4_curvas": {n: {"var_rel_val_90_100": r["var_rel_val_90_100"], "estabilizada": r["estabilizada"]}
                     for n, r in resultados_treino.items() if "estabilizada" in r},
        "5_tempo": {"segundos_total": time.time() - t0, "passa": bool(time.time() - t0 <= 15 * 60)},
    }
    cabecas_estaveis = all(resultados_treino[n]["estabilizada"] for n in cabecas)   # r3: True sem cabeças
    guardas["4_curvas"]["passa"] = bool(cabecas_estaveis and resultados_treino["mlp"]["estabilizada"])

    # previsões e veredito
    r_max_of = comp.get(f"es_{c_max}_sobre_oficial", {"razao": float("nan"), "ic95": [float("nan")] * 2})
    r_max_1 = comp.get(f"es_{c_max}_sobre_{c_1}", {"razao": 1.0, "ic95": [1.0, 1.0]})
    d_r2 = comp["r2_mlp_menos_ridge"]
    d_melhor = comp[f"acc_bloco_media_{melhor}_menos_oficial_media64"]
    d_mlp = comp["acc_bloco_media_mlp_menos_oficial_media64"]
    lim = {"1_es_maior_nao_melhor_que_oficial_por_mais_de_2pc": bool(r_max_of["razao"] >= 0.98),
           "2_r2_mlp_menos_ridge_menor_0_03": bool(d_r2["dif"] < 0.03),
           "3_acc_bloco_melhor_sonda_le_oficial_mais_1pp": bool(d_melhor["media"] <= 0.01)}
    garg = {"a_cabeca_maior_melhora_5pc_sobre_1x_e_chega_a_2pc_da_oficial":
            bool(r_max_1["razao"] <= 0.95 and r_max_1["ic95"][1] < 1.0 and r_max_of["razao"] <= 1.02),
            "b_mlp_acc_bloco_mais_3pp_ic_exclui_0": bool(d_mlp["media"] >= 0.03 and d_mlp["ic95"][0] > 0)}
    if not guarda1["passa"] or not guardas["2_vazamento"]["passa"]:
        veredito = "invalido (guarda 1 ou 2 falhou)"
    elif not cabecas:
        veredito = "so_sondas (r3: sem cabeças retreinadas; previsões do r2 não se aplicam)"
    elif any(garg.values()):
        veredito = "gargalo_na_cabeca" + ("" if guardas["4_curvas"]["passa"] else " (curvas não estabilizadas)")
    elif not cabecas_estaveis:
        veredito = "subtreinado"
    elif all(lim.values()):
        veredito = "limite_no_h"
    else:
        veredito = "inconclusivo"
    tempos["total"] = time.time() - t0
    res = {"veredito": veredito, "previsao_limite_no_h": lim, "previsao_gargalo_na_cabeca": garg,
           "por_braco": resumo, "comparacoes": comp, "guardas": guardas, "es_validacao_oficial": val_oficial,
           "tamanhos": tamanhos, "tempos_s": tempos,
           "parametros": {"oficial": n_param(oficial), **{n: resultados_treino[n]["parametros"] for n in resultados_treino
                                                           if "parametros" in resultados_treino[n]}}}
    print(json.dumps({k: res[k] for k in ("veredito", "previsao_limite_no_h", "previsao_gargalo_na_cabeca", "tempos_s", "parametros")},
                     indent=1), flush=True)
    for nome, r in resumo.items():
        print(f"{nome:18s} ES {r['es_ruidoso']['media']:.4f} R2 {r['r2_media']['r2']:.4f} "
              f"accB_media {r['acc_bloco_media']['media']:.4f} accT_media {r['acc_tok_media']['media']:.4f} "
              f"accT_amostra {r['acc_tok_amostra']['media']:.4f}", flush=True)
    salvar_json(Path(args.saida), {
        "meta": metadados(f"r3 E-escala-cabeca-XL: sonda h→z (ridge, MLP, oficial) no {args.modelo} (cópia do r2 H-sonda)",
                          revisao_hf={"modelo": revisao_checkpoint(args.modelo), "autoencoder": revisao_checkpoint("autoencoder")},
                          dispositivo=dev, segundos_total=tempos["total"],
                          pico_memoria_gpu_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2) if dev == "cuda" else None),
        "config": {**vars(args), "fonte": f"{dados.REPO}:{dados.ARQ_TREINO}", "parquet_usado": str(caminho),
                   "par": "h[j−1] (estados_ocultos, BOS, max_tokens) → μ do encoder do bloco j; todos os j = 1..nb−1",
                   "es": "E||X−y|| − ½E_{i≠j}||X_i−X_j||, y = μ+σε (100 sorteios fixos por posição); menor é melhor; "
                         "pontuais: E||ẑ−y||",
                   "treino_geradoras": "−modelo.energy_score (loss oficial, β=1, 100 alvos ruidosos), AdamW β(0,9;0,95) wd 0,1, "
                                       "aquecimento 5% + cosseno até 10%, clip 1, bf16",
                   "r2": "1 − ΣSSE/ΣSST nas 128 dims, SST em torno da média de μ no treino",
                   "bootstrap": "sobre documentos da avaliação, estatísticas como razão de somas"},
        "divisao": {k: v for k, v in div.items()}, "resumo": res, "treino": resultados_treino,
        "por_documento": {n: por_doc(docs, m) for n, m in aval.items()},
        "sst_por_documento": {int(d): float(sst[docs == d].sum()) for d in np.unique(docs)},
        "media_mu_treino": sst_mu.cpu().tolist(),
        "guarda_teste_por_documento": por_doc(docs_te, met_te)})
    print("salvo em", args.saida, f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
