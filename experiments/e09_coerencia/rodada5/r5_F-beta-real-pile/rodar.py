"""r5_F-beta-real-pile — etapa Spark (N1, treino curto, CONDICIONAL). Ver PLANO.md.

Continua a cabeça OFICIAL do CALM-M (backbone congelado) por 2000 passos no Pile (shard partial-train/0000, não visto pela
cabeça) em dois braços que só diferem no β do energy score: β=1 (perda oficial) e β=0,25. Mesmo lr (1e-5), mesma semente,
mesmos lotes e mesmo ruído (gerador semeado igual nos dois braços), mesma arquitetura, AdamW/aquecimento/clip/autocast do
r4_F-dominio-continuacao (cópia em base_r4.py, sem alteração).
Paridade (C-subtreino): Δforward oficial × nosso laço (β=1) < 1%; hash das duas cópias no passo 0 idêntico ao da oficial.
Avaliação (fp32), as três cabeças (oficial, β=1, β=0,25), com o MESMO ruído por posição:
  (1) vazamento reverso: 64 amostras decodificadas em 60 posições abertas do r4_C-vazamento-reverso (seleção do controle
      do validador: estrato "aberta", cauda reproduzível, default_rng(1).choice 60) → blocos gravados; a pontuação Pythia-1b
      é feita na 3050 por pontuar.py;
  (2) cobertura n=128 nas 610 posições holdout do r4_E-cobertura (N amostras por posição; estimador hipergeométrico
      1 − C(N−k,128)/C(N,128), k = acertos do bloco verdadeiro);
  (3) guardas: ES e BrierLM aproximado (avaliar do base_r4) no WikiText teste (posicoes_wikitext(por_doc=8)) e no holdout
      do Pile (125 docs × 4); curva de validação ES (β=1 e β=0,25) no Pile.
Condição: só treina se --condicao apontar para o JSON final do r5_F-beta-pequeno-16k com veredito "PASSA…" (ou --forcar).
Uso: python3 rodar.py --saida X.json --condicao C.json [--rapido] [--forcar] [--passos 2000]
"""
from __future__ import annotations

import argparse
import copy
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
import base_r4 as BR  # noqa: E402  (cópia do rodar.py do r4_F-dominio-continuacao)
from amostrador_lm import preparar_cauda  # noqa: E402
from posicoes import posicoes_wikitext  # noqa: E402
import posicoes_c  # noqa: E402
import posicoes_holdout  # noqa: E402

from calm_t6.brier import decodificar_argmax  # noqa: E402
from calm_t6.registro import metadados, salvar_json  # noqa: E402
from calm_t6.upstream import carregar_calm, carregar_tokenizer, revisao_checkpoint  # noqa: E402

K, N_ALVOS = BR.K, BR.N_ALVOS
BRACOS = {"b1": 1.0, "b025": 0.25}


def perda_es_beta(x, mu, ls, eps, beta):
    """−energy score com expoente β (2·E‖X−y‖^β − E_{i≠j}‖X_i−X_j‖^β). β=1 → base_r4.perda_es (idêntico)."""
    if beta == 1.0:
        return BR.perda_es(x, mu, ls, eps)
    n = x.shape[1]
    D = torch.cdist(x, x)
    eye = torch.eye(n, device=x.device, dtype=x.dtype)
    dxx = (((D + eye) ** beta) * (1 - eye)).sum((1, 2)) / (n * (n - 1))
    y = mu[:, None] + torch.exp(ls)[:, None] * eps
    dxy = (torch.cdist(x, y) ** beta).mean((1, 2))
    return 2 * dxy - dxx


@torch.no_grad()
def es_val_beta(cab, V, ruido, eps, beta):
    cab.eval()
    x = BR.amostrar_com_ruido(cab, V["h"], ruido).float()
    return float((perda_es_beta(x, V["mu"], V["logstd"], eps, beta) / 2).mean())


def treinar_beta(cab, T, V, args, dev, beta, rotulo):
    """= base_r4.treinar (sem marcos/timebox), com a perda de expoente β. Lotes e ruído do gerador semeado em semente+4242:
    IDÊNTICOS entre os braços."""
    cab.train()
    for p in cab.parameters():
        p.requires_grad_(True)
    opt = torch.optim.AdamW(cab.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1)
    g = torch.Generator(device=dev).manual_seed(args.semente + 4242)
    n, D = T["h"].shape[0], T["mu"].shape[1]
    gv = torch.Generator(device=dev).manual_seed(777)
    ruido_v = torch.rand((V["h"].shape[0], 16, cab.noise_size), generator=gv, device=dev) - 0.5
    eps_v = torch.randn((V["h"].shape[0], N_ALVOS, D), generator=gv, device=dev)
    pval = sorted(set([0] + [int(round(f * args.passos)) for f in np.linspace(0.1, 1.0, 10)]))
    usar_bf16 = dev == "cuda"
    curva, val, t0, ema = [], [], time.time(), None
    for passo in range(args.passos):
        if passo in pval:
            val.append([passo, es_val_beta(cab, V, ruido_v, eps_v, 1.0), es_val_beta(cab, V, ruido_v, eps_v, 0.25)])
            cab.train()
        fator = min(1.0, (passo + 1) / max(1, args.aquecimento))
        for gr in opt.param_groups:
            gr["lr"] = args.lr * fator
        idx = torch.randint(0, n, (args.lote,), generator=g, device=dev)
        ruido = torch.rand((args.lote, args.amostras_treino, cab.noise_size), generator=g, device=dev) - 0.5
        eps = torch.randn((args.lote, N_ALVOS, D), generator=g, device=dev)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=usar_bf16):
            x = BR.amostrar_com_ruido(cab, T["h"][idx], ruido)
        perda = perda_es_beta(x.float(), T["mu"][idx], T["logstd"][idx], eps, beta).mean()
        opt.zero_grad(set_to_none=True)
        perda.backward()
        torch.nn.utils.clip_grad_norm_(cab.parameters(), 1.0)
        opt.step()
        v = float(perda)
        ema = v if ema is None else 0.98 * ema + 0.02 * v
        if passo % max(1, args.passos // 200) == 0:
            curva.append([passo, v, ema])
    cab.eval()
    val.append([args.passos, es_val_beta(cab, V, ruido_v, eps_v, 1.0), es_val_beta(cab, V, ruido_v, eps_v, 0.25)])
    for p in cab.parameters():
        p.requires_grad_(False)
    if dev == "cuda":
        torch.cuda.synchronize()
    seg = time.time() - t0
    print(f"[{rotulo}] {args.passos} passos em {seg:.0f}s; val {val[0]} → {val[-1]}", flush=True)
    return {"beta": beta, "segundos": seg, "passos": args.passos, "lr": args.lr, "curva_treino": curva,
            "validacao_es_beta1_beta025": val, "tokens_vistos": int(args.passos * args.lote * K)}


def posicoes_vazamento(tl, n_pos, rapido):
    """Seleção do controle do validador da R4 (r4_C-vazamento-reverso/_validacao_metrica/controle.py) com NPOS = n_pos."""
    itens, h = posicoes_c.carregar_conferido(tl)
    pos = []
    for it in itens:
        ids = it["ids"]
        dec = lambda k, ids=ids: tl.decode(ids[:k], skip_special_tokens=True, clean_up_tokenization_spaces=False)
        for j, est in zip(it["posicoes"], it["estratos"]):
            if est != "aberta":
                continue
            cauda, ic = preparar_cauda(tl, ids[:4 * j], dec)
            if cauda is None:
                continue
            pos.append({"doc": it["doc"], "j": j, "ids": ids})
    rng = np.random.default_rng(1)
    pos = [pos[i] for i in sorted(rng.choice(len(pos), n_pos, replace=False))]
    if rapido:
        pos = pos[:4]
    for p in pos:
        p["ctx"] = tl.decode(p["ids"][:4 * p["j"]], skip_special_tokens=True, clean_up_tokenization_spaces=False)
        p["verdadeiro"] = list(p["ids"][4 * p["j"]:4 * p["j"] + 4])
    return pos, h


@torch.no_grad()
def amostras_vazamento(modelo, cabs, pos, n, dev, pedaco_dec=4096):
    """Por posição: h do backbone, MESMO ruído para as três cabeças (gerador semeado em 7000 + doc, como no r4), argmax."""
    ae, D = modelo.ae_model, modelo.config.latent_size
    out = {b: [] for b in cabs}
    for p in pos:
        ids = torch.tensor([p["ids"]], device=dev)
        h = BR.estados_ocultos(modelo, ids)[0].float()[[p["j"] - 1]]
        g = torch.Generator(device=dev).manual_seed(7000 + p["doc"] * 1000 + p["j"])
        ruido = torch.rand((1, n, cabs["oficial"].noise_size), generator=g, device=dev) - 0.5
        for b, cab in cabs.items():
            X = BR.amostrar_com_ruido(cab, h, ruido).float()
            out[b].append(decodificar_argmax(ae, X.reshape(-1, D), pedaco_dec).reshape(n, K).cpu().tolist())
    return out


def cob_hiper(k, N, n=128):
    """P(≥1 acerto em n sorteios sem reposição de N amostras com k acertos) = 1 − C(N−k, n)/C(N, n)."""
    if k == 0:
        return 0.0
    if N - k < n:
        return 1.0
    return 1.0 - math.exp(math.lgamma(N - k + 1) - math.lgamma(N - k - n + 1) - math.lgamma(N + 1) + math.lgamma(N - n + 1))


@torch.no_grad()
def cobertura(modelo, cabs, itens, N, dev, pedaco_dec=4096):
    ae, D = modelo.ae_model, modelo.config.latent_size
    linhas = []
    for it in itens:
        ids = torch.tensor([it["ids"]], device=dev)
        h = BR.estados_ocultos(modelo, ids)[0].float()
        js = it["posicoes"]
        hsel = h[[j - 1 for j in js]]
        y = torch.tensor(np.asarray(it["ids"]).reshape(-1, K)[js], device=dev)
        g = torch.Generator(device=dev).manual_seed(it["doc"])
        ruido = torch.rand((len(js), N, cabs["oficial"].noise_size), generator=g, device=dev) - 0.5
        acertos = {}
        for b, cab in cabs.items():
            X = BR.amostrar_com_ruido(cab, hsel, ruido).float()
            Tt = decodificar_argmax(ae, X.reshape(-1, D), pedaco_dec).reshape(len(js), N, K)
            acertos[b] = (Tt == y[:, None]).all(-1).sum(1).cpu().tolist()
        for i, j in enumerate(js):
            linhas.append({"doc": it["doc"], "j": j, **{f"k_{b}": int(acertos[b][i]) for b in cabs},
                           **{f"cob128_{b}": cob_hiper(int(acertos[b][i]), N) for b in cabs}})
    return linhas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--saida", required=True)
    ap.add_argument("--condicao", default=None, help="JSON final do r5_F-beta-pequeno-16k (veredito PASSA…)")
    ap.add_argument("--forcar", action="store_true", help="ignora a condição (só teste)")
    ap.add_argument("--rapido", action="store_true")
    ap.add_argument("--modelo", default="m")
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--docs-treino", type=int, default=4000)
    ap.add_argument("--docs-val", type=int, default=100)
    ap.add_argument("--holdout-docs", type=int, default=125)
    ap.add_argument("--holdout-por-doc", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--lote-docs", type=int, default=32)
    ap.add_argument("--passos", type=int, default=2000)
    ap.add_argument("--lote", type=int, default=512)
    ap.add_argument("--amostras-treino", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--aquecimento", type=int, default=100)
    ap.add_argument("--semente", type=int, default=0)
    ap.add_argument("--n-aval", type=int, default=512)
    ap.add_argument("--por-doc", type=int, default=8)
    ap.add_argument("--n-vaz", type=int, default=64)
    ap.add_argument("--pos-vaz", type=int, default=60)
    ap.add_argument("--n-cob", type=int, default=1024)
    ap.add_argument("--n-bootstrap", type=int, default=2000)
    ap.add_argument("--pedaco-dec", type=int, default=4096)
    args = ap.parse_args()
    if args.rapido:
        args.docs_treino, args.docs_val, args.holdout_docs, args.lote_docs = 24, 4, 4, 4
        args.passos, args.lote, args.n_aval, args.por_doc, args.n_cob, args.n_bootstrap = 20, 32, 64, 2, 128, 100
        args.pedaco_dec = 256
    t0 = time.time()
    saida = Path(args.saida)
    base = saida.with_suffix("")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    # ---------------- condição
    cond = {"arquivo": args.condicao, "forcar": args.forcar}
    if not args.forcar:
        vered = None
        if args.condicao and Path(args.condicao).exists():
            vered = json.load(open(args.condicao)).get("resultados", {}).get("veredito")
        cond["veredito_r5_F-beta-pequeno-16k"] = vered
        if not (vered or "").startswith("PASSA"):
            salvar_json(saida, {"meta": metadados("r5 F-beta-real-pile: NÃO APLICÁVEL (condição do r5_F-beta-pequeno-16k não cumprida "
                                                  "ou não verificável)", segundos_total=time.time() - t0),
                                "veredito": "nao_aplicavel", "condicao": cond})
            print("nao_aplicavel:", cond, flush=True)
            return
    torch.manual_seed(args.semente)
    tempos = {}
    tok = carregar_tokenizer(args.modelo)
    tr, va, hold, info_dados = BR.seqs_pile(tok, args.docs_treino, args.docs_val, args.holdout_docs, args.max_tokens, args.cache_dir)
    tempos["dados"] = time.time() - t0
    modelo = carregar_calm(args.modelo, device=dev)
    modelo.eval()
    for p in modelo.parameters():
        p.requires_grad_(False)
    ae, oficial = modelo.ae_model, modelo.generative_head
    # ---------------- paridade
    par = {"forward_oficial": BR.checagem_forward_oficial(modelo, tr[:4], dev), "hash_oficial": BR.hash_estado(oficial)}
    cabs = {"oficial": oficial, "b1": copy.deepcopy(oficial), "b025": copy.deepcopy(oficial)}
    par["hash_passo0"] = {b: BR.hash_estado(c) for b, c in cabs.items()}
    par["hash_passo0_identico"] = len(set(par["hash_passo0"].values())) == 1
    print("paridade:", par, flush=True)
    T = BR.extrair_pares(modelo, tr, args.lote_docs, dev)
    V = BR.extrair_pares(modelo, va, args.lote_docs, dev)
    itens_w = posicoes_wikitext(tok, por_doc=args.por_doc)
    if args.rapido:
        itens_w = itens_w[:3]
    E = BR.extrair_posicoes(modelo, itens_w, dev)
    Eh = BR.extrair_posicoes(modelo, BR.posicoes_holdout(hold, args.holdout_por_doc), dev)
    pos_vaz, h_vaz = posicoes_vazamento(tok, args.pos_vaz, args.rapido)
    itens_cob, h_cob = posicoes_holdout.carregar_conferido(tok)
    itens_cob = [it for it in itens_cob if it["posicoes"]]
    if args.rapido:
        itens_cob = itens_cob[:2]
    tempos["extracao"] = time.time() - t0 - tempos["dados"]
    # ---------------- treino dos dois braços (mesmos lotes/ruído)
    treinos = {}
    for b, beta in BRACOS.items():
        treinos[b] = treinar_beta(cabs[b], T, V, args, dev, beta, b)
        torch.save({"estado": {k: v.cpu() for k, v in cabs[b].state_dict().items()}, "passos": args.passos, "beta": beta},
                   Path(f"{base}_cabeca_{b}.pt"))
    tempos["treino"] = time.time() - t0 - tempos["dados"] - tempos["extracao"]
    # ---------------- avaliação
    t2 = time.time()
    vaz = amostras_vazamento(modelo, cabs, pos_vaz, args.n_vaz, dev, args.pedaco_dec)
    cob = cobertura(modelo, cabs, itens_cob, args.n_cob, dev, args.pedaco_dec)
    mu_treino = T["mu"].mean(0)
    sst_w, sst_h = BR.sst_de(E, mu_treino), BR.sst_de(Eh, mu_treino)
    av = lambda c, X: BR.avaliar(c, X, ae, args.n_aval, args.semente, dev, pedaco_dec=args.pedaco_dec)
    met = {(b, nome): av(cabs[b], X) for b in cabs for nome, X in (("wikitext", E), ("pile", Eh))}
    tempos["avaliacao"] = time.time() - t2
    # ---------------- estatística (cobertura e guardas; o vazamento é fechado na 3050)
    docs = np.array([l["doc"] for l in cob])
    bt = BR.Boot(docs, args.n_bootstrap)
    cv = {b: np.array([l[f"cob128_{b}"] for l in cob]) for b in cabs}
    cobres = {"cob128_media": {b: float(v.mean()) for b, v in cv.items()},
              "razao_b025_sobre_b1": bt.razao(cv["b025"], cv["b1"]), "razao_b025_sobre_oficial": bt.razao(cv["b025"], cv["oficial"]),
              "razao_b1_sobre_oficial": bt.razao(cv["b1"], cv["oficial"]), "posicoes": len(cob), "N": args.n_cob}
    guardas = {}
    for nome, docs_, sst in (("wikitext", E["doc"], sst_w), ("pile", Eh["doc"], sst_h)):
        guardas[nome] = {"b025_vs_b1": BR.comparar(met[("b025", nome)], met[("b1", nome)], docs_, sst, args.n_bootstrap),
                         "b025_vs_oficial": BR.comparar(met[("b025", nome)], met[("oficial", nome)], docs_, sst, args.n_bootstrap),
                         "b1_vs_oficial": BR.comparar(met[("b1", nome)], met[("oficial", nome)], docs_, sst, args.n_bootstrap),
                         "por_braco": {b: BR.resumo_braco(met[(b, nome)], sst) for b in cabs}}
    resumo_g = {nome: {"brierlm_rel_b025_b1": guardas[nome]["b025_vs_b1"]["brierlm_rel"],
                       "es_rel_b025_b1": guardas[nome]["b025_vs_b1"]["es_rel"]} for nome in guardas}
    tempos["total"] = time.time() - t0
    tam_ck = sum(Path(f"{base}_cabeca_{b}.pt").stat().st_size for b in BRACOS) / 1e9
    print(json.dumps({"cobertura": cobres, "guardas": resumo_g, "tempos": tempos}, indent=1, default=str)[:3000], flush=True)
    salvar_json(saida, {
        "meta": metadados("r5 F-beta-real-pile: β=0,25 × β=1 na cabeça do CALM-M, 2k passos no Pile (etapa Spark)",
                          revisao_hf={"modelo": revisao_checkpoint(args.modelo), "autoencoder": revisao_checkpoint("autoencoder")},
                          dispositivo=dev, segundos_total=tempos["total"],
                          pico_memoria_gpu_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2) if dev == "cuda" else None),
        "config": {**vars(args), "bracos": BRACOS, "precisao_avaliacao": "fp32", "precisao_treino": "autocast bf16, perda fp32",
                   "sha256_posicoes_vazamento": h_vaz, "sha256_posicoes_cobertura": h_cob, "dados": info_dados,
                   "ruido_vazamento": "gerador semeado em 7000 + 1000·doc + j: rand(1,n,noise)−½, igual nas 3 cabeças",
                   "ruido_cobertura": "gerador semeado em doc (como r4_E-cobertura), igual nas 3 cabeças",
                   "cobertura": "1 − C(N−k,128)/C(N,128) por posição; razão de somas, bootstrap por documento"},
        "condicao": cond, "paridade": par, "tempos_s": tempos, "treino": treinos, "checkpoints_gb": tam_ck,
        "checkpoints": [f"{base}_cabeca_{b}.pt" for b in BRACOS],
        "cobertura": cobres, "cobertura_por_posicao": cob, "guardas": guardas, "resumo_guardas": resumo_g,
        "vazamento_amostras": {"posicoes": [{k: p[k] for k in ("doc", "j", "ctx", "verdadeiro")} for p in pos_vaz],
                               "blocos": vaz}})
    print("salvo em", saida, f"({tempos['total']:.0f}s)")


if __name__ == "__main__":
    main()
