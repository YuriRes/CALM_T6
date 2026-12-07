"""r5_E-sonda-softmax-v2 (rodada 5, N1, Spark): o bloco é lido linearmente de h? (redesenho do r4_E-sonda-softmax-em-h)

Backbone CALM-M congelado. Sonda LINEAR softmax por posição k = 1..4, saída atada ao embedding do CALM (congelado):
logits_k = (W_k ẑ + b_k) Eᵀ + c. Treino no WikiText-103 TRAIN; convergência exigida pela CE de validação (docs do train
fora do treino); avaliação nas 1959 posições do WikiText-103 teste, as mesmas do p̂ oficial (r3_C-calibracao-orcamento-M).
Principal (sem piso): R_p = E[p_sonda(bloco)] / E[p̂_CALM]; Δ_k1 = CE_sonda(k1) − CE_Pythia(k1) só nas posições alinhadas.
Placebo: mesma sonda com rótulos embaralhados entre posições, mesmos passos (teto de tempo). Referência "acaso": só o viés c.
Uso: python3 rodar.py --saida X.json [--rapido] [--parquet P] [--calm-json J] [--timebox-min 5] [--timebox-placebo-min 2.5]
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
import torch.nn as nn

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import dados  # noqa: E402
from posicoes import documentos_teste, posicoes_wikitext  # noqa: E402

from calm_t6.brier import estados_ocultos  # noqa: E402
from calm_t6.registro import metadados, salvar_json  # noqa: E402
from calm_t6.upstream import carregar_calm, carregar_tokenizer, revisao_checkpoint  # noqa: E402

K = 4


class Sonda(nn.Module):
    def __init__(self, H, emb, log_unigrama, so_vies=False):
        super().__init__()
        self.so_vies = so_vies
        self.proj = nn.ModuleList([nn.Linear(H, H) for _ in range(K)])
        for p in self.proj:
            nn.init.normal_(p.weight, std=1.0 / math.sqrt(H))
            nn.init.zeros_(p.bias)
        self.register_buffer("emb", emb)
        self.vies = nn.Parameter(log_unigrama.clone())

    def forward(self, z):
        if self.so_vies:
            return self.vies.expand(z.shape[0], K, -1)
        return torch.stack([self.proj[k](z) @ self.emb.T + self.vies for k in range(K)], 1)


@torch.no_grad()
def extrair(modelo, seqs, lote_docs, dev):
    Hs, Bs = [], []
    for s in range(0, len(seqs), lote_docs):
        parte = seqs[s:s + lote_docs]
        ids = torch.tensor([x[1] for x in parte], device=dev)
        b, L = ids.shape
        h = estados_ocultos(modelo, ids)
        Hs.append(h.reshape(-1, h.shape[-1]).float())
        Bs.append(ids.reshape(b, L // K, K)[:, 1:].reshape(-1, K))
    return torch.cat(Hs), torch.cat(Bs)


@torch.no_grad()
def ce_por_k(sonda, Z, Y, pedaco=256):
    out = []
    for i in range(0, Z.shape[0], pedaco):
        lp = torch.log_softmax(sonda(Z[i:i + pedaco]).float(), -1)
        out.append(-lp.gather(-1, Y[i:i + pedaco, :, None])[..., 0])
    return torch.cat(out).cpu().numpy().astype(np.float64)


def treinar(sonda, Z, Y, Zva, Yva, args, dev, t_limite, passos_fixos=None, semente=0):
    """Treina até convergir (CE de validação estável) ou até t_limite. passos_fixos: placebo (para no nº de passos ou no tempo)."""
    opt = torch.optim.AdamW(sonda.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)
    g = torch.Generator(device=dev).manual_seed(semente)
    n = Z.shape[0]
    curva, val_curva, t0 = [], [], time.time()
    melhor, melhor_estado, sem_melhora, convergiu, motivo = float("inf"), None, 0, False, "max_passos"
    usar_bf16 = dev == "cuda"
    passo = 0
    maxp = passos_fixos or args.passos_max
    while passo < maxp:
        for gr in opt.param_groups:
            gr["lr"] = args.lr * min(1.0, (passo + 1) / 100)
        idx = torch.randint(0, n, (args.lote,), generator=g, device=dev)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=usar_bf16):
            lg = sonda(Z[idx])
        perda = nn.functional.cross_entropy(lg.float().reshape(-1, lg.shape[-1]), Y[idx].reshape(-1))
        opt.zero_grad(set_to_none=True)
        perda.backward()
        opt.step()
        passo += 1
        if passo % 50 == 0:
            curva.append([passo, float(perda)])
        if passos_fixos is None and passo % args.aval_cada == 0:
            sonda.eval()
            v = float(ce_por_k(sonda, Zva, Yva).mean())
            sonda.train()
            val_curva.append([passo, v, time.time() - t0])
            if v < melhor - args.tol_conv:
                sem_melhora = 0
            else:
                sem_melhora += 1
            if v < melhor:
                melhor, melhor_estado = v, copy.deepcopy({k: x for k, x in sonda.state_dict().items() if k != "emb"})
            if sem_melhora >= args.janelas_conv:
                convergiu, motivo = True, f"CE de validação melhorou < {args.tol_conv} em {args.janelas_conv} avaliações seguidas"
                break
        if time.time() > t_limite:
            motivo = "timebox"
            break
    if melhor_estado is not None:
        sonda.load_state_dict({**melhor_estado, "emb": sonda.emb}, strict=True)
    return {"passos": int(passo), "segundos": time.time() - t0, "curva_treino": curva, "curva_validacao": val_curva,
            "convergiu": bool(convergiu), "motivo_parada": motivo, "melhor_ce_val": None if melhor == float("inf") else melhor}


# ------------------------------------------------------------------------------------------------ Pythia (como na R4)
@torch.no_grad()
def logp_documento(modelo, tok, texto, janela, dev):
    enc = tok(texto, return_offsets_mapping=True)
    ids, offs = [tok.bos_token_id] + enc["input_ids"], [(0, 0)] + list(enc["offset_mapping"])
    n = len(ids)
    lp_alvo = np.full(n, np.nan)
    ini = 0
    while True:
        fim = min(n, ini + janela)
        x = torch.tensor([ids[ini:fim]], device=dev)
        lp = torch.log_softmax(modelo(x).logits[0].float(), -1)
        la = lp[:-1].gather(1, x[0, 1:, None])[:, 0].cpu().numpy()
        desde = 1 if ini == 0 else janela // 2
        lp_alvo[ini + desde:fim] = la[desde - 1:]
        if fim == n:
            break
        ini = fim - janela // 2 - 1 if fim - janela // 2 - 1 > ini else fim - 1
    return ids, offs, lp_alvo


def lp_trecho(dl, ini, fim):
    ids, offs, lp = dl
    if fim <= ini:
        return 0.0
    toks = [t for t in range(1, len(ids)) if offs[t][1] > ini and offs[t][0] < fim]
    return float(lp[toks].sum())


def fronteira(dl, c):
    _, offs, _ = dl
    return any(o[1] == c for o in offs[1:]) or any(o[0] == c for o in offs[1:])


def pythia_por_k(itens, tl, dev, janela=1024):
    """-> ce (P,K), alinhado_k (P,K), alinhado_bloco (P,), válido (P,)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-410m")
    lm = AutoModelForCausalLM.from_pretrained("EleutherAI/pythia-410m", torch_dtype=torch.float32).to(dev).eval()
    textos = documentos_teste()
    ce, al, alb, val = [], [], [], []
    for it in itens:
        d, ids = it["doc"], it["ids"]
        dec = lambda k: tl.decode(ids[:k], skip_special_tokens=True, clean_up_tokenization_spaces=False)
        prefixo = dec(len(ids))
        dl = logp_documento(lm, tok, prefixo + textos[d][len(prefixo):len(prefixo) + 40].split(" ")[0], janela, dev)
        for j in it["posicoes"]:
            cs = [dec(4 * j + k) for k in range(K + 1)]
            ok = textos[d].startswith(cs[-1]) and all(cs[k + 1].startswith(cs[k]) for k in range(K))
            if not ok:
                ce.append([np.nan] * K), al.append([False] * K), alb.append(False), val.append(False)
                continue
            pos = [len(c) for c in cs]
            lps = [lp_trecho(dl, pos[0], pos[k]) for k in range(K + 1)]
            ce.append([-(lps[k + 1] - lps[k]) for k in range(K)])
            fr = [fronteira(dl, p) for p in pos]
            al.append([bool(fr[k] and fr[k + 1]) for k in range(K)])
            alb.append(bool(fr[0] and fr[K]))
            val.append(True)
    del lm
    return np.asarray(ce, dtype=np.float64), np.asarray(al), np.asarray(alb), np.asarray(val)


# ------------------------------------------------------------------------------------------- estatística
class Boot:
    def __init__(self, docs, n, semente=0):
        self.u, self.inv = np.unique(docs, return_inverse=True)
        rng = np.random.default_rng(semente)
        self.W = np.zeros((n, len(self.u)))
        for r in range(n):
            np.add.at(self.W[r], rng.integers(0, len(self.u), len(self.u)), 1)

    def _s(self, x):
        return self.W @ np.bincount(self.inv, weights=x, minlength=len(self.u))

    def media(self, v, mask=None):
        v = np.asarray(v, dtype=np.float64)
        w = np.isfinite(v).astype(np.float64) if mask is None else (np.asarray(mask) & np.isfinite(v)).astype(np.float64)
        v = np.where(w > 0, v, 0.0)
        e = self._s(v * w) / self._s(w)
        return {"valor": float((v * w).sum() / max(w.sum(), 1)), "ic95": [float(np.nanpercentile(e, 2.5)), float(np.nanpercentile(e, 97.5))],
                "n": int(w.sum())}

    def razao(self, a, b, mask=None):
        """Razão de médias Σa/Σb (pareada, mesma máscara)."""
        a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
        w = (np.isfinite(a) & np.isfinite(b)).astype(np.float64)
        if mask is not None:
            w *= np.asarray(mask, np.float64)
        a, b = np.where(w > 0, a, 0), np.where(w > 0, b, 0)
        e = self._s(a * w) / self._s(b * w)
        pt = (a * w).sum() / (b * w).sum() if (b * w).sum() > 0 else float("nan")
        return {"valor": float(pt), "ic95": [float(np.nanpercentile(e, 2.5)), float(np.nanpercentile(e, 97.5))], "n": int(w.sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", default="m")
    ap.add_argument("--saida", required=True)
    ap.add_argument("--rapido", action="store_true")
    ap.add_argument("--parquet", default=None)
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--calm-json", default=os.path.join(os.environ.get("SAIDA", "."), "r3_C-calibracao-orcamento-M.json"))
    ap.add_argument("--docs-treino", type=int, default=3000)
    ap.add_argument("--docs-val", type=int, default=100)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--lote-docs", type=int, default=32)
    ap.add_argument("--lote", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--passos-max", type=int, default=40000)
    ap.add_argument("--aval-cada", type=int, default=250)
    ap.add_argument("--tol-conv", type=float, default=0.005, help="nats/token")
    ap.add_argument("--janelas-conv", type=int, default=3)
    ap.add_argument("--por-doc", type=int, default=32)
    ap.add_argument("--timebox-min", type=float, default=5.0, help="sonda real")
    ap.add_argument("--timebox-placebo-min", type=float, default=2.5)
    ap.add_argument("--n-bootstrap", type=int, default=5000)
    ap.add_argument("--semente", type=int, default=0)
    args = ap.parse_args()
    if args.rapido:
        args.docs_treino, args.docs_val, args.lote_docs, args.lote, args.passos_max = 24, 4, 4, 64, 60
        args.por_doc, args.n_bootstrap, args.aval_cada = 2, 200, 20
        args.timebox_min, args.timebox_placebo_min = 3.0, 1.0
    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.semente)
    tempos = {}
    caminho = args.parquet or dados.baixar(dados.ARQ_TREINO, args.cache_dir)
    paginas = dados.ler_paginas(caminho)
    teste = dados.documentos_teste()
    div = dados.dividir(paginas, teste, 0, args.docs_val, args.docs_treino, semente=args.semente)
    vaz = dados.checar_vazamento(paginas, div, teste)
    tok = carregar_tokenizer(args.modelo)

    def tk(idx):
        out = []
        for i in idx:
            ids = tok(paginas[i][:12000])["input_ids"][:args.max_tokens]
            if len(ids) == args.max_tokens:
                out.append((int(i), ids))
        return out
    tr, va = tk(div["treino"]), tk(div["val"])
    tempos["dados"] = time.time() - t0
    modelo = carregar_calm(args.modelo, device=dev)
    modelo.eval()
    for p in modelo.parameters():
        p.requires_grad_(False)
    t1 = time.time()
    Htr, Ytr = extrair(modelo, tr, args.lote_docs, dev)
    Hva, Yva = extrair(modelo, va, args.lote_docs, dev)
    itens = posicoes_wikitext(tok, por_doc=args.por_doc)
    if args.rapido:
        itens = itens[:3]
    He, Ye, docs, js = [], [], [], []
    with torch.no_grad():
        for it in itens:
            h = estados_ocultos(modelo, torch.tensor([it["ids"]], device=dev))[0].float()
            He.append(h[[j - 1 for j in it["posicoes"]]])
            Ye.append(torch.tensor(np.asarray(it["ids"]).reshape(-1, K)[it["posicoes"]], device=dev))
            docs += [it["doc"]] * len(it["posicoes"])
            js += list(it["posicoes"])
    He, Ye, docs, js = torch.cat(He), torch.cat(Ye), np.asarray(docs), np.asarray(js)
    emb = modelo.transformer.embed_tokens.weight.detach().float().clone()
    V = emb.shape[0]
    modelo.transformer = None
    if dev == "cuda":
        torch.cuda.empty_cache()
    tempos["extracao"] = time.time() - t1
    print(f"treino {Htr.shape[0]} val {Hva.shape[0]} teste {He.shape[0]}; V={V}; extração {tempos['extracao']:.0f}s", flush=True)
    m, s = Htr.mean(0), Htr.std(0) + 1e-6
    Ztr, Zva, Ze = (Htr - m) / s, (Hva - m) / s, (He - m) / s
    del Htr
    cont = torch.bincount(Ytr.reshape(-1), minlength=V).float() + 0.5
    log_uni = torch.log(cont / cont.sum())
    # ---------------- Pythia
    t2 = time.time()
    ce_py, al_py, alb_py, val_py = pythia_por_k(itens, tok, dev)
    if dev == "cuda":
        torch.cuda.empty_cache()
    tempos["pythia"] = time.time() - t2
    print(f"Pythia: {np.nanmean(ce_py, 0)} ({tempos['pythia']:.0f}s); alinhadas k1 {al_py[:, 0].sum()}", flush=True)
    # ---------------- sondas: real (até convergir/timebox), placebo (rótulos embaralhados, mesmos passos), só-viés
    real = Sonda(Ztr.shape[1], emb, log_uni).to(dev)
    tr_real = treinar(real, Ztr, Ytr, Zva, Yva, args, dev, t_limite=time.time() + 60 * args.timebox_min, semente=args.semente + 1)
    print(f"sonda real: {tr_real['passos']} passos, {tr_real['segundos']:.0f}s, convergiu={tr_real['convergiu']} ({tr_real['motivo_parada']})", flush=True)
    perm = torch.randperm(Ytr.shape[0], generator=torch.Generator(device="cpu").manual_seed(99)).to(dev)
    plac = Sonda(Ztr.shape[1], emb, log_uni).to(dev)
    tr_plac = treinar(plac, Ztr, Ytr[perm], None, None, args, dev, t_limite=time.time() + 60 * args.timebox_placebo_min,
                      passos_fixos=tr_real["passos"], semente=args.semente + 1)
    print(f"placebo: {tr_plac['passos']} passos ({tr_plac['motivo_parada']})", flush=True)
    vies = Sonda(Ztr.shape[1], emb, log_uni, so_vies=True).to(dev)
    for x in (real, plac, vies):
        x.eval()
    ce_real, ce_plac, ce_vies = ce_por_k(real, Ze, Ye), ce_por_k(plac, Ze, Ye), ce_por_k(vies, Ze, Ye)
    ce_val = {"real": ce_por_k(real, Zva, Yva).mean(0).tolist(), "placebo": ce_por_k(plac, Zva, Yva).mean(0).tolist(),
              "so_vies": ce_por_k(vies, Zva, Yva).mean(0).tolist()}
    # ---------------- CALM p̂ oficial
    cj = json.load(open(args.calm_json))
    mapa = {(l["doc"], l["j"]): (l["acc_bloco"], l["acc_tok"]) for l in cj["por_posicao"]}
    ph = np.asarray([mapa.get((int(d), int(j)), (np.nan, np.nan))[0] for d, j in zip(docs, js)], dtype=np.float64)
    pt_calm = np.asarray([mapa.get((int(d), int(j)), (np.nan, np.nan))[1] for d, j in zip(docs, js)], dtype=np.float64)
    tempos["total"] = time.time() - t0
    # ---------------- análise
    bt = Boot(docs, args.n_bootstrap)
    p_s, p_pl, p_v = np.exp(-ce_real.sum(1)), np.exp(-ce_plac.sum(1)), np.exp(-ce_vies.sum(1))
    p_py = np.where(alb_py, np.exp(-ce_py.sum(1)), np.nan)
    ok = np.isfinite(ph)
    top20 = np.zeros(len(ph), bool)
    top20[np.argsort(np.where(ok, ph, -1))[-20:]] = True
    al1 = al_py[:, 0] & val_py
    res = {"posicoes": int(len(docs)), "com_p_hat": int(ok.sum()), "pythia_validas": int(val_py.sum()),
           "alinhadas_k1": int(al1.sum()), "alinhadas_bloco": int(alb_py.sum()), "ce_val_treino_dominio": ce_val,
           "p_medio": {"sonda": bt.media(p_s, ok), "calm_p_hat": bt.media(ph, ok), "placebo": bt.media(p_pl, ok),
                       "so_vies": bt.media(p_v, ok), "pythia_alinhadas_bloco": bt.media(p_py, ok)},
           "R_p": bt.razao(p_s, ph, ok),
           "R_p_sem_top20_p_hat": bt.razao(p_s, ph, ok & ~top20),
           "R_p_so_p_hat_pos": bt.razao(p_s, ph, ok & (ph > 0)),
           "R_p_placebo": bt.razao(p_pl, ph, ok),
           "R_p_pythia_sobre_calm_alinhadas_bloco": bt.razao(p_py, ph, ok & alb_py),
           "R_p_sonda_sobre_pythia_alinhadas_bloco": bt.razao(p_s, p_py, ok & alb_py),
           "por_token_media_k": {"sonda": bt.media(np.exp(-ce_real).mean(1), ok), "calm_acc_tok": bt.media(pt_calm, ok),
                                 "razao_sonda_calm": bt.razao(np.exp(-ce_real).mean(1), pt_calm, ok)},
           "frac_p_hat_zero": float((ph[ok] == 0).mean())}
    for k in range(K):
        alk = al_py[:, k] & val_py
        res[f"k{k + 1}"] = {"ce_sonda": bt.media(ce_real[:, k]), "ce_placebo": bt.media(ce_plac[:, k]),
                            "ce_so_vies": bt.media(ce_vies[:, k]), "ce_pythia_alinhadas": bt.media(ce_py[:, k], alk),
                            "ce_sonda_alinhadas": bt.media(ce_real[:, k], alk),
                            "sonda_menos_pythia_alinhadas": bt.media(ce_real[:, k] - ce_py[:, k], alk),
                            "placebo_menos_so_vies": bt.media(ce_plac[:, k] - ce_vies[:, k]),
                            "n_alinhadas": int(alk.sum())}
    Rp, D1 = res["R_p"], res["k1"]["sonda_menos_pythia_alinhadas"]
    placebo_ok = bool(res["k1"]["placebo_menos_so_vies"]["valor"] >= -0.1 and
                      res["p_medio"]["placebo"]["valor"] <= 1.5 * res["p_medio"]["so_vies"]["valor"])
    lat_p = Rp["valor"] >= 2 and Rp["ic95"][0] > 1
    nao_p = Rp["valor"] <= 1 and Rp["ic95"][1] < 2
    lat_c = D1["valor"] <= 0.7 and D1["ic95"][1] < 1.5
    nao_c = D1["valor"] >= 1.5 and D1["ic95"][0] > 0.7
    prev = {"convergiu": tr_real["convergiu"], "placebo_ao_acaso": placebo_ok,
            "sem_vazamento": bool(vaz["docs_com_titulo_do_teste"] == 0 and vaz["docs_com_texto_do_teste"] == 0),
            "latente_R_p": bool(lat_p), "nao_lido_R_p": bool(nao_p), "latente_k1": bool(lat_c), "nao_lido_k1": bool(nao_c)}
    if not prev["sem_vazamento"] or not placebo_ok:
        vered = "INVALIDO (placebo acima do acaso ou vazamento)"
    elif not tr_real["convergiu"]:
        vered = "inconclusivo (sonda não convergiu no timebox)"
    elif lat_p and lat_c:
        vered = "latente (bloco lido linearmente de h melhor que a cabeça oficial)"
    elif nao_p and nao_c:
        vered = "nao lido linearmente de h"
    elif (lat_p or lat_c) and (nao_p or nao_c):
        vered = "misto (" + ", ".join(k for k in ("latente_R_p", "nao_lido_R_p", "latente_k1", "nao_lido_k1") if prev[k]) + ")"
    else:
        vered = "intermediario"
    res.update({"previsoes": prev, "veredito": vered})
    print(json.dumps({k: res[k] for k in ("veredito", "previsoes", "R_p", "R_p_sem_top20_p_hat", "p_medio", "k1")}, indent=1, ensure_ascii=False), flush=True)
    salvar_json(Path(args.saida), {
        "meta": metadados("r5 E-sonda-softmax-v2: sonda linear softmax em h (CALM-M) × cabeça oficial × Pythia-410m",
                          revisao_hf={"modelo": revisao_checkpoint(args.modelo)}, dispositivo=dev, segundos_total=tempos["total"],
                          pico_memoria_gpu_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2) if dev == "cuda" else None),
        "config": {**vars(args), "sonda": "logits_k = (W_k ẑ + b_k) E_CALMᵀ + c; ẑ = (h − média)/desvio do treino; E congelado; "
                                          "c inicial = log unigrama; p(bloco) = Π_k p_k (fatorada); guarda o melhor estado na validação",
                   "placebo": "rótulos (blocos) do treino permutados entre posições (semente 99), mesmos passos da real (teto de tempo)",
                   "acaso": "sonda só-viés (log-unigrama do treino, sem h)",
                   "pythia": "CE_k exata só nas alinhadas; p_Pythia(bloco) só com fronteira no início e no fim do bloco",
                   "calm": "p̂ = acc_bloco (N = 2000, fp32) do r3_C-calibracao-orcamento-M; sem piso",
                   "divisao": {k: (len(v) if isinstance(v, list) else v) for k, v in div.items()}, "vazamento": vaz,
                   "fonte": f"{dados.REPO}:{dados.ARQ_TREINO}"},
        "tempos_s": tempos, "treino": {"real": tr_real, "placebo": tr_plac}, "resumo": res,
        "por_posicao": {"doc": docs.tolist(), "j": js.tolist(), "ce_sonda": ce_real.tolist(), "ce_placebo": ce_plac.tolist(),
                        "ce_pythia": [[None if not np.isfinite(x) else float(x) for x in r] for r in ce_py],
                        "pythia_alinhado_k": al_py.tolist(), "pythia_alinhado_bloco": alb_py.tolist(),
                        "p_hat_calm": [None if not np.isfinite(x) else float(x) for x in ph]}})
    print("salvo em", args.saida, f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
