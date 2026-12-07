"""r4_E-sonda-softmax-em-h (rodada 4, N1, Spark): h contém os 4 próximos tokens?

Backbone CALM-M congelado. Sonda LINEAR softmax por posição k = 1..4 do próximo bloco, com saída atada ao embedding
de entrada do CALM (transformer.embed_tokens, congelado):  logits_k = (W_k ẑ + b_k) Eᵀ + c,  ẑ = h padronizado
(média/desvio do treino; transformação afim, a sonda continua linear em h). c (viés de vocabulário, compartilhado)
começa no log da frequência unigrama do treino. Treino em WikiText-103 TRAIN (divisão por documento do H-sonda,
excluindo o teste), avaliação nas 1959 posições do C-calibração (WikiText-103 teste, posicoes_wikitext(por_doc=32)).
Piso: a MESMA sonda treinada com h embaralhado entre posições (mesmos passos).
Referências nas mesmas posições:
  * Pythia-410m (GPU): CE por posição k = −[lp(início do bloco, fim do token k) − lp(início, fim do token k−1)], com lp
    = soma do log p dos tokens da Pythia que cobrem algum caractere do trecho (mesmo método do rotulos.py da R3);
    `alinhado_k` = há fronteira de token da Pythia no início e no fim do token Llama k (CE por k exata).
  * CALM-M: p_hat do bloco = acc_bloco da cabeça oficial com N = 2000 (r3_C-calibracao-orcamento-M.json, mesmas
    posições); p_hat = 0 → piso 1/N (declarado antes; favorece o CALM).
Uso: python3 rodar.py --saida X.json [--rapido] [--parquet P] [--calm-json J] [--timebox-min 6]
"""
from __future__ import annotations

import argparse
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
    def __init__(self, H, emb, log_unigrama):
        super().__init__()
        self.proj = nn.ModuleList([nn.Linear(H, H) for _ in range(K)])
        for p in self.proj:
            nn.init.normal_(p.weight, std=1.0 / math.sqrt(H))
            nn.init.zeros_(p.bias)
        self.register_buffer("emb", emb)                      # (V, H), congelado (atado ao embedding do CALM)
        self.vies = nn.Parameter(log_unigrama.clone())        # (V,)

    def forward(self, z):
        """z (B, H) → logits (B, K, V)."""
        return torch.stack([self.proj[k](z) @ self.emb.T + self.vies for k in range(K)], 1)


@torch.no_grad()
def extrair(modelo, seqs, lote_docs, dev):
    Hs, Bs, Ds = [], [], []
    for s in range(0, len(seqs), lote_docs):
        parte = seqs[s:s + lote_docs]
        ids = torch.tensor([x[1] for x in parte], device=dev)
        b, L = ids.shape
        h = estados_ocultos(modelo, ids)
        Hs.append(h.reshape(-1, h.shape[-1]).float())
        Bs.append(ids.reshape(b, L // K, K)[:, 1:].reshape(-1, K))
        Ds.append(torch.tensor([x[0] for x in parte], device=dev).repeat_interleave(L // K - 1))
    return torch.cat(Hs), torch.cat(Bs), torch.cat(Ds)


def treinar(sonda, Z, Y, args, dev, t_limite=None, passos_fixos=None, semente=0):
    opt = torch.optim.AdamW(sonda.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)
    g = torch.Generator(device=dev).manual_seed(semente)
    n = Z.shape[0]
    curva, t0, passo = [], time.time(), 0
    maxp = passos_fixos or args.passos_max
    usar_bf16 = dev == "cuda"
    for passo in range(maxp):
        for gr in opt.param_groups:
            gr["lr"] = args.lr * min(1.0, (passo + 1) / 100)
        idx = torch.randint(0, n, (args.lote,), generator=g, device=dev)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=usar_bf16):
            lg = sonda(Z[idx])
        perda = nn.functional.cross_entropy(lg.float().reshape(-1, lg.shape[-1]), Y[idx].reshape(-1))
        opt.zero_grad(set_to_none=True)
        perda.backward()
        opt.step()
        if passo % 50 == 0:
            curva.append([passo, float(perda)])
        if passos_fixos is None and t_limite is not None and time.time() > t_limite:
            passo += 1
            break
    else:
        passo = maxp
    return {"passos": int(passo), "segundos": time.time() - t0, "curva": curva}


@torch.no_grad()
def ce_por_k(sonda, Z, Y, pedaco=256):
    """CE (nats) por posição e por k, fp32 sem autocast. → (P, K)."""
    out = []
    for i in range(0, Z.shape[0], pedaco):
        lp = torch.log_softmax(sonda(Z[i:i + pedaco]).float(), -1)
        out.append(-lp.gather(-1, Y[i:i + pedaco, :, None])[..., 0])
    return torch.cat(out).cpu().numpy().astype(np.float64)


# ------------------------------------------------------------------------------------------------ Pythia
@torch.no_grad()
def logp_documento(modelo, tok, texto, janela, dev):
    """(rotulos.py da R3) offsets, ids, lp_alvo[t] = log p(ids[t] | <t), com BOS antes do 1º token."""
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
    """Há fronteira de token da Pythia na posição de caractere c?"""
    _, offs, _ = dl
    return any(o[1] == c for o in offs[1:]) or any(o[0] == c for o in offs[1:])


def pythia_por_k(itens, tl, dev, janela=1024):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-410m")
    lm = AutoModelForCausalLM.from_pretrained("EleutherAI/pythia-410m", torch_dtype=torch.float32).to(dev).eval()
    textos = documentos_teste()
    ce, al, val = [], [], []
    for it in itens:
        d, ids = it["doc"], it["ids"]
        dec = lambda k: tl.decode(ids[:k], skip_special_tokens=True, clean_up_tokenization_spaces=False)
        prefixo = dec(len(ids))
        dl = logp_documento(lm, tok, prefixo + textos[d][len(prefixo):len(prefixo) + 40].split(" ")[0], janela, dev)
        for j in it["posicoes"]:
            cs = [dec(4 * j + k) for k in range(K + 1)]
            ok = textos[d].startswith(cs[-1]) and all(cs[k + 1].startswith(cs[k]) for k in range(K))
            if not ok:
                ce.append([np.nan] * K), al.append([False] * K), val.append(False)
                continue
            pos = [len(c) for c in cs]
            lps = [lp_trecho(dl, pos[0], pos[k]) for k in range(K + 1)]
            ce.append([-(lps[k + 1] - lps[k]) for k in range(K)])
            al.append([bool(fronteira(dl, pos[k]) and fronteira(dl, pos[k + 1])) for k in range(K)])
            val.append(True)
    del lm
    return np.asarray(ce, dtype=np.float64), np.asarray(al), np.asarray(val)


# ------------------------------------------------------------------------------------------- estatística
class Boot:
    def __init__(self, docs, n, semente=0):
        self.u, self.inv = np.unique(docs, return_inverse=True)
        rng = np.random.default_rng(semente)
        self.W = np.zeros((n, len(self.u)))
        for r in range(n):
            np.add.at(self.W[r], rng.integers(0, len(self.u), len(self.u)), 1)

    def media(self, v, mask=None):
        v = np.asarray(v, dtype=np.float64)
        w = np.isfinite(v).astype(np.float64) if mask is None else (mask & np.isfinite(v)).astype(np.float64)
        v = np.where(w > 0, v, 0.0)
        s = lambda x: self.W @ np.bincount(self.inv, weights=x, minlength=len(self.u))
        e = s(v * w) / s(w)
        return {"valor": float((v * w).sum() / max(w.sum(), 1)), "ic95": [float(np.nanpercentile(e, 2.5)), float(np.nanpercentile(e, 97.5))],
                "n": int(w.sum())}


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
    ap.add_argument("--passos-max", type=int, default=4000)
    ap.add_argument("--por-doc", type=int, default=32)
    ap.add_argument("--n-calm", type=int, default=2000, help="N do C-calibração (piso 1/N)")
    ap.add_argument("--timebox-min", type=float, default=6.0)
    ap.add_argument("--n-bootstrap", type=int, default=5000)
    ap.add_argument("--semente", type=int, default=0)
    args = ap.parse_args()
    if args.rapido:
        args.docs_treino, args.docs_val, args.lote_docs, args.lote, args.passos_max = 24, 4, 4, 64, 20
        args.por_doc, args.n_bootstrap = 2, 200
    t0 = time.time()
    t_limite = t0 + 60 * args.timebox_min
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
    Htr, Ytr, _ = extrair(modelo, tr, args.lote_docs, dev)
    Hva, Yva, _ = extrair(modelo, va, args.lote_docs, dev)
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
    # ---------------- Pythia (antes do treino, para saber quanto tempo sobra)
    t2 = time.time()
    ce_py, al_py, val_py = pythia_por_k(itens, tok, dev)
    if dev == "cuda":
        torch.cuda.empty_cache()
    tempos["pythia"] = time.time() - t2
    print(f"Pythia: {np.nanmean(ce_py, 0)} ({tempos['pythia']:.0f}s)", flush=True)
    # ---------------- sondas: real (timebox) e embaralhada (mesmos passos)
    reserva = 45
    orc = max(30.0, (t_limite - time.time() - reserva) / 2)
    real = Sonda(Ztr.shape[1], emb, log_uni).to(dev)
    tr_real = treinar(real, Ztr, Ytr, args, dev, t_limite=time.time() + orc, semente=args.semente + 1)
    perm = torch.randperm(Ztr.shape[0], generator=torch.Generator(device="cpu").manual_seed(99)).to(dev)
    emb_s = Sonda(Ztr.shape[1], emb, log_uni).to(dev)
    tr_emb = treinar(emb_s, Ztr[perm], Ytr, args, dev, passos_fixos=tr_real["passos"], semente=args.semente + 1)
    print(f"sonda real {tr_real['passos']} passos ({tr_real['segundos']:.0f}s); embaralhada {tr_emb['passos']} passos", flush=True)
    real.eval()
    emb_s.eval()
    ce_real, ce_emb = ce_por_k(real, Ze, Ye), ce_por_k(emb_s, Ze, Ye)
    ce_val_real, ce_val_emb = ce_por_k(real, Zva, Yva).mean(0), ce_por_k(emb_s, Zva, Yva).mean(0)
    # ---------------- CALM p_hat
    calm = None
    if Path(args.calm_json).exists():
        cj = json.load(open(args.calm_json))
        mapa = {(l["doc"], l["j"]): l["acc_bloco"] for l in cj["por_posicao"]}
        n_calm = cj["config"]["n"]
        ph = np.asarray([mapa.get((int(d), int(j)), np.nan) for d, j in zip(docs, js)])
        calm = {"p_hat": ph, "n": n_calm, "ce_bloco": -np.log(np.maximum(ph, 1.0 / n_calm)), "zero": ph == 0}
    tempos["total"] = time.time() - t0
    # ---------------- análise
    bt = Boot(docs, args.n_bootstrap)
    blo_real, blo_emb, blo_py = ce_real.sum(1), ce_emb.sum(1), ce_py.sum(1)
    res = {"passos_sonda": tr_real["passos"], "posicoes": int(len(docs)), "pythia_validas": int(val_py.sum()),
           "ce_val_treino_dominio": {"real": ce_val_real.tolist(), "embaralhada": ce_val_emb.tolist()}}
    for k in range(K):
        res[f"k{k + 1}"] = {"ce_sonda": bt.media(ce_real[:, k]), "ce_embaralhada": bt.media(ce_emb[:, k]),
                            "ce_pythia": bt.media(ce_py[:, k]),
                            "sonda_menos_pythia": bt.media(ce_real[:, k] - ce_py[:, k]),
                            "sonda_menos_pythia_alinhadas": bt.media(ce_real[:, k] - ce_py[:, k], al_py[:, k]),
                            "embaralhada_menos_sonda": bt.media(ce_emb[:, k] - ce_real[:, k]),
                            "n_alinhadas": int(al_py[:, k].sum())}
    vant = ce_py - ce_real
    res["vantagem_sonda_sobre_pythia_k4_menos_k1"] = bt.media(vant[:, 3] - vant[:, 0])
    res["bloco"] = {"ce_sonda": bt.media(blo_real), "ce_embaralhada": bt.media(blo_emb), "ce_pythia": bt.media(blo_py)}
    if calm is not None:
        ok = np.isfinite(calm["p_hat"])
        res["bloco"].update({
            "ce_calm_piso_1_N": bt.media(calm["ce_bloco"], ok), "frac_p_hat_zero": float(calm["zero"][ok].mean()),
            "calm_menos_sonda": bt.media(calm["ce_bloco"] - blo_real, ok),
            "calm_menos_sonda_so_p_hat_pos": bt.media(calm["ce_bloco"] - blo_real, ok & ~calm["zero"]),
            "calm_menos_pythia": bt.media(calm["ce_bloco"] - blo_py, ok)})
        # secundária (registrada antes): probabilidade média do bloco verdadeiro, escala linear, sem piso
        # (o piso 1/N limita o −log p_hat do CALM a log N ≈ 7,6 nats e torna a comparação em CE assimétrica)
        p_s, p_p = np.exp(-blo_real), np.exp(-blo_py)
        res["bloco_p_medio"] = {"sonda": bt.media(p_s, ok), "pythia": bt.media(p_p, ok), "calm_p_hat": bt.media(calm["p_hat"], ok),
                                "embaralhada": bt.media(np.exp(-blo_emb), ok),
                                "sonda_menos_calm": bt.media(p_s - calm["p_hat"], ok),
                                "pythia_menos_calm": bt.media(p_p - calm["p_hat"], ok),
                                "sonda_menos_pythia": bt.media(p_s - p_p, ok)}
    k1 = res["k1"]
    piso_ok = k1["embaralhada_menos_sonda"]["valor"] >= 0.5 and k1["embaralhada_menos_sonda"]["ic95"][0] > 0
    gap1 = k1["sonda_menos_pythia"]["valor"]
    prev = {"piso_embaralhado_claramente_pior": bool(piso_ok), "k1_sonda_le_pythia_mais_0_7": bool(gap1 <= 0.7),
            "k1_sonda_ge_pythia_mais_1_5": bool(gap1 >= 1.5)}
    if calm is not None:
        cs = res["bloco"]["calm_menos_sonda"]
        prev["bloco_sonda_2_nats_melhor_que_calm_ic_exclui_0"] = bool(cs["valor"] >= 2 and cs["ic95"][0] > 0)
        prev["lacuna_sonda_calm_ic_contem_0"] = bool(cs["ic95"][0] <= 0 <= cs["ic95"][1])
    if not piso_ok:
        vered = "INVALIDO (piso embaralhado não é claramente pior)"
    elif calm is None:
        vered = "incompleto (sem p_hat do CALM)"
    elif prev["k1_sonda_le_pythia_mais_0_7"] and prev["bloco_sonda_2_nats_melhor_que_calm_ic_exclui_0"]:
        vered = "latente (gargalo no caminho latente: cabeça/objetivo/AE)"
    elif prev["k1_sonda_ge_pythia_mais_1_5"] and prev["lacuna_sonda_calm_ic_contem_0"]:
        vered = "h (limite em h)"
    else:
        vered = "intermediario"
    res.update({"previsoes": prev, "veredito": vered})
    print(json.dumps({k: res[k] for k in ("veredito", "previsoes", "k1", "bloco", "passos_sonda")}, indent=1), flush=True)
    salvar_json(Path(args.saida), {
        "meta": metadados("r4 E-sonda-softmax-em-h: sonda linear softmax por posição (h do CALM-M) × Pythia-410m × CALM",
                          revisao_hf={"modelo": revisao_checkpoint(args.modelo)}, dispositivo=dev, segundos_total=tempos["total"],
                          pico_memoria_gpu_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2) if dev == "cuda" else None),
        "config": {**vars(args), "sonda": "logits_k = (W_k ẑ + b_k) E_CALMᵀ + c; ẑ = (h − média)/desvio do treino; E congelado; "
                                          "c inicial = log unigrama do treino; AdamW lr const (aquec. 100), autocast bf16 no treino, fp32 na avaliação",
                   "piso": "mesma sonda, h do treino permutado entre posições (semente 99), mesmos passos",
                   "pythia": "CE_k = −[lp(ini, fim_k) − lp(ini, fim_{k−1})], lp = Σ log p dos tokens Pythia que cobrem o trecho",
                   "calm": "p_hat = acc_bloco (N do C-calibração); piso 1/N declarado antes", "divisao": {k: (len(v) if isinstance(v, list) else v) for k, v in div.items()},
                   "vazamento": vaz, "fonte": f"{dados.REPO}:{dados.ARQ_TREINO}"},
        "tempos_s": tempos, "treino": {"real": tr_real, "embaralhada": tr_emb}, "resumo": res,
        "por_posicao": {"doc": docs.tolist(), "j": js.tolist(), "ce_sonda": ce_real.tolist(), "ce_embaralhada": ce_emb.tolist(),
                        "ce_pythia": [[None if not np.isfinite(x) else float(x) for x in r] for r in ce_py],
                        "pythia_alinhado": al_py.tolist(),
                        "p_hat_calm": None if calm is None else [None if not np.isfinite(x) else float(x) for x in calm["p_hat"]]}})
    print("salvo em", args.saida, f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
