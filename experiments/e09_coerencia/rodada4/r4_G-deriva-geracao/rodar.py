"""r4_G-deriva-geracao: NLL por bloco do CALM (4 tokens) ao longo da geração, sob um pontuador externo. Ver PLANO.md.

Conjuntos: G-T1 (32 prompts; CALM-XL T=1 s0/s1, Pythia T=1 puro s0/s1 retokenizada em 64 tokens do CALM, humano; 16 blocos),
LONGO (prompts16; CALM-XL e CALM-M oficial T=1/2 N=2000, Pythia p09 e humano; 160 tokens = 40 blocos) e E8 T=1 (M/L/XL,
descritivo). Pontuador: --modelo gpt2 (CPU, N0) ou EleutherAI/pythia-410m (3050, N1).
Uso: $PY rodada4/r4_G-deriva-geracao/rodar.py --modelo gpt2 --dispositivo cpu --saida X.json [--rapido]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
E = AQUI.parents[2]
os.environ.setdefault("HF_HOME", str(E.parent / "_dados" / "hf"))
import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from calm_t6.registro import metadados, salvar_json  # noqa: E402
from calm_t6.upstream import carregar_tokenizer  # noqa: E402

FILA = E / "_spark/calm-fila"
K = 4


def ids_lista(x):
    return json.loads(x) if isinstance(x, str) else list(x)


def montar_textos(tc, rapido=False):
    T = []
    gbx = json.load(open(FILA / "r2_G-busca-x-modelo-v2_xl.json"))["textos"]
    py = {(g["prompt_id"], g["semente"]): g for g in json.load(open(E / "_laco/rodada3/r3_G-T1-exato-referencia/geracoes_pythia.json"))["geracoes"]
          if g["condicao"] == "pythia_T1_puro"}
    for t in gbx[: 3 if rapido else None]:
        p = ids_lista(t["prompt_ids"])
        for s in (0, 1):
            c = t["continuacoes"][f"T1_s{s}"]
            if str(c["valida"]) in ("True", "true", "1") or c["valida"] is True:
                T.append({"conjunto": "G-T1", "prompt": f"gb:{t['prompt_id']}", "lado": "calm_xl_T1", "semente": s, "prompt_ids": p, "cont_ids": ids_lista(c["tokens"])[:64]})
            g = py.get((t["prompt_id"], s))
            if g and g["valida"]:
                T.append({"conjunto": "G-T1", "prompt": f"gb:{t['prompt_id']}", "lado": "pythia_T1_puro", "semente": s, "prompt_ids": p, "cont_ids": g["ids_calm_64"][:64]})
        T.append({"conjunto": "G-T1", "prompt": f"gb:{t['prompt_id']}", "lado": "humano", "semente": 0, "prompt_ids": p, "cont_ids": ids_lista(t["continuacoes"]["humano"]["tokens"])[:64]})
    pr16 = json.load(open(E / "_laco/rodada2/G-ancora-pythia/prompts16.json"))["itens"]
    ga = {(g["prompt_id"], g["condicao"], g["semente"]): g for g in json.load(open(FILA / "r2_G-ancora-pythia.json"))["geracoes"]}
    p16 = {(g["prompt_id"], g["condicao"], int(g["semente"])): g for g in json.load(open(E / "_laco/rodada2/G-ancora-pythia/pythia_16.json"))["geracoes"]}
    for x in pr16[: 2 if rapido else None]:
        p = [i for i in ids_lista(x["prompt_ids"]) if i < 128000]
        hum = tc(x["humano_texto"], add_special_tokens=False).input_ids[:160]
        if len(hum) == 160:
            T.append({"conjunto": "LONGO", "prompt": f"p16:{x['prompt_id']}", "lado": "humano", "semente": 0, "prompt_ids": p, "cont_ids": hum})
        for s in (0, 1):
            for cond in ("calm_xl", "calm_m"):
                g = ga.get((x["prompt_id"], cond, s))
                if g and len(g["tokens"]) >= 160:
                    T.append({"conjunto": "LONGO", "prompt": f"p16:{x['prompt_id']}", "lado": cond, "semente": s, "prompt_ids": p, "cont_ids": g["tokens"][:160]})
            g = p16.get((x["prompt_id"], "pythia_p09", s))
            if g:
                ids = tc(g["texto"], add_special_tokens=False).input_ids[:160]
                if len(ids) == 160:
                    T.append({"conjunto": "LONGO", "prompt": f"p16:{x['prompt_id']}", "lado": "pythia_p09", "semente": s, "prompt_ids": p, "cont_ids": ids})
    for nome, f in (("m", E / "CALM_T6/results/e08_n_extremo/geracao_m.json"), ("l", FILA / "e8_l_fp32.json"), ("xl", FILA / "e8_xl_fp32.json")):
        if not f.exists():
            continue
        gs = [g for g in json.load(open(f))["geracoes"] if g["regra"] == "T=1"]
        for g in gs[: 2 if rapido else None]:
            ids = tc(g["texto"], add_special_tokens=False).input_ids[:64]
            if len(ids) == 64:
                T.append({"conjunto": "E8-T1", "prompt": "e8:" + g["prompt_efetivo"][:40], "lado": f"calm_{nome}_T1",
                          "semente": g["semente"] * 10 + g["continuacao"], "prompt_ids": tc(g["prompt_efetivo"], add_special_tokens=False).input_ids,
                          "cont_ids": ids})
    return T


def rep_por_bloco(cont):
    vistos, flag = set(), []
    for b in range(len(cont) // K):
        f = False
        for t in range(b * K, b * K + K):
            if t >= 3:
                g = tuple(cont[t - 3:t + 1])
                if g in vistos:
                    f = True
        for t in range(b * K, b * K + K):
            if t >= 3:
                vistos.add(tuple(cont[t - 3:t + 1]))
        flag.append(f)
    return flag


@torch.no_grad()
def pontuar(m, tp, tc, item, dispositivo, max_len):
    p, c = item["prompt_ids"], item["cont_ids"]
    nb = len(c) // K
    full = tc.decode(p + c, skip_special_tokens=True)
    bordas = [len(tc.decode(p + c[:K * k], skip_special_tokens=True)) for k in range(nb + 1)]
    for k in range(1, len(bordas)):
        bordas[k] = max(bordas[k], bordas[k - 1])
    enc = tp(full, return_offsets_mapping=True)
    ids, off = enc["input_ids"], enc["offset_mapping"]
    if len(ids) > max_len:
        corte = len(ids) - max_len
        ids, off = ids[corte:], off[corte:]
    x = torch.tensor([ids], device=dispositivo)
    logits = m(x).logits[0, :-1].float()
    nll = torch.nn.functional.cross_entropy(logits, x[0, 1:], reduction="none").cpu().numpy()
    soma, cont = np.zeros(nb), np.zeros(nb)
    for i in range(1, len(ids)):
        s0 = off[i][0]
        if s0 < bordas[0] and off[i][1] <= bordas[0]:
            continue
        b = int(np.searchsorted(bordas, s0, side="right") - 1)
        b = min(max(b, 0), nb - 1)
        soma[b] += nll[i - 1]; cont[b] += 1
    with np.errstate(invalid="ignore"):
        media = np.where(cont > 0, soma / np.maximum(cont, 1), np.nan)
    return {"nll_bloco": [None if np.isnan(v) else float(v) for v in media], "tokens_bloco": cont.astype(int).tolist(),
            "rep4_bloco": rep_por_bloco(c), "n_blocos": nb}


def analisar(T, conjunto, lado_calm, lado_ref, ini, fim, excluir_rep=True, n_boot=4000):
    prompts = sorted({t["prompt"] for t in T if t["conjunto"] == conjunto})
    nb = max(t["n_blocos"] for t in T if t["conjunto"] == conjunto)

    def curva(lado, p):
        vs = []
        for t in T:
            if t["conjunto"] == conjunto and t["prompt"] == p and t["lado"] == lado:
                v = np.array([np.nan if x is None else x for x in t["nll_bloco"]], float)
                if excluir_rep:
                    v[np.array(t["rep4_bloco"], bool)] = np.nan
                vs.append(v)
        return np.nanmean(vs, axis=0) if vs else np.full(nb, np.nan)
    import warnings
    warnings.simplefilter("ignore", RuntimeWarning)
    L = np.array([curva(lado_calm, p) - curva(lado_ref, p) for p in prompts])      # (P, nb)
    ok = ~np.isnan(L).all(axis=1)
    L = L[ok]
    b = np.arange(1, nb + 1)
    fi, ff = slice(ini[0] - 1, ini[1]), slice(fim[0] - 1, fim[1])

    def est(Lm):
        c = np.nanmean(Lm, axis=0)
        r = np.nanmean(c[fi]) / np.nanmean(c[ff])
        m = ~np.isnan(c)
        sl = np.polyfit(b[m], c[m], 1)[0]
        return r, sl, np.nanmean(c[fi]), np.nanmean(c[ff])
    r, sl, li, lf = est(L)
    rng = np.random.default_rng(0)
    bs = np.array([est(L[rng.integers(0, len(L), len(L))]) for _ in range(n_boot)])
    q = lambda j: [float(np.nanpercentile(bs[:, j], 2.5)), float(np.nanpercentile(bs[:, j], 97.5))]
    inv = bs[:, 3] / bs[:, 2]
    return {"conjunto": conjunto, "calm": lado_calm, "referencia": lado_ref, "n_prompts": int(len(L)), "excluir_rep4": excluir_rep,
            "blocos_iniciais": ini, "blocos_finais": fim, "curva_lacuna": [None if np.isnan(v) else float(v) for v in np.nanmean(L, axis=0)],
            "lacuna_inicial": float(li), "lacuna_inicial_ic95": q(2), "lacuna_final": float(lf), "lacuna_final_ic95": q(3),
            "razao_inicial_sobre_final": float(r), "razao_ic95": q(0),
            "final_sobre_inicial": float(lf / li), "final_sobre_inicial_ic95": [float(np.nanpercentile(inv, 2.5)), float(np.nanpercentile(inv, 97.5))],
            "inclinacao_nat_por_bloco": float(sl), "inclinacao_ic95": q(1),
            "leitura": ("local" if (r >= 0.6 and q(1)[0] <= 0 <= q(1)[1]) or (r >= 0.6 and sl <= 0.02) else
                        "acumulacao" if (r < 0.3 and q(1)[0] > 0) else "intermediario")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", default="gpt2")
    ap.add_argument("--dispositivo", default="cpu")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--rapido", action="store_true")
    ap.add_argument("--saida", default=None)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    t0 = time.time()
    tc = carregar_tokenizer("m")
    tp = AutoTokenizer.from_pretrained(args.modelo)
    m = AutoModelForCausalLM.from_pretrained(args.modelo, torch_dtype=torch.float32).eval().to(args.dispositivo)
    max_len = 1024 if "gpt2" in args.modelo else 2048
    T = montar_textos(tc, args.rapido)
    for i, it in enumerate(T):
        it.update(pontuar(m, tp, tc, it, args.dispositivo, max_len))
        if i % 50 == 0:
            print(f"{i}/{len(T)} ({time.time() - t0:.0f}s)", flush=True)
    an = {}
    for exc in (True, False):
        tag = "principal_sem_rep" if exc else "com_rep"
        an[tag] = {"G-T1_XL_vs_Pythia": analisar(T, "G-T1", "calm_xl_T1", "pythia_T1_puro", (1, 2), (13, 16), exc),
                   "G-T1_humano_vs_Pythia(controle)": analisar(T, "G-T1", "humano", "pythia_T1_puro", (1, 2), (13, 16), exc),
                   "G-T1_XL_vs_humano": analisar(T, "G-T1", "calm_xl_T1", "humano", (1, 2), (13, 16), exc),
                   "LONGO_XL_vs_Pythia_p09": analisar(T, "LONGO", "calm_xl", "pythia_p09", (1, 2), (31, 40), exc),
                   "LONGO_M_vs_Pythia_p09": analisar(T, "LONGO", "calm_m", "pythia_p09", (1, 2), (31, 40), exc),
                   "LONGO_XL_vs_humano": analisar(T, "LONGO", "calm_xl", "humano", (1, 2), (31, 40), exc)}
    rep = {}
    for t in T:
        rep.setdefault(f"{t['conjunto']}|{t['lado']}", []).append(np.mean(t["rep4_bloco"]))
    e8 = {}
    for t in T:
        if t["conjunto"] == "E8-T1":
            e8.setdefault(t["lado"], []).append([np.nan if x is None else x for x in t["nll_bloco"]])
    saida = Path(args.saida) if args.saida else AQUI / ("_saida_teste" if args.rapido else ".") / f"resultado_{args.modelo.split('/')[-1]}.json"
    saida.parent.mkdir(parents=True, exist_ok=True)
    salvar_json(saida, {"meta": metadados("r4_G-deriva-geracao: NLL por bloco ao longo da geração", id="r4_G-deriva-geracao",
                                          pontuador=args.modelo, dispositivo=args.dispositivo, segundos=time.time() - t0),
                        "config": {"pontuador": args.modelo, "dispositivo": args.dispositivo + " fp32", "K": K, "max_len": max_len,
                                   "atribuicao": "token do pontuador -> bloco do CALM que contém o 1º caractere (bordas = len(decode(prefixo)))",
                                   "lacuna": "por prompt: média das sementes (NLL_CALM − NLL_ref) por bloco; blocos com 4-grama repetido = NaN no principal",
                                   "desvio": "E8 tem 64 tokens: horizonte longo usa prompts16 (160 tokens); E8 só descritivo", "rapido": args.rapido},
                        "analise": an, "rep4_bloco_medio_por_lado": {k: float(np.mean(v)) for k, v in rep.items()},
                        "e8_curva_nll_media": {k: [float(x) for x in np.nanmean(v, axis=0)] for k, v in e8.items()},
                        "textos": [{k: v for k, v in t.items() if k not in ("prompt_ids",)} for t in T]})
    for k, v in an["principal_sem_rep"].items():
        print(k, {kk: v[kk] for kk in ("n_prompts", "lacuna_inicial", "lacuna_final", "razao_inicial_sobre_final", "razao_ic95", "inclinacao_nat_por_bloco", "inclinacao_ic95", "leitura")})


if __name__ == "__main__":
    main()
