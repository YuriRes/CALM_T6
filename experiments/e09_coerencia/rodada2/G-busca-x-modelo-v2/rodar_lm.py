"""G-busca-x-modelo-v2: referência com LM discreto (GPT-2 124M e Pythia-410m) em CPU no Linux, e a razão R.

Lê os JSONs da fila (r2_G-busca-x-modelo-v2_{m,l,xl}.json). Para cada prompt e candidata, pontua a continuação
(texto decodificado dos 64 tokens do CALM, como na rodada 1) condicionada ao prompt decodificado; só os tokens da
continuação. Normalização principal POR CARACTERE (soma de log p / nº de caracteres do texto decodificado), que
alinha os tokenizadores do CALM e dos LMs; por token também é relatado.
  Δ_X(humano − T=1) = PLL_X(humano) − média_s PLL_X(T1_s), por prompt.  Δ_LM = média de GPT-2 e Pythia.
  R = média_prompts Δ_CALM / média_prompts Δ_LM, IC95% por bootstrap pareado sobre prompts.
Uso: CALM_T6/.venv/bin/python rodar_lm.py --entradas r2_..._m.json r2_..._l.json r2_..._xl.json --saida resultado_lm.json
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
sys.path.insert(0, str(AQUI))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

LMS = ["gpt2", "EleutherAI/pythia-410m"]


@torch.no_grad()
def pontuar_lm(m, tok, prompt, cont):
    p = tok(prompt)["input_ids"][-512:]
    c = tok(cont)["input_ids"]
    if not c:
        return float("nan"), 0
    ids = torch.tensor([p + c])
    lp = torch.log_softmax(m(ids).logits[0, :-1].float(), -1)
    tgt = ids[0, 1:]
    ll = lp[torch.arange(len(tgt)), tgt][len(p) - 1:]
    return float(ll.sum()), len(c)


def boot_razao(num, den, n=10000, semente=0):
    rng = np.random.default_rng(semente)
    idx = rng.integers(0, len(num), size=(n, len(num)))
    r = num[idx].mean(1) / den[idx].mean(1)
    return [float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))]


def boot(x, n=10000, semente=0):
    rng = np.random.default_rng(semente)
    m = x[rng.integers(0, len(x), size=(n, len(x)))].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--entradas", nargs="+", required=True)
    ap.add_argument("--saida", required=True)
    ap.add_argument("--threads", type=int, default=6)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    t0 = time.time()
    dados = {}
    for e in args.entradas:
        d = json.load(open(e))
        dados[d["config"]["modelo"]] = d
    lms = {n: (AutoTokenizer.from_pretrained(n), AutoModelForCausalLM.from_pretrained(n, torch_dtype=torch.float32).eval())
           for n in LMS}
    saida = {"config": {"lms": LMS, "entradas": args.entradas, "normalizacao_principal": "nat por caractere",
                        "HF_HOME": os.environ["HF_HOME"]}, "por_escala": {}}
    for esc, d in dados.items():
        vars_ = [v for v in d["config"]["variantes"] if v != "humano_S2"]
        t1s = [v for v in vars_ if v.startswith("T1_s")]
        reg = {"calm_car": {v: [] for v in vars_}, "calm_tok": {v: [] for v in vars_}}
        for n in LMS:
            reg[n + "_car"] = {v: [] for v in vars_}
            reg[n + "_tok"] = {v: [] for v in vars_}
        for t in d["textos"]:
            for v in vars_:
                c = t["continuacoes"][v]
                ok = c["valida"] and c["pll_rb"] is not None
                reg["calm_car"][v].append(c["soma_logp_rb"] / max(c["n_caracteres"], 1) if ok else np.nan)
                reg["calm_tok"][v].append(c["pll_rb"] if ok else np.nan)
                for n, (tk, m) in lms.items():
                    if ok:
                        s, nt = pontuar_lm(m, tk, t["prompt"], c["texto"])
                        reg[n + "_car"][v].append(s / max(len(c["texto"]), 1))
                        reg[n + "_tok"][v].append(s / max(nt, 1))
                    else:
                        reg[n + "_car"][v].append(np.nan)
                        reg[n + "_tok"][v].append(np.nan)
            print(f"{esc} prompt {t['prompt_id']} ({time.time() - t0:.0f}s)", flush=True)
        reg = {k: {v: np.array(x, dtype=float) for v, x in r.items()} for k, r in reg.items()}
        res = {}
        for norm in ("car", "tok"):
            def delta(fonte, outra):
                h = reg[f"{fonte}_{norm}"]["humano"]
                o = (np.nanmean(np.stack([reg[f"{fonte}_{norm}"][s] for s in t1s]), 0) if outra == "T1"
                     else reg[f"{fonte}_{norm}"][outra])
                return h - o
            r_norm = {}
            for outra in ["T1", "embaralhado"] + (["pythia_T05"] if "pythia_T05" in vars_ else []):
                dc = delta("calm", outra)
                dl = {n: delta(n, outra) for n in LMS}
                dlm = (dl[LMS[0]] + dl[LMS[1]]) / 2
                ok = ~np.isnan(dc) & ~np.isnan(dlm)
                x = {"n": int(ok.sum()), "delta_calm": float(dc[ok].mean()), "ic95_calm": boot(dc[ok]),
                     **{f"delta_{n.split('/')[-1]}": float(dl[n][ok].mean()) for n in LMS},
                     **{f"ic95_{n.split('/')[-1]}": boot(dl[n][ok]) for n in LMS},
                     "delta_lm": float(dlm[ok].mean()), "ic95_lm": boot(dlm[ok]),
                     "R": float(dc[ok].mean() / dlm[ok].mean()), "ic95_R": boot_razao(dc[ok], dlm[ok])}
                if outra == "pythia_T05":   # autopreferência: sinal de PLL(pythia) − PLL(humano), CALM x GPT-2
                    x["concordancia_sinal_calm_gpt2"] = float((np.sign(-dc[ok]) == np.sign(-dl["gpt2"][ok])).mean())
                    x["concordancia_sinal_calm_pythia"] = float((np.sign(-dc[ok]) == np.sign(-dl[LMS[1]][ok])).mean())
                r_norm[outra] = x
            r_norm["sanidade_embaralhado_calm_ge_metade_lm"] = bool(r_norm["embaralhado"]["delta_calm"] >= 0.5 * r_norm["embaralhado"]["delta_lm"])
            res[norm] = r_norm
        R = res["car"]["T1"]
        res["leitura_escala"] = ("modelo" if R["R"] < 1 / 3 and R["ic95_R"][1] < 0.5 else
                                 "busca" if R["R"] >= 2 / 3 else "inconclusivo")
        sens = d.get("sensibilidade")
        res["guardas_calm"] = d["resumo"].get("guardas_calm")
        if sens and sens.get("prompts"):
            bs = sens["prompts"]
            dc2k = np.array([res_ for res_ in reg["calm_tok"]["humano"][bs] - reg["calm_tok"]["T1_s0"][bs]])
            dcg = np.array(sens["dif_humano_T1s0_Ngrande"])
            dl = np.mean([reg[f"{n}_tok"]["humano"][bs] - reg[f"{n}_tok"]["T1_s0"][bs] for n in LMS], 0)
            res["sensibilidade"] = {"spearman_N2000_Ngrande": sens.get("spearman_N2000_Ngrande"),
                                    "R_tok_T1s0_N2000": float(dc2k.mean() / dl.mean()),
                                    "R_tok_T1s0_Ngrande": float(dcg.mean() / dl.mean()),
                                    "abs_dR": float(abs(dc2k.mean() - dcg.mean()) / abs(dl.mean()))}
        res["por_prompt"] = {k: {v: x.tolist() for v, x in r.items()} for k, r in reg.items()}
        saida["por_escala"][esc] = res
    esc = [e for e in ("m", "l", "xl") if e in saida["por_escala"]]
    Rs = {e: saida["por_escala"][e]["car"]["T1"] for e in esc}
    saida["resumo"] = {
        "R_car": {e: [Rs[e]["R"], Rs[e]["ic95_R"]] for e in esc},
        "leitura_por_escala": {e: saida["por_escala"][e]["leitura_escala"] for e in esc},
        "conclusao": ("modelo" if esc and all(saida["por_escala"][e]["leitura_escala"] == "modelo" for e in esc) and len(esc) == 3
                      else "busca" if any(Rs[e]["R"] >= 2 / 3 for e in esc) else "inconclusivo"),
        "R_cresce_com_escala_xl_menos_m": (Rs["xl"]["R"] - Rs["m"]["R"]) if {"m", "xl"} <= set(esc) else None,
        "segundos": time.time() - t0}
    print(json.dumps(saida["resumo"], indent=1, ensure_ascii=False))
    json.dump(saida, open(args.saida, "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
