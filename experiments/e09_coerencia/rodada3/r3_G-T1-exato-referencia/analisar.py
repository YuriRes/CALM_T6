"""r3_G-T1-exato-referencia (N0, CPU): R_self da Pythia e tabela Δ_CALM/Δ_LM sobre X comuns (lacuna 1). Ver PLANO.md.
- Δ_P,self = PLL_Pythia(humano) − média_s PLL_Pythia(Pythia T=1 puro s), nat/caractere, por prompt (continuação = 64 tokens do CALM).
- R_P = média Δ_P,self / média Δ_GPT2(humano − Pythia T=1 puro)  — análogo exato do R do CALM com juiz GPT-2.
- R_CALM,GPT2 = média Δ_CALM(humano − CALM T1) / média Δ_GPT2(humano − CALM T1), do r2_G-busca-x-modelo-v2_lm.json.
- Tabela Δ_CALM/Δ_LM por escala para X ∈ {T1 (próprias), embaralhado, pythia_T05}, com Δ_LM = média GPT-2/Pythia e cada LM.
Uso: CALM_T6/.venv/bin/python analisar.py [--saida resultado_n0.json]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

AQUI = Path(__file__).resolve().parent
EXP = AQUI.parents[2]
os.environ.setdefault("HF_HOME", str(EXP.parent / "_dados" / "hf"))
sys.path.insert(0, str(AQUI))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from calm_t6.registro import metadados, salvar_json  # noqa: E402

FILA = EXP / "_spark/calm-fila"
LMJ = EXP / "_laco/fila3050/saidas/r2_G-busca-x-modelo-v2_lm.json"
GEN = AQUI / "geracoes_pythia.json"
LMS = ["gpt2", "EleutherAI/pythia-410m"]
NB = 10000


@torch.no_grad()
def pontuar(m, tok, prompt, cont):   # = rodar_lm.pontuar_lm da R2
    p = tok(prompt)["input_ids"][-512:]
    c = tok(cont)["input_ids"]
    if not c:
        return float("nan")
    ids = torch.tensor([p + c])
    lp = torch.log_softmax(m(ids).logits[0, :-1].float(), -1)
    tgt = ids[0, 1:]
    return float(lp[torch.arange(len(tgt)), tgt][len(p) - 1:].sum())


def boot_razao(num, den, semente=0):
    rng = np.random.default_rng(semente)
    idx = rng.integers(0, len(num), size=(NB, len(num)))
    r = num[idx].mean(1) / den[idx].mean(1)
    return [float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))]


def boot(x, semente=0):
    rng = np.random.default_rng(semente)
    m = x[rng.integers(0, len(x), size=(NB, len(x)))].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--saida", default=str(AQUI / "resultado_n0.json"))
    ap.add_argument("--gen", default=str(GEN))
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--rapido", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    t0 = time.time()
    gb = json.loads((FILA / "r2_G-busca-x-modelo-v2_xl.json").read_text())
    gen = json.loads(Path(args.gen).read_text())
    lmj = json.loads(LMJ.read_text())
    pg = {(g["prompt_id"], g["semente"]): g for g in gen["geracoes"] if g["condicao"] == "pythia_T1_puro"}
    textos = gb["textos"][:3] if args.rapido else gb["textos"]
    lms = {n: (AutoTokenizer.from_pretrained(n), AutoModelForCausalLM.from_pretrained(n, torch_dtype=torch.float32).eval()) for n in LMS}
    por = {"pythia_hum": [], "pythia_self": [], "gpt2_hum": [], "gpt2_sobre_pythia": [], "n_validas": [], "prompt_id": []}
    for t in textos:
        h = t["continuacoes"]["humano"]["texto"]
        gs = [pg[(t["prompt_id"], s)] for s in (0, 1) if (t["prompt_id"], s) in pg and pg[(t["prompt_id"], s)]["valida"]]
        if not gs:
            continue
        tkP, mP = lms[LMS[1]]; tkG, mG = lms[LMS[0]]
        por["pythia_hum"].append(pontuar(mP, tkP, t["prompt"], h) / len(h))
        por["gpt2_hum"].append(pontuar(mG, tkG, t["prompt"], h) / len(h))
        por["pythia_self"].append(np.mean([pontuar(mP, tkP, t["prompt"], g["texto_64_calm"]) / max(len(g["texto_64_calm"]), 1) for g in gs]))
        por["gpt2_sobre_pythia"].append(np.mean([pontuar(mG, tkG, t["prompt"], g["texto_64_calm"]) / max(len(g["texto_64_calm"]), 1) for g in gs]))
        por["n_validas"].append(len(gs)); por["prompt_id"].append(t["prompt_id"])
        print(f"prompt {t['prompt_id']} ({time.time() - t0:.0f}s)", flush=True)
    A = {k: np.array(v, float) for k, v in por.items() if k != "prompt_id"}
    d_self = A["pythia_hum"] - A["pythia_self"]
    d_g2p = A["gpt2_hum"] - A["gpt2_sobre_pythia"]
    rself = {"n_prompts": int(len(d_self)), "delta_pythia_self_nat_car": float(d_self.mean()), "ic95": boot(d_self),
             "delta_gpt2_sobre_pythia_nat_car": float(d_g2p.mean()), "ic95_gpt2": boot(d_g2p),
             "R_P_pythia_sobre_gpt2": float(d_self.mean() / d_g2p.mean()), "ic95_R_P": boot_razao(d_self, d_g2p)}
    # R do CALM com o mesmo juiz (GPT-2) e o R_self/Δ_LM(CALM T1) do validador da R2
    tab, rcalm = {}, {}
    for esc in ("m", "l", "xl"):
        pp = lmj["por_escala"][esc]["por_prompt"]
        t1 = [v for v in pp["calm_car"] if v.startswith("T1_s")]
        def delta(fonte, x):
            hum = np.array(pp[f"{fonte}_car"]["humano"], float)
            o = np.nanmean(np.stack([np.array(pp[f"{fonte}_car"][s], float) for s in t1]), 0) if x == "T1" else np.array(pp[f"{fonte}_car"][x], float)
            return hum - o
        linhas = {}
        for x in ("T1", "embaralhado", "pythia_T05"):
            dc = delta("calm", x)
            dg = delta("gpt2", x); dpy = delta("EleutherAI/pythia-410m", x)
            dl = (dg + dpy) / 2
            ok = ~np.isnan(dc) & ~np.isnan(dl)
            linhas[x] = {"n": int(ok.sum()), "delta_calm": float(dc[ok].mean()), "delta_lm": float(dl[ok].mean()),
                         "razao_calm_lm": float(dc[ok].mean() / dl[ok].mean()), "ic95": boot_razao(dc[ok], dl[ok]),
                         "razao_calm_gpt2": float(dc[ok].mean() / dg[ok].mean()), "ic95_gpt2": boot_razao(dc[ok], dg[ok]),
                         "razao_calm_pythia": float(dc[ok].mean() / dpy[ok].mean()), "ic95_pythia": boot_razao(dc[ok], dpy[ok])}
        tab[esc] = linhas
        rcalm[esc] = {"R_calm_sobre_gpt2_T1": linhas["T1"]["razao_calm_gpt2"], "ic95": linhas["T1"]["ic95_gpt2"],
                      "R_self_pythia_sobre_delta_lm_calmT1": float(d_self.mean() / tab[esc]["T1"]["delta_lm"])}
    # leitura da lacuna 1 (regra do crítico)
    leit = {}
    for esc, L in tab.items():
        comuns = [L["embaralhado"]["razao_calm_lm"], L["pythia_T05"]["razao_calm_lm"]]
        if all(c >= 0.7 for c in comuns) and L["T1"]["razao_calm_lm"] < 0.7:
            leit[esc] = "amostrador sobredisperso (CALM concorda com os LMs nos X comuns; queda só nas próprias amostras)"
        elif all(c < 1 / 3 for c in comuns):
            leit[esc] = "modelo (CALM discrimina pouco também nos X comuns)"
        else:
            leit[esc] = "misto/inconclusivo"
    salvar_json(Path(args.saida), {
        "meta": metadados("r3 G-T1-exato-referencia N0: R_self da Pythia e tabela Δ_CALM/Δ_LM sobre X comuns",
                          id="r3_G-T1-exato-referencia", segundos=time.time() - t0),
        "config": {"geracoes": str(Path(args.gen).relative_to(EXP)) if Path(args.gen).is_relative_to(EXP) else args.gen,
                   "lm_r2": str(LMJ.relative_to(EXP)), "normalizacao": "nat por caractere (soma log p / nº de caracteres da continuação)",
                   "continuacao_pythia": "texto_64_calm (64 primeiros tokens do CALM da geração T=1 puro)", "bootstrap": f"por prompt, {NB}",
                   "humano_em_loop": "pendente: sem logp do CALM nos prompts do G-busca (exigiria GPU)", "rapido": args.rapido},
        "R_self_pythia": rself, "R_calm": rcalm, "tabela_delta_calm_sobre_delta_lm": tab, "leitura_lacuna1": leit,
        "por_prompt": {k: v for k, v in por.items()}})
    print(json.dumps({"R_self_pythia": rself, "R_calm": rcalm, "leitura": leit,
                      "tabela": {e: {x: (round(v["razao_calm_lm"], 3), np.round(v["ic95"], 3).tolist()) for x, v in L.items()} for e, L in tab.items()}},
                     indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
