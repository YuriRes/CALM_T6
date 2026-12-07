"""bk_T1-juiz-320 — confundidores dos textos que irão ao juiz (3050): rep4 e afins (confund.py) e ppl GPT-2 / Pythia-1b.

Fontes: --calm (rodar.py --so-t1: textos[].continuacoes {humano, calm_<m>_T1_s<s>}) e --pythia (gerar.py: geracoes[]
{prompt_id, condicao, semente, texto}). Normalização ÚNICA de formato antes de medir: montar_lote.limpar_artefatos (r4) no
prompt e na continuação, e corte nas primeiras --palavras (96) palavras (mesmo teto do juiz).
ppl: NLL média por token da continuação dada <|endoftext|> + prompt (cálculo de r5_D pontuar_g.nll_lote), bruta e
dedup (4-gramas de tokens repetidos fora; 3 primeiros sempre contam). GPT-2 (124M) e Pythia-1b em fp16 na GPU.
Saída: por texto {prompt_id, documento, condicao, semente, feats, nll_gpt2, nll_pythia1b, ...} + médias por condição.
Uso: $PY confund_lm.py --calm X.json --pythia Y.json --saida Z.json [--rapido] [--dispositivo cuda]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

AQUI = Path(__file__).resolve().parent
EXP = AQUI.parents[2]
os.environ.setdefault("HF_HOME", str(EXP.parent / "_dados" / "hf"))
sys.path.insert(0, str(AQUI))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from confund import feats  # noqa: E402
from montar_lote_r4 import limpar_artefatos  # noqa: E402
from calm_t6.registro import metadados, salvar_json  # noqa: E402

PONTUADORES = {"gpt2": "gpt2", "pythia1b": "EleutherAI/pythia-1b"}


def dedup_mask(ic):
    vistos, mk = set(), []
    for i in range(len(ic)):
        if i < 3:
            mk.append(True); continue
        g = tuple(ic[i - 3:i + 1]); mk.append(g not in vistos); vistos.add(g)
    return np.array(mk)


@torch.no_grad()
def nll_lote(m, tp, prompt, conts, dev, lote=16):
    ip = [tp.eos_token_id] + tp(prompt)["input_ids"]
    out = []
    for i in range(0, len(conts), lote):
        ics = [tp(" " + c)["input_ids"] or [tp.eos_token_id] for c in conts[i:i + lote]]
        L = len(ip) + max(len(x) for x in ics)
        ids = torch.full((len(ics), L), tp.eos_token_id, dtype=torch.long)
        am = torch.zeros((len(ics), L), dtype=torch.long)
        for r, ic in enumerate(ics):
            ids[r, :len(ip) + len(ic)] = torch.tensor(ip + ic); am[r, :len(ip) + len(ic)] = 1
        lp = torch.log_softmax(m(input_ids=ids.to(dev), attention_mask=am.to(dev)).logits[:, :-1].float(), -1).cpu()
        for r, ic in enumerate(ics):
            alvo = ids[r, 1:len(ip) + len(ic)]
            nll = -lp[r, :len(alvo)].gather(1, alvo[:, None])[:, 0].numpy()[len(ip) - 1:]
            out.append((nll, ic))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calm", required=True)
    ap.add_argument("--pythia", default=None)
    ap.add_argument("--saida", required=True)
    ap.add_argument("--palavras", type=int, default=96)
    ap.add_argument("--dispositivo", default="cuda")
    ap.add_argument("--rapido", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    calm = json.load(open(args.calm))
    textos = calm["textos"][:3] if args.rapido else calm["textos"]
    por_pid = {t["prompt_id"]: t for t in textos}
    registros = []   # (prompt_id, documento, condicao, semente, texto bruto)
    for t in textos:
        for cond, c in t["continuacoes"].items():
            if cond == "humano" or c.get("valida", True):
                nome = cond.rsplit("_s", 1)[0] if "_T1_s" in cond else cond
                registros.append([t["prompt_id"], t["documento"], nome, c.get("semente", 0), c["texto"]])
    if args.pythia and Path(args.pythia).exists():
        for g in json.load(open(args.pythia))["geracoes"]:
            if g["prompt_id"] in por_pid:
                registros.append([g["prompt_id"], g["documento"], g["condicao"], g["semente"], g["texto"]])
    elif args.pythia:
        print("AVISO: arquivo Pythia ausente:", args.pythia, flush=True)
    for r in registros:
        r.append(" ".join([w for w in limpar_artefatos(r[4]).split(" ") if w][:args.palavras]))
    saida = [{"prompt_id": r[0], "documento": r[1], "condicao": r[2], "semente": r[3], "texto_norm": r[5],
              **feats(r[5])} for r in registros]
    tempos = {}
    for chave, nome in PONTUADORES.items():
        t1 = time.time()
        tp = AutoTokenizer.from_pretrained(nome)
        dt = torch.float16 if args.dispositivo == "cuda" else torch.float32
        m = AutoModelForCausalLM.from_pretrained(nome, torch_dtype=dt).eval().to(args.dispositivo)
        grupos = defaultdict(list)
        for i, r in enumerate(registros):
            grupos[r[0]].append(i)
        for k, (pid, idx) in enumerate(grupos.items()):
            prompt = limpar_artefatos(por_pid[pid]["prompt"])
            res = nll_lote(m, tp, prompt, [registros[i][5] for i in idx], args.dispositivo)
            for i, (nll, ic) in zip(idx, res):
                mk = dedup_mask(ic)
                saida[i][f"nll_{chave}"] = float(nll.mean())
                saida[i][f"nll_{chave}_dedup"] = float(nll[mk].mean())
                saida[i][f"ppl_{chave}"] = float(np.exp(nll.mean()))
            if k % 40 == 0:
                print(f"{chave}: prompt {k + 1}/{len(grupos)} ({time.time() - t0:.0f}s)", flush=True)
        del m
        if args.dispositivo == "cuda":
            torch.cuda.empty_cache()
        tempos[chave] = time.time() - t1
    resumo = {}
    conds = sorted({s["condicao"] for s in saida})
    for c in conds:
        xs = [s for s in saida if s["condicao"] == c]
        resumo[c] = {"n": len(xs), **{k: float(np.mean([s[k] for s in xs])) for k in
                                      ("rep4", "rep_car10", "n_palavras", "the_the_100p", "nll_gpt2", "nll_pythia1b",
                                       "nll_pythia1b_dedup", "ppl_gpt2", "ppl_pythia1b")}}
    print(json.dumps(resumo, indent=1, ensure_ascii=False))
    salvar_json(Path(args.saida), {
        "meta": metadados("bk_T1-juiz-320: confundidores (rep4, ppl GPT-2/Pythia-1b) dos textos do juiz",
                          id="bk_T1-juiz-320_confund", segundos=time.time() - t0, tempos_s=tempos),
        "config": {"calm": args.calm, "pythia": args.pythia, "palavras": args.palavras, "pontuadores": PONTUADORES,
                   "dispositivo": args.dispositivo, "sha256_lista": calm.get("config", {}).get("sha256_lista"),
                   "normalizacao": "montar_lote.limpar_artefatos (r4) + primeiras N palavras",
                   "nll": "média por token da continuação dado <|endoftext|> + prompt normalizado; dedup = 4-gramas de tokens repetidos fora"},
        "resumo_por_condicao": resumo, "textos": saida})
    print("salvo em", args.saida, f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
