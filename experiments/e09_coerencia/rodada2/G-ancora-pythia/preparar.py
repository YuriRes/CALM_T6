"""G-ancora-pythia (rodada 2, N0, CPU no Linux): prompts da âncora e gerações do Pythia-410m.

Gera:
  prompts16.json         16 prompts WikiText-103 teste (limpos, BOS + 79 tokens do CALM = 80, múltiplo de 4) e a
                         continuação humana de cada um (sem texto humano, os prompts livres da rodada 1 ficam fora).
  pythia_16.json         Pythia-410m nos 16 prompts x sementes 0/1 x {T=1 top-p 0,9; T=0,5}, 200 tokens novos.
  pythia_T05_gv2.json    Pythia-410m T=0,5 nos 50 prompts do G-busca-x-modelo-v2 (128 tokens crus, sem BOS: o tokenizador não põe),
                         continuação retokenizada no tokenizador do CALM e cortada em 64 tokens.
Uso: CALM_T6/.venv/bin/python anc_preparar.py [--rapido]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

AQUI = Path(__file__).resolve().parent
EXP = AQUI.parents[2]
os.environ.setdefault("HF_HOME", str(EXP.parent / "_dados" / "hf"))
sys.path.insert(0, str(AQUI))

import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

import g3_comum as G  # noqa: E402  (cópia de rodada1/A-prompt-limpo/g3_comum.py)
from calm_t6.registro import metadados, salvar_json  # noqa: E402
from calm_t6.upstream import carregar_tokenizer  # noqa: E402

PYTHIA = "EleutherAI/pythia-410m"
LP16 = 80              # tokens do prompt da âncora (com BOS), múltiplo de 4
LP_GV2, L_GV2 = 128, 64
E_DOCS_INICIO = 1000   # mesma janela do E-contexto-longo da rodada 1 (palavra 1000)
CONFIGS = {"pythia_p09": {"temperature": 1.0, "top_p": 0.9}, "pythia_T05": {"temperature": 0.5, "top_p": 1.0}}


def docs_ancora(docs):
    """(doc, origem, palavra_inicial). A/B/D da rodada 1 (E8: 0, 20, 40), E (5 docs, palavra 1000) e 8 extras."""
    e8 = G.indices_docs_e8()
    longos = [i for i, d in enumerate(docs) if len(d.split()) >= 1100 and i not in set(e8)]
    e_docs = longos[::max(1, len(longos) // 5)][:5]                  # = escolher_docs do E-contexto-longo
    usados = set(e8) | set(e_docs)
    extras = [d for d in sorted(range(len(docs)), reverse=True) if d % 3 == 2 and d not in usados][:8]
    return ([(d, "r1_ABD_E8", 0) for d in e8] + [(d, "r1_E", E_DOCS_INICIO) for d in e_docs]
            + [(d, "extra_r2", 0) for d in sorted(extras)])


def janela(doc, palavra):
    if palavra == 0:
        return doc
    fins = [m.start() for m in re.finditer(r"\S+", doc)]
    return doc[fins[palavra]:]


@torch.no_grad()
def gerar_pythia(m, tp, textos, cfg, semente, novos, lote=8):
    tp.padding_side = "left"
    tp.pad_token = tp.eos_token
    saidas = []
    for i in range(0, len(textos), lote):
        enc = tp(textos[i:i + lote], return_tensors="pt", padding=True)
        torch.manual_seed(semente * 100003 + i)
        out = m.generate(**enc, do_sample=True, temperature=cfg["temperature"], top_p=cfg["top_p"], top_k=0,
                         max_new_tokens=novos, min_new_tokens=novos, pad_token_id=tp.eos_token_id)
        for j in range(out.shape[0]):
            saidas.append(tp.decode(out[j, enc["input_ids"].shape[1]:], skip_special_tokens=True))
        print(f"  lote {i // lote + 1}: {saidas[-1][:80]!r}", flush=True)
    return saidas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rapido", action="store_true")
    ap.add_argument("--n-gv2", type=int, default=50)
    ap.add_argument("--novos16", type=int, default=200)
    ap.add_argument("--novos-gv2", type=int, default=110)
    ap.add_argument("--threads", type=int, default=6)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    t0 = time.time()
    out_dir = AQUI / ("_saida_teste" if args.rapido else ".")
    out_dir.mkdir(exist_ok=True)
    tc = carregar_tokenizer("m")
    bos = tc.bos_token_id
    docs = G.documentos()

    # ---------------- 16 prompts da âncora
    itens = []
    for d, origem, pal in docs_ancora(docs):
        limpo = G.detok_wikitext(janela(docs[d], pal))
        ids = [bos] + tc(limpo, add_special_tokens=False).input_ids
        # maior lp <= 80, múltiplo de 4, cujo token seguinte começa palavra (o corte cai entre palavras)
        lp = next((c for c in range(LP16, 47, -4) if tc.decode([ids[c]]).startswith((" ", "\n"))), LP16)
        itens.append({"prompt_id": f"a{len(itens):02d}", "documento": d, "origem": origem, "palavra_inicial": pal,
                      "n_tokens_prompt": lp,
                      "prompt_ids": ids[:lp], "prompt_texto": tc.decode(ids[:lp], skip_special_tokens=True),
                      "humano_texto": tc.decode(ids[lp:lp + 400], skip_special_tokens=True)})
    if args.rapido:
        itens = itens[:2]
    salvar_json(out_dir / "prompts16.json", {
        "meta": metadados("r2 G-ancora-pythia: 16 prompts da âncora", id="r2_G-ancora-pythia"),
        "config": {"formato": "detok_wikitext (g3_comum) da janela; BOS + tokens do CALM até lp (maior múltiplo de 4 <= 80 com corte entre palavras); humano = 400 tokens seguintes",
                   "docs": "rodada 1 A/B/D (E8: docs 0, 20, 40, início), E (5 docs, palavra 1000), 8 extras d%3==2 do fim",
                   "nota": "os prompts livres da rodada 1 (livre0/livre1) ficam fora: não têm continuação humana"},
        "itens": itens})
    print(f"{len(itens)} prompts da âncora", flush=True)

    tp = AutoTokenizer.from_pretrained(PYTHIA)
    m = AutoModelForCausalLM.from_pretrained(PYTHIA, torch_dtype=torch.float32).eval()
    commit = getattr(m.config, "_commit_hash", None)
    novos16 = 24 if args.rapido else args.novos16
    gens = []
    for nome, cfg in CONFIGS.items():
        for s in (0, 1):
            print(f"{nome} semente {s}", flush=True)
            txt = gerar_pythia(m, tp, [x["prompt_texto"] for x in itens], cfg, s + (10 if nome == "pythia_T05" else 0),
                               novos16)
            for x, t in zip(itens, txt):
                gens.append({"prompt_id": x["prompt_id"], "documento": x["documento"], "condicao": nome, "semente": s,
                             "modelo": PYTHIA, "temperatura": cfg["temperature"], "top_p": cfg["top_p"],
                             "novos_tokens": novos16, "texto": t, "n_palavras": len(t.split())})
    t16 = time.time() - t0
    salvar_json(out_dir / "pythia_16.json", {
        "meta": metadados("r2 G-ancora-pythia: Pythia-410m nos 16 prompts", id="r2_G-ancora-pythia",
                          modelo=PYTHIA, commit_hf=commit, segundos=t16),
        "config": {"configs": CONFIGS, "sementes": [0, 1], "novos_tokens": novos16, "min_new_tokens": novos16,
                   "nota": "min_new_tokens = max_new_tokens (sem EOS precoce); top_k=0; CPU fp32; entrada = prompt_texto"},
        "geracoes": gens})

    # ---------------- 50 prompts do G-v2 (Pythia T=0,5, retokenizado no CALM)
    n_gv2 = 2 if args.rapido else args.n_gv2
    sel = []
    for d in sorted(range(len(docs)), key=lambda i: (i % 3, i)):
        ids = tc(docs[d])["input_ids"]
        if len(ids) >= LP_GV2 + L_GV2:
            sel.append((d, ids[:LP_GV2]))
        if len(sel) == n_gv2:
            break
    textos = [tc.decode(ip, skip_special_tokens=True) for _, ip in sel]
    novos = 30 if args.rapido else args.novos_gv2
    print("G-v2: Pythia T=0,5", flush=True)
    conts = gerar_pythia(m, tp, textos, CONFIGS["pythia_T05"], 7, novos)
    itens_g = []
    for (d, ip), pt, ct in zip(sel, textos, conts):
        cid = tc(ct, add_special_tokens=False).input_ids
        itens_g.append({"documento": d, "prompt_ids_calm": ip, "prompt_texto": pt, "texto_pythia": ct,
                        "cont_ids_calm": cid[:L_GV2], "n_tokens_calm": len(cid),
                        "valida": len(cid) >= L_GV2})
    salvar_json(out_dir / "pythia_T05_gv2.json", {
        "meta": metadados("r2 G-ancora-pythia: Pythia-410m T=0,5 nos prompts do G-busca-x-modelo-v2",
                          id="r2_G-ancora-pythia", modelo=PYTHIA, commit_hf=commit, segundos_total=time.time() - t0),
        "config": {"temperatura": 0.5, "top_p": 1.0, "semente": 7, "novos_tokens_pythia": novos,
                   "prompts": "documentos na ordem (d % 3, d) com >= 192 tokens do CALM; 128 primeiros (sem BOS), decodificados",
                   "retokenizacao": "tokenizador do CALM, add_special_tokens=False, 64 primeiros tokens"},
        "itens": itens_g})
    print(f"pronto ({time.time() - t0:.0f}s); G-v2 válidos: {sum(x['valida'] for x in itens_g)}/{len(itens_g)}")


if __name__ == "__main__":
    main()
