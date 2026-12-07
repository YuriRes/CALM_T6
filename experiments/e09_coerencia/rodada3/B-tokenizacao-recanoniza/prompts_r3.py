"""Prompts da rodada 3 (cópia idêntica em B-tokenizacao-recanoniza e G-ruido-comum-pareado).

Os 16 primeiros são os da âncora (prompts16.json, copiado de rodada2/G-ancora-pythia; ids a00..a15). Os demais (b00..) vêm de
documentos do WikiText-103 teste não usados na âncora (ordem crescente, d % 3 == 1 primeiro, depois d % 3 == 0), com a MESMA
construção: detok_wikitext, BOS + tokens do CALM até o maior lp ≤ 80 múltiplo de 4 cujo token seguinte começa palavra;
humano = 160 tokens seguintes.
"""
from __future__ import annotations

import json
from pathlib import Path

import g3_comum as G

ARQ = Path(__file__).with_name("prompts16.json")


def prompts_r3(tok, n: int = 30, tokens_humano: int = 160) -> list[dict]:
    itens = json.loads(ARQ.read_text(encoding="utf-8"))["itens"]
    out = []
    for x in itens[:n]:
        h = tok(x["humano_texto"], add_special_tokens=False).input_ids[:tokens_humano]
        out.append({"prompt_id": x["prompt_id"], "documento": x["documento"], "prompt_ids": list(x["prompt_ids"]),
                    "prompt_texto": x["prompt_texto"], "humano_ids": h, "humano_texto": tok.decode(h)})
    usados = {x["documento"] for x in itens}
    docs = G.documentos()
    ordem = [d for d in range(len(docs)) if d % 3 == 1 and d not in usados] + [d for d in range(len(docs)) if d % 3 == 0 and d not in usados]
    for d in ordem:
        if len(out) >= n:
            break
        ids = [tok.bos_token_id] + tok(G.detok_wikitext(docs[d]), add_special_tokens=False).input_ids
        if len(ids) < 80 + tokens_humano + 1:
            continue
        lp = next((c for c in range(80, 47, -4) if tok.decode([ids[c]]).startswith((" ", "\n"))), 80)
        h = ids[lp:lp + tokens_humano]
        out.append({"prompt_id": f"b{len(out) - 16:02d}", "documento": d, "prompt_ids": ids[:lp],
                    "prompt_texto": tok.decode(ids[:lp], skip_special_tokens=True), "humano_ids": h, "humano_texto": tok.decode(h)})
    return out
