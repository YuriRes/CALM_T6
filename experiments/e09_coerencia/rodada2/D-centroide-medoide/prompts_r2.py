"""Prompts da rodada 2 para os itens de geração do grupo 3 (D-centroide-medoide, D-penalidade-latente). Cópia idêntica em
cada pasta que usa.

Usa os MESMOS 16 prompts do G-ancora-pythia (`prompts16.json`, copiado de rodada2/G-ancora-pythia/ para esta pasta):
WikiText-103 teste limpo (detok_wikitext), BOS + tokens do CALM até o maior múltiplo de 4 ≤ 80 com corte entre palavras
(76 ou 80 tokens), continuação humana = texto seguinte. Assim o braço oficial dos D é comparável ao CALM-M oficial
da âncora (mesmos prompts e regra) e os pares D são montados pelo montar_pares.py do G-ancora-pythia.
Se prompts16.json faltar, cai no conjunto de reserva (docs 0, 3, 6, ...; 64 tokens limpos, sem BOS).
Os prompts têm 2 comprimentos (76 e 80): d_comum gera um lote por comprimento.
"""

from __future__ import annotations

import json
from pathlib import Path

import g3_comum as G

ARQUIVO = Path(__file__).with_name("prompts16.json")


def prompts_r2(tokenizer, n: int = 16, tokens_humano: int = 160) -> list[dict]:
    if ARQUIVO.exists():
        itens = json.loads(ARQUIVO.read_text(encoding="utf-8"))["itens"]
        saida = []
        for x in itens[:n]:
            h = tokenizer(x["humano_texto"], add_special_tokens=False).input_ids[:tokens_humano]
            saida.append({"prompt_id": x["prompt_id"], "documento": x["documento"], "prompt_ids": list(x["prompt_ids"]),
                          "prompt_texto": x["prompt_texto"], "humano_ids": h, "humano_texto": tokenizer.decode(h),
                          "fonte_prompts": "G-ancora-pythia/prompts16.json"})
        return saida
    docs = G.documentos()
    saida = []
    for i in range(0, len(docs), 3):
        ids = tokenizer(G.detok_wikitext(docs[i]), add_special_tokens=False).input_ids
        if len(ids) < 64 + tokens_humano:
            continue
        p, h = ids[:64], ids[64:64 + tokens_humano]
        saida.append({"prompt_id": f"p{len(saida):02d}", "documento": i, "prompt_ids": p, "humano_ids": h,
                      "prompt_texto": tokenizer.decode(p), "humano_texto": tokenizer.decode(h), "fonte_prompts": "reserva"})
        if len(saida) == n:
            break
    return saida
