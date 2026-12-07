"""r1 E-contexto-longo: contexto humano longo antes das mesmas 60 palavras concentra a cabeça?

5 documentos longos do WikiText-103 teste (>= 1100 palavras, fora dos 3 do E8). Prompt = palavras 1000–1059 (crus,
como no E8; --limpo detokeniza contexto e prompt nas duas condições), cortado no fim até múltiplo de 4 tokens.
Contexto = os c tokens imediatamente anteriores (c = 0, 256, 1024; múltiplos de 4, então a grade de blocos sobre as
60 palavras é a mesma). c1024_bos troca o 1º token do contexto por <|begin_of_text|> (mesmo comprimento).
Condições: N=2000 T=1/2: c0, c256, c1024, c1024_bos; N=200 T=1/2: c0_n200, c1024_n200 (fallback).
Sementes 0/1, 4 continuações x 64 tokens. Plano: PLANO.md.

Uso: python rodar.py --saida r1_E-contexto-longo.json [--modelo m] [--rapido] [--sem-ppl] [--limpo]
"""

from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

import numpy as np
import torch
from transformers import set_seed

import g3_comum as G
from calm_t6.registro import metadados, salvar_json
from calm_t6.upstream import carregar_calm, carregar_tokenizer, revisao_checkpoint

# (nome, tokens de contexto, BOS, N)
CONDICOES = [("c0", 0, False, 2000), ("c256", 256, False, 2000), ("c1024", 1024, False, 2000),
             ("c1024_bos", 1024, True, 2000), ("c0_n200", 0, False, 200), ("c1024_n200", 1024, False, 200)]
INICIO_PROMPT = 1000
N_DOCS = 5


def escolher_docs(docs, n=N_DOCS, minimo=1100):
    e8 = set(G.indices_docs_e8())
    longos = [i for i, d in enumerate(docs) if len(d.split()) >= minimo and i not in e8]
    passo = max(1, len(longos) // n)
    return longos[::passo][:n]


def montar(tokenizer, doc, limpo, k=4):
    fins = [m.end() for m in re.finditer(r"\S+", doc)]
    ini_p, fim_p = fins[INICIO_PROMPT - 1], fins[INICIO_PROMPT + G.PALAVRAS_POR_PROMPT - 1]
    ctx_raw, p_raw, resto_raw = doc[:ini_p], doc[ini_p:fim_p], doc[fim_p:]
    if limpo:
        ctx_t, p_t = G.detok_wikitext(ctx_raw), " " + G.detok_wikitext(p_raw)
    else:
        ctx_t, p_t = " ".join(ctx_raw.split()), " " + " ".join(p_raw.split())
    ctx_ids = tokenizer(ctx_t, add_special_tokens=False).input_ids
    p_ids = tokenizer(p_t, add_special_tokens=False).input_ids
    p_ids = p_ids[: len(p_ids) - len(p_ids) % k]
    real = " " + " ".join(resto_raw.split()[:48])
    return ctx_ids, p_ids, p_t, real


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modelo", default="m")
    ap.add_argument("--saida", required=True)
    ap.add_argument("--sementes", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--continuacoes", type=int, default=4)
    ap.add_argument("--novos-tokens", type=int, default=64)
    ap.add_argument("--inv-temp", type=int, default=2)
    ap.add_argument("--limpo", action="store_true")
    ap.add_argument("--dtype-pesos", choices=["fp32", "bf16"], default="fp32")
    ap.add_argument("--pedaco-cabeca", type=int, default=1250)
    ap.add_argument("--rapido", action="store_true", help="teste: 1 doc, 1 semente, 2 contin., 16 tokens, N/10")
    ap.add_argument("--sem-ppl", action="store_true")
    args = ap.parse_args()
    condicoes = CONDICOES
    if args.rapido:
        args.sementes, args.continuacoes, args.novos_tokens = [0], 2, 16
        condicoes = [(a, c, b, n // 10) for a, c, b, n in CONDICOES]
    inicio = time.time()
    device = G.dispositivo()
    tokenizer = carregar_tokenizer(args.modelo)
    modelo = carregar_calm(args.modelo, dtype={"fp32": torch.float32, "bf16": torch.bfloat16}[args.dtype_pesos],
                           device=device)
    k = modelo.patch_size
    docs = G.documentos()
    escolhidos = escolher_docs(docs)[:1] if args.rapido else escolher_docs(docs)
    entradas, geracoes, passos = [], [], []
    for di in escolhidos:
        ctx_ids, p_ids, p_t, real = montar(tokenizer, docs[di], args.limpo, k)
        entradas.append({"documento": di, "n_tokens_contexto_disponivel": len(ctx_ids), "prompt_ids": p_ids,
                         "prompt_texto": p_t, "continuacao_real": real})
        for nome, c, bos, n in condicoes:
            if len(ctx_ids) < c:
                raise RuntimeError(f"documento {di} tem só {len(ctx_ids)} tokens de contexto")
            ctx = ctx_ids[len(ctx_ids) - c:] if c else []
            if bos:
                ctx = [tokenizer.bos_token_id] + ctx[1:]
            ids = ctx + p_ids
            assert len(ids) % k == 0
            for s in args.sementes:
                set_seed(s)
                passo = G.fazer_passo_oficial(modelo, args.inv_temp, n, args.pedaco_cabeca)
                novos, regs, seg = G.gerar_lote(modelo, ids, args.continuacoes, args.novos_tokens, passo, device)
                base = {"condicao": nome, "contexto_tokens": c, "bos": bos, "n_amostras": n, "prompt_id": f"d{di}",
                        "semente": s, "prompt_texto": p_t, "prompt_juiz": p_t.strip()}
                ini = len(geracoes)
                G.registrar_geracoes(tokenizer, novos, regs, seg, base, ids, geracoes, passos, k)
                ctx4 = {tuple(ids[j:j + 4]) for j in range(len(ids) - 3)}
                for g in geracoes[ini:]:
                    t = g["tokens"]
                    gr = [tuple(t[j:j + 4]) for j in range(len(t) - 3)]
                    g["copia_4gramas_contexto"] = float(np.mean([x in ctx4 for x in gr])) if gr else 0.0
                print(f"d{di:<3d} {nome:11s} s{s}: {seg:6.1f}s | {geracoes[-1]['texto'][:60]!r}", flush=True)
    G.mediana_por_geracao(geracoes, passos)
    for g in geracoes:
        ps = [p for p in passos if p["condicao"] == g["condicao"] and p["prompt_id"] == g["prompt_id"]
              and p["semente"] == g["semente"] and p["continuacao"] == g["continuacao"]]
        g["fracao_fallback"] = float(np.mean([bool(p.get("fallback_total")) for p in ps])) if ps else None
    tempo_calm = time.time() - inicio
    pico = round(torch.cuda.max_memory_allocated() / 1e9, 2) if device == "cuda" else None
    del modelo
    if device == "cuda":
        torch.cuda.empty_cache()
    juiz_info = None if args.sem_ppl else G.preencher_ppl(geracoes, device)

    nomes = [c[0] for c in condicoes]
    resumo = {"geracao": G.resumir_condicoes(geracoes, passos, nomes), "pareado": {}}
    for nome in nomes:
        gs = [g for g in geracoes if g["condicao"] == nome]
        resumo["geracao"][nome]["copia_4gramas_contexto"] = float(np.mean([g["copia_4gramas_contexto"] for g in gs]))
        resumo["geracao"][nome]["fracao_fallback_media"] = float(np.mean([g["fracao_fallback"] for g in gs]))
    for a, b in (("c1024", "c0"), ("c256", "c0"), ("c1024_bos", "c1024"), ("c1024_n200", "c0_n200")):
        if a in nomes and b in nomes:
            d = {m: G.diferencas_pareadas(geracoes, m, a, b)
                 for m in ("log_fracao_bloco_mais_votado_mediana", "fracao_fallback", "repeticao_4gramas",
                           "the_the_por_100_palavras", "ppl_gpt2", "copia_4gramas_contexto",
                           "primeiro_4grama_repetido_bloco")}
            fa = resumo["geracao"][a].get("fracao_bloco_mais_votado_mediana")
            fb = resumo["geracao"][b].get("fracao_bloco_mais_votado_mediana")
            d["razao_fracao_top_mediana"] = fa / fb if (fa and fb) else None
            resumo["pareado"][f"{a}-{b}"] = d
    pares = {"c1024_vs_c0": G.pares_para_juiz(geracoes, "c1024", "c0"),
             "c256_vs_c0": G.pares_para_juiz(geracoes, "c256", "c0")}
    config = {**vars(args), "condicoes": [dict(zip(("nome", "contexto_tokens", "bos", "n"), c)) for c in condicoes],
              "documentos": escolhidos, "prompt": f"palavras {INICIO_PROMPT}–{INICIO_PROMPT + G.PALAVRAS_POR_PROMPT - 1}",
              "regra": f"oficial T=1/{args.inv_temp}", "calculo": "pesos fp32, autocast bf16 (como E8)",
              "ppl": "GPT-2 condicionada só às 60 palavras do prompt (igual em todas as condições)"}
    meta = metadados("r1 E-contexto-longo: contexto humano longo antes do prompt", id="r1_E-contexto-longo",
                     revisao_hf={"modelo": revisao_checkpoint(args.modelo), "autoencoder": revisao_checkpoint("autoencoder")},
                     juiz_ppl=juiz_info, dispositivo=device, segundos_calm=tempo_calm,
                     segundos_total=time.time() - inicio, pico_memoria_gpu_gb=pico)
    salvar_json(Path(args.saida), {"meta": meta, "config": config, "resumo": resumo, "entradas": entradas,
                                   "geracoes": geracoes, "passos": passos, "pares_juiz": pares})
    for nome in nomes:
        g = resumo["geracao"][nome]
        print(f"{nome:11s} top {g.get('fracao_bloco_mais_votado_mediana')} fallback {g.get('fallback_total_media')} "
              f"rep4 {g['repeticao_4gramas']:.3f} copia {g['copia_4gramas_contexto']:.3f}")
    print("salvo em", args.saida, f"({time.time() - inicio:.0f}s)")


if __name__ == "__main__":
    main()
