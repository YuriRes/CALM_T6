"""Comum aos itens D da rodada 2 (D-centroide-medoide, D-penalidade-latente). Cópia idêntica em cada pasta.

Gera em lote os 16 prompts de prompts_r2 (todos com 64 tokens) por semente, com um passo_fn por braço (mesma assinatura do
g3_comum.gerar_lote: passo_fn(h, ids, passo) -> (blocos (B, K), infos por linha)). O RNG do torch é reiniciado por
transformers.set_seed(semente) antes de cada braço; os braços que não usam o `random` do Python consomem o mesmo fluxo
de ruído do torch passo a passo (mesmo ruído), e a regra oficial usa o `random` do Python, à parte.
"""

from __future__ import annotations

import random
import time
from collections import Counter

import numpy as np
import torch
from transformers import set_seed

import g3_comum as G


@torch.no_grad()
def gerar_lote_multi(modelo, linhas_ids: list[list[int]], novos_tokens: int, passo_fn, device: str, autocast: bool = True):
    """Como g3_comum.gerar_lote, mas com um prompt diferente por linha (todos do mesmo comprimento, múltiplo de K)."""
    k = modelo.patch_size
    comp = {len(x) for x in linhas_ids}
    if len(comp) != 1 or next(iter(comp)) % k:
        raise ValueError("prompts precisam ter o mesmo comprimento, múltiplo de K")
    ids = torch.tensor(linhas_ids, dtype=torch.long, device=device)
    b = ids.shape[0]
    past, atual, registros = None, ids, []
    ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if (autocast and device == "cuda") \
        else torch.autocast(device_type="cpu", enabled=False)
    G.sincronizar(device)
    t0 = time.time()
    with ctx:
        for passo in range(novos_tokens // k):
            emb = modelo.transformer.embed_tokens(atual).reshape(b, atual.shape[1] // k, -1)
            emb = modelo.embed_proj(emb)
            out = modelo.transformer(inputs_embeds=emb, past_key_values=past, use_cache=True)
            past = out.past_key_values
            h = out[0][:, -1, :]
            blocos, infos = passo_fn(h, ids, passo)
            blocos = blocos.to(device=device, dtype=torch.long)
            ids = torch.cat([ids, blocos], dim=1)
            atual = blocos
            registros.append(infos)
    G.sincronizar(device)
    novos = ids[:, len(linhas_ids[0]):].tolist()
    return novos, registros, time.time() - t0


def diag_candidatos(tuplas: list[tuple], escolhido: tuple, inv_temp: int) -> dict:
    """Diagnóstico do lote de candidatos decodificados: contrafactual da regra oficial e posição do bloco escolhido."""
    c = Counter(tuplas)
    maior = max(c.values())
    return {"fallback_oficial_contrafactual": maior < inv_temp, "fracao_bloco_mais_votado": maior / len(tuplas),
            "blocos_distintos": len(c), "contagem_escolhido": c.get(tuple(escolhido), 0),
            "escolhido_entre_candidatos": tuple(escolhido) in c,
            "escolhido_e_o_mais_votado": c.get(tuple(escolhido), 0) == maior}


def rodar_bracos(modelo, tokenizer, prompts: list[dict], bracos: dict, sementes: list[int], novos_tokens: int, device: str):
    """bracos = {nome: fabrica() -> passo_fn}. Devolve (geracoes, passos, segundos por braço)."""
    k = modelo.patch_size
    geracoes, passos, tempos = [], [], {}
    grupos = {}                                   # um lote por comprimento de prompt (ordem fixa)
    for j, p in enumerate(prompts):
        grupos.setdefault(len(p["prompt_ids"]), []).append(j)
    for cond, fabrica in bracos.items():
        t0 = time.time()
        for s in sementes:
            set_seed(s)
            novos, regs, seg = [None] * len(prompts), [], 0.0
            for comp in sorted(grupos):
                js = grupos[comp]
                nv, rg, sg = gerar_lote_multi(modelo, [prompts[j]["prompt_ids"] for j in js], novos_tokens, fabrica(), device)
                seg += sg
                for a, j in enumerate(js):
                    novos[j] = nv[a]
                for pi, infos in enumerate(rg):
                    if len(regs) <= pi:
                        regs.append([None] * len(prompts))
                    for a, j in enumerate(js):
                        regs[pi][j] = infos[a]
            for j, toks in enumerate(novos):
                p = prompts[j]
                txt = G.texto_de(tokenizer, toks)
                blocos = [toks[i:i + k] for i in range(0, len(toks), k)]
                geracoes.append({"condicao": cond, "prompt_id": p["prompt_id"], "documento": p["documento"], "semente": s,
                                 "continuacao": 0, "prompt_texto": p["prompt_texto"], "tokens": toks, "blocos": blocos,
                                 "texto": txt, "segundos_lote": seg, "tokens_por_segundo": len(novos) * len(toks) / seg,
                                 "repeticao_4gramas": G.repeticao_4gramas(toks),
                                 "primeiro_4grama_repetido_bloco": G.primeiro_4grama_repetido_bloco(toks, k),
                                 "the_the_por_100_palavras": G.the_the_por_100(txt),
                                 "diversidade_blocos": len({tuple(b) for b in blocos}) / max(len(blocos), 1)})
            for pi, infos in enumerate(regs):
                for j, info in enumerate(infos):
                    passos.append({"condicao": cond, "prompt_id": prompts[j]["prompt_id"], "semente": s, "continuacao": 0,
                                   "passo": pi, **info})
            print(f"{cond:14s} s{s}: {seg:6.1f}s | {geracoes[-1]['texto'][:70]!r}", flush=True)
        tempos[cond] = time.time() - t0
    return geracoes, passos, tempos


def humanos_como_geracoes(tokenizer, prompts: list[dict], k: int = 4) -> list[dict]:
    out = []
    for p in prompts:
        toks = p["humano_ids"]
        txt = tokenizer.decode(toks)
        blocos = [toks[i:i + k] for i in range(0, len(toks), k)]
        out.append({"condicao": "humano", "prompt_id": p["prompt_id"], "documento": p["documento"], "semente": None,
                    "continuacao": 0, "prompt_texto": p["prompt_texto"], "tokens": toks, "texto": txt,
                    "repeticao_4gramas": G.repeticao_4gramas(toks), "the_the_por_100_palavras": G.the_the_por_100(txt),
                    "diversidade_blocos": len({tuple(b) for b in blocos}) / max(len(blocos), 1)})
    return out


def taxa(passos, cond, campo):
    v = [bool(p[campo]) for p in passos if p["condicao"] == cond and campo in p]
    return float(np.mean(v)) if v else None


def razao_ppl(geracoes, a, b):
    ga = [g for g in geracoes if g["condicao"] == a and g.get("ppl_gpt2") == g.get("ppl_gpt2") and "ppl_gpt2" in g]
    gb = [g for g in geracoes if g["condicao"] == b and g.get("ppl_gpt2") == g.get("ppl_gpt2") and "ppl_gpt2" in g]
    if not ga or not gb:
        return None
    return float(np.exp(np.mean([np.log(g["ppl_gpt2"]) for g in ga]) - np.mean([np.log(g["ppl_gpt2"]) for g in gb])))


def razao_ppl_pareada(geracoes, a, b):
    """exp(média pareada de log ppl_a − log ppl_b), IC por bootstrap de prompts (cluster)."""
    for g in geracoes:
        if g.get("ppl_gpt2") and g["ppl_gpt2"] == g["ppl_gpt2"]:
            g["log_ppl_gpt2"] = float(np.log(g["ppl_gpt2"]))
    d = G.diferencas_pareadas(geracoes, "log_ppl_gpt2", a, b)
    c = d["por_prompt_cluster"]
    if c["media"] is None:
        return None
    return {"razao": float(np.exp(c["media"])), "ic95": [float(np.exp(c["ic95"][0])), float(np.exp(c["ic95"][1]))],
            "n_grupos": c["n_grupos"]}


def textos_cegos(geracoes, semente=99):
    rng = random.Random(semente)
    textos = [{"id_cego": None, "prompt": g["prompt_texto"], "texto": g["texto"],
               "gabarito": {"condicao": g["condicao"], "prompt_id": g["prompt_id"], "semente": g["semente"]}}
              for g in geracoes]
    rng.shuffle(textos)
    gab = {}
    for i, t in enumerate(textos):
        t["id_cego"] = f"t{i:03d}"
        gab[t["id_cego"]] = t.pop("gabarito")
    return textos, gab
