"""Geração pareada com números aleatórios comuns (CRN) — rodada 3. Cópia idêntica em B-tokenizacao-recanoniza e G-ruido-comum-pareado.

* Laço SEM cache KV: a cada passo, forward completo do contexto atual (permite trocar o contexto, ex.: recanonizar).
  Linhas com contextos de comprimentos diferentes são agrupadas por comprimento (sem padding; exato).
* Passo oficial (algoritmo 2: N amostras da cabeça, argmax do decoder, votação T=1/n com pesos C(c, m)), com a
  fonte de aleatoriedade trocável:
    - crn=False ("semente global"): ruído torch.rand no gerador global do dispositivo (como o oficial) e escolha com
      o `random` do Python, ambos semeados por set_seed(semente) no início do braço;
    - crn=True: ruído U(−½,½) de um torch.Generator de CPU semeado por sha256(semente, prompt, passo), e a escolha com
      random.Random(sha256(semente, prompt, passo, "escolha")) — independentes do braço, do lote e da ordem de consumo.
* A amostra da cabeça é exatamente MLPGenerator.sample com o ruído dado (amostrar_cabeca).
"""
from __future__ import annotations

import hashlib
import math
import random
import time
from collections import Counter

import torch
from transformers import set_seed

from calm_t6.brier import decodificar_argmax


def semente_hash(*partes) -> int:
    return int.from_bytes(hashlib.sha256("|".join(map(str, partes)).encode()).digest()[:8], "little") & ((1 << 63) - 1)


@torch.no_grad()
def amostrar_cabeca(cabeca, h, ruido):
    """Igual a MLPGenerator.sample com o ruído dado. h (B, H), ruido (B, n, R) -> z (B, n, D)."""
    ne = cabeca.norm_noise(cabeca.noise_embd(ruido))
    hs = cabeca.norm_hidden(cabeca.hidden_embd(h)).unsqueeze(1).expand(-1, ruido.shape[1], -1)
    for bloco in cabeca.mlp_blocks:
        ne = bloco(ne, hs)
    return cabeca.final_layer(ne)


class Fonte:
    """Fonte de aleatoriedade de um braço (crn ou semente global)."""

    def __init__(self, crn: bool, semente: int):
        self.crn, self.semente = crn, semente

    def iniciar(self):
        set_seed(self.semente)          # vale para o modo global; inofensivo no CRN

    def ruido(self, chaves, passo, n, r, device, dtype):
        if not self.crn:
            return torch.rand((len(chaves), n, r), device=device, dtype=dtype) - 0.5
        lin = []
        for c in chaves:
            g = torch.Generator().manual_seed(semente_hash(self.semente, c, passo))
            lin.append(torch.rand((n, r), generator=g) - 0.5)
        return torch.stack(lin).to(device=device, dtype=dtype)

    def rng_escolha(self, chave, passo):
        return random.Random(semente_hash(self.semente, chave, passo, "escolha")) if self.crn else random


def escolher(blocos: list[tuple], inv_temp: int, rng) -> tuple[tuple, dict]:
    """Regra do temperature_sampling oficial (= calm_t6.temperatura.escolher_com_temperatura) com rng explícito."""
    contagens = Counter(blocos)
    for m in range(inv_temp, 0, -1):
        cand = {x: c for x, c in contagens.items() if c >= m}
        if cand:
            escolhido = rng.choices(list(cand.keys()), weights=[math.comb(c, m) for c in cand.values()], k=1)[0]
            break
    maior = max(contagens.values())
    return escolhido, {"m_usado": m, "fallback_total": inv_temp > 1 and m == 1, "maior_contagem": maior,
                       "fracao_bloco_mais_votado": maior / len(blocos), "blocos_distintos": len(contagens)}


def fazer_passo(modelo, inv_temp: int, n: int, fonte: Fonte, pedaco: int = 1250, pedaco_dec: int = 4096):
    n_ef = 1 if inv_temp == 1 else n
    cab = modelo.generative_head

    @torch.no_grad()
    def passo(h, chaves, p):
        b = h.shape[0]
        eps = fonte.ruido(chaves, p, n_ef, cab.noise_size, h.device, h.dtype)
        zs = [amostrar_cabeca(cab, h, eps[:, i:i + pedaco]) for i in range(0, n_ef, pedaco)]
        z = torch.cat(zs, 1)
        bl = decodificar_argmax(modelo.ae_model, z.reshape(b * n_ef, -1), pedaco_dec).reshape(b, n_ef, -1).tolist()
        out, infos = [], []
        for c, linha in zip(chaves, bl):
            x, info = escolher([tuple(t) for t in linha], inv_temp, fonte.rng_escolha(c, p))
            out.append(list(x)); infos.append(info)
        return out, infos
    return passo


@torch.no_grad()
def h_ultimo(modelo, ctxs: list[list[int]], device):
    """h do último bloco de cada contexto (comprimentos múltiplos de K), agrupando por comprimento."""
    k = modelo.patch_size
    hs = [None] * len(ctxs)
    grupos = {}
    for i, c in enumerate(ctxs):
        grupos.setdefault(len(c), []).append(i)
    for comp, idx in sorted(grupos.items()):
        ids = torch.tensor([ctxs[i] for i in idx], device=device)
        emb = modelo.embed_proj(modelo.transformer.embed_tokens(ids).reshape(len(idx), comp // k, -1))
        out = modelo.transformer(inputs_embeds=emb, use_cache=False)[0][:, -1, :]
        for a, i in enumerate(idx):
            hs[i] = out[a]
    return torch.stack(hs)


def recanonizar(tok, cont: list[int]) -> list[int]:
    return tok(tok.decode(cont, clean_up_tokenization_spaces=False), add_special_tokens=False).input_ids


@torch.no_grad()
def gerar(modelo, prompts: list[dict], n_blocos: int, passo_fn, device, autocast: bool, tok=None, recanoniza=False):
    """prompts: [{prompt_id, prompt_ids}] (comprimento múltiplo de K). Devolve (continuações, infos por passo, log de troca, s)."""
    k = modelo.patch_size
    chaves = [p["prompt_id"] for p in prompts]
    conts = [[] for _ in prompts]
    regs, trocas = [], []
    ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if (autocast and device == "cuda") \
        else torch.autocast(device_type="cpu", enabled=False)
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    with ctx:
        for p in range(n_blocos):
            h = h_ultimo(modelo, [pr["prompt_ids"] + c for pr, c in zip(prompts, conts)], device)
            blocos, infos = passo_fn(h, chaves, p)
            tp = []
            for i, b in enumerate(blocos):
                conts[i] = conts[i] + [int(x) for x in b]
                if recanoniza:
                    novo = recanonizar(tok, conts[i])
                    precisa = novo != conts[i]
                    aplicavel = precisa and (len(novo) - len(conts[i])) % k == 0 and len(novo) > 0
                    if aplicavel:
                        conts[i] = novo
                    tp.append({"precisa": precisa, "aplicada": aplicavel, "delta_len": len(novo) - len(conts[i]) if not aplicavel else 0})
            regs.append(infos); trocas.append(tp)
    if device == "cuda":
        torch.cuda.synchronize()
    return conts, regs, trocas, time.time() - t0
