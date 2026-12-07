"""GPT-2 (ou outro LM HF) pontuando texto e distribuindo a surpresa aos tokens do CALM (tokenizadores diferentes).

texto = decode(prompt_ids + cont_ids) do tokenizador do CALM (skip_special_tokens, clean_up=False); fronteiras de cada
token do CALM por decode cumulativo (monotônico, limitado ao comprimento final). O LM pontua o texto inteiro com BOS
(<|endoftext|>) na frente; cada token do LM tem um intervalo de caracteres (offsets). A surpresa do token do LM é
distribuída aos tokens do CALM proporcionalmente à sobreposição de caracteres (principal); `alinhado` marca tokens do
CALM cujas duas fronteiras coincidem com fronteiras de tokens do LM (robustez).
"""
from __future__ import annotations

import numpy as np
import torch


def fronteiras_calm(tc, prompt_ids, cont_ids):
    todos = list(prompt_ids) + list(cont_ids)
    dec = lambda ids: tc.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    texto = dec(todos)
    n = len(texto)
    lp = len(prompt_ids)
    b = [min(len(dec(todos[:lp])), n)]
    for i in range(1, len(cont_ids) + 1):
        b.append(min(max(len(dec(todos[:lp + i])), b[-1]), n))
    b[-1] = n
    return texto, b   # token i do contínuo = texto[b[i]:b[i+1]]


@torch.no_grad()
def surpresa_por_token_calm(lm, tl, tc, prompt_ids, cont_ids, max_ctx=1024):
    texto, b = fronteiras_calm(tc, prompt_ids, cont_ids)
    enc = tl(texto, return_offsets_mapping=True, add_special_tokens=False)
    ids, off = enc["input_ids"], enc["offset_mapping"]
    bos = tl.bos_token_id if tl.bos_token_id is not None else tl.eos_token_id
    # corta o início se passar do contexto (mantém o fim)
    if len(ids) + 1 > max_ctx:
        k = len(ids) + 1 - max_ctx
        ids, off = ids[k:], off[k:]
    x = torch.tensor([[bos] + ids])
    lp = torch.log_softmax(lm(x).logits[0, :-1].float(), -1)
    s = -lp[torch.arange(len(ids)), torch.tensor(ids)].numpy()
    L = len(cont_ids)
    sur = np.zeros(L)
    ini, fim = np.array(b[:-1]), np.array(b[1:])
    fronteiras_lm = set()
    for (a, z), si in zip(off, s):
        fronteiras_lm.add(a); fronteiras_lm.add(z)
        if z <= b[0] or z <= a:
            continue
        ov = np.clip(np.minimum(fim, z) - np.maximum(ini, a), 0, None).astype(float)
        if ov.sum() > 0:
            sur += si * ov / ov.sum()
        else:   # token do LM só com espaço/caractere fora dos tokens do contínuo (não deve ocorrer) -> último que o contém
            j = np.searchsorted(fim, z, side="left")
            if j < L:
                sur[j] += si
    # alinhamento: fronteiras do token do CALM coincidem com fronteiras do LM (espaço inicial pode pertencer ao LM)
    alinhado = np.array([(ini[i] in fronteiras_lm) and (fim[i] in fronteiras_lm) and fim[i] > ini[i] for i in range(L)])
    vazio = fim <= ini
    return {"surpresa": sur, "alinhado": alinhado, "vazio": vazio, "texto": texto}
