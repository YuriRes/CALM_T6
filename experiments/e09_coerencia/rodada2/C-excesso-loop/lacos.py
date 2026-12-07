"""Detecção de loops/cópia em continuações (rodada 1 do laço; cópia idêntica em C-confianca-antes-do-loop).

Definições (ver PLANO.md):
* token i da continuação é "copiado" se o 4-grama que termina nele (na sequência prompt + continuação)
  já apareceu antes na sequência;
* loop principal: primeira sequência de >= RUN tokens copiados consecutivos; início = i - 3 do primeiro
  token da sequência (início do trecho copiado), cortado em 0;
* estrita: principal + algum 4-grama da continuação ocorre >= 3 vezes na sequência;
* frouxa: primeiro 4-grama repetido dentro da continuação (início = primeira ocorrência dele);
* fonte: entre os 4-gramas copiados do início do loop ao fim, fração cuja ocorrência MAIS ANTIGA está
  inteira dentro do prompt.
"""
from __future__ import annotations

from collections import Counter

RUN = 8


def analisar_sequencia(prompt_ids: list[int], cont_ids: list[int], run: int = RUN) -> dict:
    seq = list(prompt_ids) + list(cont_ids)
    P = len(prompt_ids)
    primeira = {}          # 4-grama -> índice (em seq) do último token da primeira ocorrência
    copiado, origem_prompt = [], []
    for j in range(len(seq)):
        if j < 3:
            if j >= P:
                copiado.append(False); origem_prompt.append(None)
            continue
        g = tuple(seq[j - 3:j + 1])
        if j >= P:
            if g in primeira:
                copiado.append(True); origem_prompt.append(primeira[g] < P)
            else:
                copiado.append(False); origem_prompt.append(None)
        if g not in primeira:
            primeira[g] = j
    n = len(cont_ids)
    # loop principal
    ini_run = None
    k = 0
    for i in range(n):
        k = k + 1 if copiado[i] else 0
        if k >= run:
            ini_run = i - run + 1
            break
    contagem = Counter(tuple(seq[j - 3:j + 1]) for j in range(max(3, P), len(seq)))
    contagem_total = Counter(tuple(seq[j - 3:j + 1]) for j in range(3, len(seq)))
    estrita_ok = any(contagem_total[g] >= 3 for g in contagem)
    out = {"n_tokens": n, "frac_copiada": sum(copiado) / max(n, 1), "loop": ini_run is not None}
    if ini_run is not None:
        ini = max(0, ini_run - 3)
        origens = [origem_prompt[i] for i in range(ini_run, n) if copiado[i]]
        out.update({"inicio": ini, "inicio_run": ini_run,
                    "frac_fonte_prompt": sum(origens) / len(origens),
                    "fonte_prompt": sum(origens) / len(origens) >= 0.5,
                    "fonte_prompt_primeiro": bool(origem_prompt[ini_run]),
                    "estrita": estrita_ok})
    else:
        out.update({"inicio": None, "estrita": False})
    # frouxa (dentro da continuação apenas)
    vistos = {}
    out["frouxa_inicio"] = None
    for i in range(n - 3):
        g = tuple(cont_ids[i:i + 4])
        if g in vistos:
            out["frouxa_inicio"] = vistos[g]
            break
        vistos[g] = i
    out["frouxa"] = out["frouxa_inicio"] is not None
    return out
