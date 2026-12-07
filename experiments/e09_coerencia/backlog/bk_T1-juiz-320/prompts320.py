"""bk_T1-juiz-320 — lista fixa de 320 prompts (32 originais do G-busca-x-modelo-v2 + 288 novos), só tokenizador (CPU).

Originais (reprodução): documentos do WikiText-103 teste na ordem (d % 3, d) com >= 192 tokens, 128 primeiros tokens do
documento (idêntico a rodada2/G-busca-x-modelo-v2/rodar.py:escolher_prompts) + 64 tokens humanos.
Novos: inícios de parágrafo (linha do texto cru que não é título '= ... =' nem vazia) cujo offset em tokens
(len(tok(doc[:c]))) é >= 1024; o prompt é tok(doc[c:])[:128] e o humano os 64 seguintes (exige >= 192 tokens).
Por documento: candidatos ordenados por offset, guloso com distância >= 192 tokens entre inícios (sem sobreposição);
até 5 por documento, escolhidos espalhados (quantis da lista gulosa). Com offset >= 1024 só há 218 com cap 5;
por isso o cap sobe em rodízio (6, 7, ...) até passar de 288 e o excedente sai dos documentos com mais itens (registrado). sha256 da lista = sha256 do JSON canônico de
[(origem, documento, offset, prompt_ids)].
Uso: CALM_T6/.venv/bin/python prompts320.py [--saida prompts_320.json]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

from calm_t6.paths import WIKITEXT_TESTE
from calm_t6.upstream import carregar_tokenizer

AQUI = Path(__file__).resolve().parent
LP, LC, OFF_MIN, MAX_DOC, N_ORIG, N_NOVOS = 128, 64, 1024, 5, 32, 288


def sha_lista(itens):
    canon = [[x["origem"], x["documento"], x["offset_tokens"], x["prompt_ids"]] for x in itens]
    return hashlib.sha256(json.dumps(canon, separators=(",", ":")).encode()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--saida", default=str(AQUI / "prompts_320.json"))
    args = ap.parse_args()
    tok = carregar_tokenizer("m")
    docs = [json.loads(l)["text"] for l in WIKITEXT_TESTE.read_text(encoding="utf-8").splitlines()]
    itens = []
    # ---- originais (mesma regra do r2)
    for d in sorted(range(len(docs)), key=lambda i: (i % 3, i)):
        ids = tok(docs[d])["input_ids"]
        if len(ids) >= LP + LC:
            itens.append({"origem": "original", "documento": d, "offset_tokens": 0, "offset_car": 0,
                          "prompt_ids": ids[:LP], "humano_ids": ids[LP:LP + LC]})
        if len(itens) == N_ORIG:
            break
    # ---- candidatos novos por documento
    cand = {}
    for d, t in enumerate(docs):
        pos, c = [], 0
        for linha in t.split("\n"):
            s = linha.strip()
            if s and not re.match(r"^=.*=$", s):
                k = c + (len(linha) - len(linha.lstrip()))   # primeiro caractere não-espaço da linha
                pos.append(k)
            c += len(linha) + 1
        gul, ult = [], -10 ** 9
        for k in pos:
            off = len(tok(t[:k])["input_ids"])
            if off < OFF_MIN or off - ult < LP + LC:
                continue
            ids = tok(t[k:])["input_ids"]
            if len(ids) < LP + LC:
                continue
            gul.append({"origem": "novo", "documento": d, "offset_tokens": off, "offset_car": k,
                        "prompt_ids": ids[:LP], "humano_ids": ids[LP:LP + LC]})
            ult = off
        cand[d] = gul

    def espalhar(lst, m):
        if len(lst) <= m:
            return list(lst)
        return [lst[round(i * (len(lst) - 1) / (m - 1))] for i in range(m)] if m > 1 else [lst[0]]

    # cap por documento: começa em 5; se não chegar a 288 (offset >= 1024 limita), sobe o cap em rodízio (6, 7, ...)
    # nos documentos que ainda têm candidatos, para espalhar o excedente em vez de concentrar num documento só
    cap = MAX_DOC
    while True:
        novos = []
        for d in sorted(cand):
            novos += espalhar(cand[d], cap)
        if len(novos) >= N_NOVOS or cap > 100:
            break
        cap += 1
    completados = cap - MAX_DOC
    if len(novos) > N_NOVOS:   # excedente do último cap: tira 1 dos documentos com mais itens (ordem determinística)
        while len(novos) > N_NOVOS:
            cont = {}
            for x in novos:
                cont[x["documento"]] = cont.get(x["documento"], 0) + 1
            dmax = max(sorted(cont), key=lambda d: cont[d])
            sub = [x for x in novos if x["documento"] == dmax]
            fora = sub[len(sub) // 2]   # tira o do meio (mantém o espalhamento)
            novos.remove(fora)
    novos.sort(key=lambda x: (x["documento"], x["offset_tokens"]))
    itens += novos
    for i, x in enumerate(itens):
        x["prompt_id"] = i
        x["prompt"] = tok.decode(x["prompt_ids"], skip_special_tokens=True)
        x["humano"] = tok.decode(x["humano_ids"], skip_special_tokens=True)
    por_doc = {}
    for x in itens:
        por_doc[str(x["documento"])] = por_doc.get(str(x["documento"]), 0) + 1
    out = {"descricao": __doc__.strip().splitlines()[0], "n": len(itens), "n_originais": sum(x["origem"] == "original" for x in itens),
           "n_novos": len(novos), "cap_final_por_doc": cap, "cap_acima_de_5": completados,
           "documentos": len(por_doc), "itens_por_documento": por_doc,
           "candidatos_por_documento": {str(d): len(v) for d, v in cand.items()},
           "regra": {"Lp": LP, "Lc": LC, "offset_min": OFF_MIN, "max_por_doc": MAX_DOC, "sem_bos": True},
           "sha256_lista": sha_lista(itens), "itens": itens}
    Path(args.saida).write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print({k: v for k, v in out.items() if k not in ("itens", "itens_por_documento", "candidatos_por_documento")})


if __name__ == "__main__":
    main()
