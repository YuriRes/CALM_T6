"""r3_C-calibracao-orcamento-M — N0 (CPU, Linux): rótulos de previsibilidade das posições do F-dispersão.

Para as posições `posicoes_wikitext(por_doc)` (WikiText-103 teste, 1024 tokens Llama-3 com BOS; as 16 primeiras
da permutação = posições do r1_F), calcula com GPT-2 (124M) e Pythia-410m, sem GPU:
  * p_bloco: probabilidade do texto do bloco verdadeiro (4 tokens Llama) dado o texto anterior, pontuando os tokens
    do LM que cobrem os caracteres do bloco (offsets); `alinhado` = o 1º token do LM começa exatamente no início do
    bloco e o último termina exatamente no fim (sem token atravessando a fronteira).
  * ent_1: entropia (nats) da distribuição do LM no primeiro token do bloco.
  * copia: o 4-grama do bloco (ids Llama) já aparece no contexto.
Definição registrada no PLANO: determinística = (GPT-2 p_bloco ≥ 0,9 e alinhado) ou cópia.
Uso: CALM_T6/.venv/bin/python rotulos.py --por-doc 32 --saida rotulos_n0.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

AQUI = Path(__file__).resolve().parent
os.environ.setdefault("HF_HOME", str(AQUI.parents[3] / "_dados" / "hf"))
sys.path.insert(0, str(AQUI))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from posicoes import documentos_teste, posicoes_wikitext  # noqa: E402



@torch.no_grad()
def logp_documento(modelo, tok, texto, janela):
    """Uma passada (ou duas janelas sobrepostas) por documento. -> offsets, ids, lp_alvo[t] = log p(ids[t] | <t),
    ent[t] = entropia da distribuição que prevê ids[t]; com BOS antes do 1º token."""
    enc = tok(texto, return_offsets_mapping=True)
    ids, offs = [tok.bos_token_id] + enc["input_ids"], [(0, 0)] + list(enc["offset_mapping"])
    n = len(ids)
    lp_alvo, ent = np.full(n, np.nan), np.full(n, np.nan)
    ini = 0
    while True:
        fim = min(n, ini + janela)
        x = torch.tensor([ids[ini:fim]])
        lp = torch.log_softmax(modelo(x).logits[0].float(), -1)
        alvo = x[0, 1:]
        la = lp[:-1].gather(1, alvo[:, None])[:, 0].numpy()
        en = (-(lp[:-1].exp() * lp[:-1]).sum(-1)).numpy()
        # na 2ª janela em diante, só sobrescreve posições com contexto ≥ janela/2 dentro da janela
        desde = 1 if ini == 0 else janela // 2
        lp_alvo[ini + desde:fim] = la[desde - 1:]
        ent[ini + desde:fim] = en[desde - 1:]
        if fim == n:
            break
        ini = fim - janela // 2 - 1 if fim - janela // 2 - 1 > ini else fim - 1
    return ids, offs, lp_alvo, ent


def pontuar(dados_lm, ini, fim):
    """Bloco em caracteres [ini, fim) -> (logp, alinhado, entropia no 1º token, n_tokens)."""
    ids, offs, lp_alvo, ent = dados_lm
    toks = [t for t in range(1, len(ids)) if offs[t][1] > ini and offs[t][0] < fim]
    alinhado = offs[toks[0]][0] == ini and offs[toks[-1]][1] == fim
    return float(lp_alvo[toks].sum()), bool(alinhado), float(ent[toks[0]]), len(toks)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--por-doc", type=int, default=32)
    ap.add_argument("--saida", required=True)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--rapido", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    t0 = time.time()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from calm_t6.registro import metadados, salvar_json
    from calm_t6.upstream import carregar_tokenizer
    tl = carregar_tokenizer("m")
    lms = {n: (AutoModelForCausalLM.from_pretrained(r).eval(), AutoTokenizer.from_pretrained(r))
           for n, r in (("gpt2", "gpt2"), ("pythia410m", "EleutherAI/pythia-410m"))}
    textos = documentos_teste()
    itens = posicoes_wikitext(tl, por_doc=args.por_doc)
    if args.rapido:
        itens = itens[:2]
    linhas, n_invalidas = [], 0
    for it in itens:
        d = it["doc"]
        ids = it["ids"]
        dec = lambda k: tl.decode(ids[:k], skip_special_tokens=True, clean_up_tokenization_spaces=False)
        # ordem da permutação (para recortar os subconjuntos de 16 = r1_F)
        nb = len(ids) // 4
        perm = np.random.default_rng(d).permutation(np.arange(1, nb))
        rank = {int(j): r for r, j in enumerate(perm)}
        prefixo = dec(len(ids))
        assert textos[d].startswith(prefixo)
        dados_lm = {n: logp_documento(m, tk, prefixo + textos[d][len(prefixo):len(prefixo) + 40].split(" ")[0], 1024)
                    for n, (m, tk) in lms.items()}
        for j in it["posicoes"]:
            # offsets do tokenizador Llama-3 vêm quebrados no transformers 4.43: posição por decodificação cumulativa
            a, b = dec(4 * j), dec(4 * j + 4)
            if not (textos[d].startswith(b) and b.startswith(a)):
                n_invalidas += 1
                continue
            ini, fim = len(a), len(b)
            bloco = ids[4 * j:4 * j + 4]
            ctx = ids[:4 * j]
            copia = any(ctx[i:i + 4] == bloco for i in range(len(ctx) - 3))
            l = {"doc": d, "j": j, "rank_perm": rank[j], "copia": bool(copia),
                 "texto_bloco": textos[d][ini:fim]}
            for n, (m, tk) in lms.items():
                lpb, al, ent, nt = pontuar(dados_lm[n], ini, fim)
                l[n] = {"logp_bloco": lpb, "p_bloco": float(np.exp(lpb)), "alinhado": al, "ent_1": ent, "n_tok": nt}
            linhas.append(l)
        print(f"doc {d}: {len(linhas)} posições ({time.time() - t0:.0f}s)", flush=True)

    def resumo(sub):
        det = [l for l in sub if (l["gpt2"]["p_bloco"] >= 0.9 and l["gpt2"]["alinhado"]) or l["copia"]]
        return {"n": len(sub), "deterministicas_def": len(det),
                "gpt2_p_ge_0_9": sum(l["gpt2"]["p_bloco"] >= 0.9 for l in sub),
                "gpt2_p_ge_0_9_alinhado": sum(l["gpt2"]["p_bloco"] >= 0.9 and l["gpt2"]["alinhado"] for l in sub),
                "gpt2_p_ge_0_5": sum(l["gpt2"]["p_bloco"] >= 0.5 for l in sub),
                "pythia_p_ge_0_9": sum(l["pythia410m"]["p_bloco"] >= 0.9 for l in sub),
                "copia": sum(l["copia"] for l in sub),
                "frac_alinhado_gpt2": float(np.mean([l["gpt2"]["alinhado"] for l in sub])),
                "mediana_ent_1_gpt2": float(np.median([l["gpt2"]["ent_1"] for l in sub]))}
    res = {"posicoes_descartadas_decodificacao": n_invalidas, "por_doc_16_r1F": resumo([l for l in linhas if l["rank_perm"] < 16]),
           f"por_doc_{args.por_doc}": resumo(linhas)}
    print(json.dumps(res, indent=1))
    salvar_json(Path(args.saida), {
        "meta": metadados("r3 C-calibracao-orcamento-M N0: rótulos GPT-2/Pythia (p do bloco, entropia, cópia) nas posições do r1_F",
                          segundos_total=time.time() - t0),
        "config": {**vars(args), "janela_lm": "1024 tokens do LM; documento em janelas sobrepostas pela metade (contexto ≥512 fora da 1ª)", "def_deterministica": "(GPT-2 p_bloco ≥ 0,9 e alinhado) ou cópia do 4-grama",
                   "p_bloco": "exp(soma log p dos tokens do LM que cobrem algum caractere do bloco), documento inteiro tokenizado (prefixo de 1024 tokens Llama + resto da palavra)"},
        "resumo": res, "por_posicao": linhas})


if __name__ == "__main__":
    main()
