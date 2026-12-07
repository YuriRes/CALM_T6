"""N0 de B-thethe-fase-decoder: em que posição do bloco (i % 4) caem as duplicações adjacentes do E8?

Sem GPU. Retokeniza as continuações do E8 (M, L, XL) e conta t[i] == t[i-1] pela posição i % 4 do 2º token
(0 = o 2º token é o 1º de um bloco, isto é, a duplicação atravessa a fronteira; 3 = entre o 3º e o 4º token).
O prompt do E8 foi cortado em múltiplo de 4, então a continuação começa num início de bloco.

Controles:
* alinhamento: subconjunto com retokenização de exatamente 64 tokens (a grade provavelmente bate com os ids reais)
  vs. o resto (grade incerta). Se o efeito é real, o subconjunto alinhado concentra mais;
* grade deslocada +1/+2/+3 (checagem mecânica: a posição dominante deve andar junto);
* texto humano: WikiText-103 teste inteiro (cru e detokenizado), posição relativa ao início do documento.
Uso: python n0_fase.py  (grava n0_fase.json nesta pasta)
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

import g3_comum as G
from calm_t6.registro import metadados, salvar_json
from calm_t6.upstream import carregar_tokenizer

EXP = Path("<RAIZ_LINUX>/experimentos")
FONTES = {"m": EXP / "CALM_T6/results/e08_n_extremo/geracao_m.json",
          "l": EXP / "_spark/calm-fila/e8_l_fp32.json",
          "xl": EXP / "_spark/calm-fila/e8_xl_fp32.json"}


def contar(ids_listas, tok, deslocamento=0, the_id=None):
    alfa, todas, the = [0] * 4, [0] * 4, [0] * 4
    for ids in ids_listas:
        for i in range(1, len(ids)):
            if ids[i] == ids[i - 1]:
                pos = (i + deslocamento) % 4
                todas[pos] += 1
                if tok.decode([ids[i]]).strip().isalpha():
                    alfa[pos] += 1
                if ids[i] == the_id:
                    the[pos] += 1
    return {"alfa": alfa, "todas": todas, "the": the}


def descrever(c):
    tot = sum(c)
    if tot == 0:
        return {"contagens": c, "total": 0}
    esperado = tot / 4
    qui2 = sum((x - esperado) ** 2 / esperado for x in c)
    return {"contagens": c, "total": tot, "fracoes": [x / tot for x in c],
            "fracao_pos3": c[3] / tot, "ic95_pos3_wilson": G.ic_binomial(c[3], tot),
            "fracao_fronteira_pos0": c[0] / tot, "ic95_pos0_wilson": G.ic_binomial(c[0], tot),
            "qui2_uniforme": qui2, "gl": 3}


def main():
    tok = carregar_tokenizer("m")
    the_id = tok(" the", add_special_tokens=False).input_ids[0]
    saida = {"meta": metadados("r1 B-thethe-fase-decoder N0: posição das duplicações no bloco (retokenização do E8)",
                               id="r1_B-thethe-fase-decoder_n0"),
             "config": {"fontes": {k: str(v.relative_to(EXP)) for k, v in FONTES.items()},
                        "posicao": "i % 4 do 2º token da duplicação; 0 = atravessa a fronteira; 3 = entre 3º e 4º",
                        "alfa": "só tokens alfabéticos (decode().strip().isalpha()), como o N0 anterior",
                        "alinhado": "retokenização com exatamente 64 tokens"},
             "modelos": {}, "humano": {}}
    for m, f in FONTES.items():
        if not f.exists():
            saida["modelos"][m] = {"erro": f"{f} não existe"}
            continue
        d = json.loads(f.read_text())
        por_regra = {}
        for regra in dict.fromkeys(g["regra"] for g in d["geracoes"]):
            gs = [g for g in d["geracoes"] if g["regra"] == regra]
            ids = [tok(g["texto"], add_special_tokens=False).input_ids for g in gs]
            alinh = [x for x in ids if len(x) == 64]
            desal = [x for x in ids if len(x) != 64]
            r = {"n_geracoes": len(ids), "n_alinhadas": len(alinh)}
            for nome, sub in (("todas_geracoes", ids), ("alinhadas", alinh), ("desalinhadas", desal)):
                c = contar(sub, tok, 0, the_id)
                r[nome] = {k: descrever(v) for k, v in c.items()}
            r["grade_deslocada_alfa"] = {f"+{s}": contar(ids, tok, s, the_id)["alfa"] for s in (1, 2, 3)}
            por_regra[regra] = r
        # agregado das regras com temperatura (T<1), onde o "the the" aparece
        ids_t = [tok(g["texto"], add_special_tokens=False).input_ids for g in d["geracoes"] if g["regra"] != "T=1"]
        al_t = [x for x in ids_t if len(x) == 64]
        de_t = [x for x in ids_t if len(x) != 64]
        saida["modelos"][m] = {"por_regra": por_regra, "agregado_T_menor_1": {
            "todas_geracoes": {k: descrever(v) for k, v in contar(ids_t, tok, 0, the_id).items()},
            "alinhadas": {k: descrever(v) for k, v in contar(al_t, tok, 0, the_id).items()},
            "desalinhadas": {k: descrever(v) for k, v in contar(de_t, tok, 0, the_id).items()},
            "n_alinhadas": len(al_t), "n_total": len(ids_t)}}
        a = saida["modelos"][m]["agregado_T_menor_1"]
        print(m, "alfa todas", a["todas_geracoes"]["alfa"]["contagens"], "alinhadas", a["alinhadas"]["alfa"]["contagens"],
              "desalinhadas", a["desalinhadas"]["alfa"]["contagens"], f"({a['n_alinhadas']}/{a['n_total']} alinhadas)")
    docs = G.documentos()
    for nome, textos in (("wikitext_cru", [" ".join(d.split()) for d in docs]),
                         ("wikitext_detok", [G.detok_wikitext(d) for d in docs])):
        ids = [tok(t, add_special_tokens=False).input_ids for t in textos]
        c = contar(ids, tok, 0, the_id)
        saida["humano"][nome] = {k: descrever(v) for k, v in c.items()}
        saida["humano"][nome]["n_tokens"] = int(sum(len(x) for x in ids))
        print(nome, "alfa", c["alfa"], "todas", c["todas"])
    salvar_json(Path(__file__).with_name("n0_fase.json"), saida)
    print("salvo em", Path(__file__).with_name("n0_fase.json"))


if __name__ == "__main__":
    main()
