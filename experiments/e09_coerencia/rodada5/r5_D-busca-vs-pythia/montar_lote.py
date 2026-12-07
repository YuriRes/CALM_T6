"""r5_D-busca-vs-pythia (a) — monta os lotes CEGOS de juízes (W2). Ver PLANO.md.

lote/        D-votoXL-PyT1 (30): XL "T=1/2 N=20000" × Pythia-410m T=1; D-votoXL-T13 / -T14 (10 cada, secundários);
             CTRL-humano-loop (3) e CTRL-identico (3). Normalização = normalizar_par do r4_G-juiz2-normalizado.
lote_juiz3/  itens da R4 (rodada4/julgamento) dos conjuntos CRU:XL-MG, G-P1puro-Pp09-N, CRU:G-P1puro-Pp09 + 6 controles,
             MESMOS textos e ordem A/B, ids novos (mapa para o id da R4 na chave).
Cada lote: textos.jsonl (o que o juiz lê), INSTRUCOES_JUIZ.md, _chave/gabarito.json (NÃO mostrar), resumo.json.
Uso: CALM_T6/.venv/bin/python montar_lote.py
"""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

AQUI = Path(__file__).resolve().parent
EXP = AQUI.parents[2]
sys.path.insert(0, str(AQUI))
from montar_lote_r4 import normalizar_par, normalizar_um, limpar_artefatos, PROMPT_PAL  # noqa: E402
from pontuar_g import humano  # noqa: E402

SAL = "calm-r5-D-busca-vs-pythia-20261207"
E8XL = EXP / "_spark/calm-fila/e8_xl_fp32.json"
R4J = EXP / "_laco/rodada4/julgamento"
INSTR = """# Instruções ao juiz (lote r5)

Para cada item: um trecho inicial (prompt) e duas continuações, A e B. Escolha a continuação mais COERENTE como continuação do prompt (sentido, consistência de fatos e de tema, gramática).

- Responda `A`, `B` ou `empate`. Se as duas forem incoerentes (nenhuma faz sentido), responda `empate`: NÃO desempate por "repete menos", comprimento, números ou pontuação.
- Dê a coerência de CADA texto, de 1 a 5 (1 = sem sentido, 3 = frases com sentido local mas sem fio, 5 = fluente e coerente como texto humano): `coerencia_A` e `coerencia_B`.
- Marque `loop: true` se algum dos textos repetir trechos literalmente.
- Formato por item: {"id": ..., "escolha": "A"|"B"|"empate", "coerencia_A": 1-5, "coerencia_B": 1-5, "loop": bool, "motivo": "<= 12 palavras"}
- Julgue cada item de forma independente. Não há informação sobre a origem dos textos.
"""


def h(*a):
    return hashlib.sha256((SAL + "|" + "|".join(map(str, a))).encode()).hexdigest()


def prompt_mostrado(p):
    w = limpar_artefatos(p).split(" ")
    return " ".join(w[-PROMPT_PAL:])


def gravar(out, itens, descricao, extra):
    out.mkdir(parents=True, exist_ok=True)
    (out / "_chave").mkdir(exist_ok=True)
    itens.sort(key=lambda x: h("ordem", x["id"]))
    with open(out / "textos.jsonl", "w", encoding="utf-8") as f:
        for x in itens:
            f.write(json.dumps({k: x[k] for k in ("id", "prompt", "texto_A", "texto_B")}, ensure_ascii=False) + "\n")
    gab = {x["id"]: {k: v for k, v in x.items() if k not in ("prompt", "texto_A", "texto_B")} for x in itens}
    resumo = {"itens": len(itens), "por_conjunto": dict(Counter(g["conjunto"] for g in gab.values())),
              "A_por_conjunto": {c: dict(Counter(g["A"] for g in gab.values() if g["conjunto"] == c)) for c in {g["conjunto"] for g in gab.values()}},
              **extra}
    json.dump({"descricao": descricao, "sal": SAL, "gabarito": gab, "resumo": resumo},
              open(out / "_chave" / "gabarito.json", "w"), indent=1, ensure_ascii=False)
    json.dump(resumo, open(out / "resumo.json", "w"), indent=1, ensure_ascii=False)
    (out / "INSTRUCOES_JUIZ.md").write_text(INSTR)
    print(out, json.dumps(resumo, ensure_ascii=False)[:800])


def main():
    xl = json.loads(E8XL.read_text())["geracoes"]
    py = json.loads((AQUI / "geracoes_pythia_e8.json").read_text())["geracoes"]
    prompts = []
    for g in xl:
        if g["prompt_efetivo"] not in prompts:
            prompts.append(g["prompt_efetivo"])
    T = {(g["regra"], prompts.index(g["prompt_efetivo"]), g["semente"], g["continuacao"]): g["texto"] for g in xl}
    P = {(g["prompt_idx"], g["semente"], g["continuacao"]): g["texto"] for g in py}
    assert all(prompts[g["prompt_idx"]] == g["prompt_efetivo"] for g in py)
    conj = {"D-votoXL-PyT1": ("T=1/2 N=20000", [(ip, s, c) for ip in range(len(prompts)) for s in (0, 1) for c in (0, 1, 2)]),
            "D-votoXL-T13-PyT1": ("T=1/3 N=20000", [(ip, 0, c) for ip in range(len(prompts)) for c in (0, 1)]),
            "D-votoXL-T14-PyT1": ("T=1/4 N=20000", [(ip, 0, c) for ip in range(len(prompts)) for c in (0, 1)])}
    itens, descartes, regras_norm = [], [], Counter()
    for nome, (regra, unid) in conj.items():
        for (ip, s, c) in unid:
            tx, tp = T[(regra, ip, s, c)], P[(ip, s, c)]
            par, info = normalizar_par(tx, tp)
            if par is None:
                descartes.append({"conjunto": nome, "unidade": [ip, s, c], **info})
                continue
            regras_norm[(nome, info["regra_norm"])] += 1
            trocar = int(h("ab", nome, ip, s, c), 16) % 2 == 1
            (ca, ta), (cb, tb) = (("pythia410m_T1", par[1]), ("calm_xl_" + regra, par[0])) if trocar else \
                                 (("calm_xl_" + regra, par[0]), ("pythia410m_T1", par[1]))
            itens.append({"id": "r5d" + h("id", nome, ip, s, c)[:10], "conjunto": nome, "tipo": "experimental", "A": ca, "B": cb,
                          "prompt": prompt_mostrado(prompts[ip]), "texto_A": ta, "texto_B": tb, "prompt_idx": ip, "semente": s,
                          "continuacao": c, "trocado_AB": trocar, **info})
    # controles: humano × loop e par idêntico (3 prompts WikiText)
    for ip, p in enumerate(prompts):
        hu = humano(p)
        if not hu or not p.startswith("="):
            continue
        th, _ = normalizar_um(hu)
        w = th.split(" ")
        loop = " ".join((w[:8] * 20)[:len(w)])
        trocar = int(h("ab", "loop", ip), 16) % 2 == 1
        (ca, ta), (cb, tb) = (("loop", loop), ("humano", th)) if trocar else (("humano", th), ("loop", loop))
        itens.append({"id": "r5d" + h("id", "loop", ip)[:10], "conjunto": "CTRL-humano-loop", "tipo": "controle", "esperado": "humano",
                      "A": ca, "B": cb, "prompt": prompt_mostrado(p), "texto_A": ta, "texto_B": tb, "prompt_idx": ip})
        tpn, _ = normalizar_um(P[(ip, 1, 3)])
        itens.append({"id": "r5d" + h("id", "ident", ip)[:10], "conjunto": "CTRL-identico", "tipo": "controle", "esperado": "empate",
                      "A": "pythia410m_T1", "B": "pythia410m_T1", "prompt": prompt_mostrado(p), "texto_A": tpn, "texto_B": tpn, "prompt_idx": ip})
    gravar(AQUI / "lote", itens, "Lote r5 D-busca-vs-pythia (a). NÃO mostrar aos juízes.",
           {"descartes_norm": descartes, "regra_norm": {f"{a}|{b}": n for (a, b), n in regras_norm.items()}})
    # ---------------- juiz 3: itens da R4 nos conjuntos difíceis
    g4 = json.loads((R4J / "_chave/gabarito.json").read_text())["gabarito"]
    t4 = [json.loads(l) for l in open(R4J / "textos.jsonl", encoding="utf-8")]
    alvo = ("CRU:XL-MG", "G-P1puro-Pp09-N", "CRU:G-P1puro-Pp09")
    ctrl = {"CTRL-humano-loop-N": 3, "CTRL-identico-N": 3}
    it3, cont = [], Counter()
    for x in sorted(t4, key=lambda x: h("j3", x["id"])):
        c = g4[x["id"]]["conjunto"]
        if c in alvo or (c in ctrl and cont[c] < ctrl[c]):
            cont[c] += 1
            it3.append({"id": "r5j3" + h("j3id", x["id"])[:10], "conjunto": c, "tipo": g4[x["id"]].get("tipo"), "A": g4[x["id"]]["A"],
                        "B": g4[x["id"]]["B"], "id_r4": x["id"], "prompt": x["prompt"], "texto_A": x["texto_A"], "texto_B": x["texto_B"],
                        "esperado": g4[x["id"]].get("esperado")})
    gravar(AQUI / "lote_juiz3", it3, "Lote do juiz 3 (outro modelo Claude), itens da R4 com textos e A/B idênticos. NÃO mostrar.",
           {"fonte": str(R4J), "conjuntos": list(alvo) + list(ctrl),
            "nota": "o W2 deve usar um modelo Claude diferente do dos juízes da R4 e registrar o modelo em notas_juiz3.json"})


if __name__ == "__main__":
    main()
