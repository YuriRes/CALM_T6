"""Monta o conjunto CEGO de julgamento da rodada 1 (textos.jsonl) e o gabarito separado (_chave/gabarito.json).

Uso (Linux): CALM_T6/.venv/bin/python experimentos/_laco/rodada1/julgamento/montar_cego.py
Determinístico (sementes fixas). Não usa GPU.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path

AQUI = Path(__file__).resolve().parent
EXP = AQUI.parents[2]
FILA = EXP / "_spark" / "calm-fila"
G_DIR = EXP / "_laco" / "rodada1" / "G-metrica-coerencia"
WIKI = EXP / "CALM_T6" / "external" / "calm" / "data" / "wikitext_document_level-test.json"
E8 = {"M": EXP / "CALM_T6/results/e08_n_extremo/geracao_m.json",
      "L": FILA / "e8_l_fp32.json", "XL": FILA / "e8_xl_fp32.json"}
MAX_TOTAL = 220
MAX_UNID = 12
SAL = "calm-r1-julgamento-20261206"
P_PALAVRAS, T_PALAVRAS = 40, 48

# experimento -> condições primárias (as que entram nos pares_juiz do próprio experimento)
EXPERIMENTOS = {
    "A-prompt-limpo": ["cru", "limpo", "limpo_bos"],
    "E-contexto-longo": ["c0", "c256", "c1024"],
    "B-thethe-fase-decoder": ["oficial", "restrito_pos4", "restrito_todas"],
    "B-reprojecao-ciclo": ["oficial2000", "filtrado2000", "relativo2000", "metade2000"],
    "D-filtro-candidatos": ["oficial", "filtro", "filtro_emenda"],
    "D-densidade-sigma": ["oficial2000", "oficial20000", "kde2000", "kde2000_med"],
}
# prompts comuns a A/B/D (mesmo texto de prompt): p0..p3; E tem documentos próprios
MAPA_A = {"wiki0": "p0", "wiki20": "p1", "wiki40": "p2", "livre0": "p3", "livre1": "p4"}


def detok(s: str) -> str:
    s = re.sub(r"^\s*= ([^=\n]+?) = ", r"\1\n\n", s)
    s = re.sub(r" = = ([^=\n]+?) = = ", r"\n\n\1\n\n", s)
    s = s.replace(" @-@ ", "-").replace(" @,@ ", ",").replace(" @.@ ", ".")
    s = re.sub(r" ([.,;:!?%])", r"\1", s)
    s = re.sub(r" (['’](s|re|ve|d|ll|m)\b)", r"\1", s)
    s = s.replace(" n't", "n't")
    s = re.sub(r"\( ", "(", s)
    s = re.sub(r" \)", ")", s)
    s = re.sub(r'" ([^"]*?) "', r'"\1"', s)
    s = re.sub(r"\$ (\d)", r"$\1", s)
    s = re.sub(r"[ \t]+\n", "\n", s)
    s = re.sub(r"\n[ \t]+", "\n", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return re.sub(r"[ \t]{2,}", " ", s)


def ultimas(s: str, n: int) -> str:
    toks = re.findall(r"\S+\s*", s.strip())
    return "".join(toks[-n:]).strip()


def primeiras(s: str, n: int) -> str:
    toks = re.findall(r"\S+\s*", s.strip())
    return "".join(toks[:n]).strip()


def mostrar(prompt: str, texto: str) -> tuple[str, str]:
    return ultimas(detok(prompt), P_PALAVRAS), primeiras(detok(texto), T_PALAVRAS)


def rep4(t: str) -> float:
    w = t.split()
    g = [tuple(w[i:i + 4]) for i in range(len(w) - 3)]
    return 1 - len(set(g)) / len(g) if g else 0.0


def unidades_estratificadas(prompts, sementes, conts):
    """Ordem de inclusão: em cada rodada, uma unidade por prompt, alternando semente e variando continuação."""
    ordem = []
    rodada = 0
    total = len(prompts) * len(sementes) * len(conts)
    while len(ordem) < total and rodada < 100:
        for i, p in enumerate(prompts):
            s = sementes[(rodada + i) % len(sementes)]
            c = conts[(rodada // len(sementes) + i) % len(conts)]
            u = (p, s, c)
            if u not in ordem:
                ordem.append(u)
        rodada += 1
    # completa o que faltar (não deve acontecer)
    for p in prompts:
        for s in sementes:
            for c in conts:
                if (p, s, c) not in ordem:
                    ordem.append((p, s, c))
    return ordem


def main():
    dados = {e: json.load(open(FILA / f"r1_{e}.json")) for e in EXPERIMENTOS}
    # índice (experimento, condição, prompt_canônico, semente, continuação) -> geração
    idx = {}
    for e, d in dados.items():
        for x in d["geracoes"]:
            p = MAPA_A.get(x["prompt_id"], x["prompt_id"]) if e == "A-prompt-limpo" else x["prompt_id"]
            idx[(e, x["condicao"], p, x["semente"], x["continuacao"])] = x
    familia = [e for e in EXPERIMENTOS if e != "E-contexto-longo"]
    ordem_f = unidades_estratificadas(["p0", "p1", "p2", "p3"], [0, 1], [0, 1, 2, 3])
    ordem_e = unidades_estratificadas(["d1", "d10", "d23", "d34", "d44"], [0, 1], [0, 1, 2, 3])

    # âncoras e G (fixos)
    fixos = []
    # G: 40 insumos cegos
    chave_g = json.load(open(G_DIR / "_chave" / "juiz_chave.json"))["chave"]
    textos_g = set()
    for l in open(G_DIR / "juiz_insumos.jsonl", encoding="utf-8"):
        it = json.loads(l)
        k = chave_g[it["id"]]
        textos_g.add(it["continuacao"])
        fixos.append({"prompt_orig": it["prompt"], "texto_orig": it["continuacao"], "fonte": {
            "experimento": "G-metrica-coerencia", "condicao": f"E8 {k['modelo']} {k['regra']}",
            "prompt": f"E8 idx {k['idx']}", "semente": k["semente"], "continuacao": k["continuacao"],
            "arquivo": "G-metrica-coerencia/juiz_insumos.jsonl", "id_original": it["id"],
            "modelo": k["modelo"], "regra": k["regra"], "S": k["S"], "ppl_crua": k["ppl_crua"]}})
    # âncoras humanas: WikiText-103 teste (prompt 60 palavras, continuação 48), docs não usados como prompt
    docs = [json.loads(l)["text"] for l in WIKI.read_text(encoding="utf-8").splitlines()]
    usados = {0, 20, 40, 1, 10, 23, 34, 44}
    cand = [i for i, d in enumerate(docs) if len(d.split()) >= 108 and i not in usados]
    rh = random.Random(SAL + "-humanos")
    for i in sorted(rh.sample(cand, 10)):
        w = docs[i].split()
        fixos.append({"prompt_orig": " ".join(w[:60]), "texto_orig": " " + " ".join(w[60:108]), "fonte": {
            "experimento": "ANCORA", "condicao": "humano", "prompt": f"wikitext103-teste doc {i}", "semente": None,
            "continuacao": None, "arquivo": "CALM_T6/external/calm/data/wikitext_document_level-test.json",
            "doc": i, "nota_esperada": "alta"}})
    # âncoras de loop: E8 com repetição óbvia, fora dos 40 do G, prompts distintos, 4 M / 3 L / 3 XL
    rl = random.Random(SAL + "-loops")
    quota = {"M": 4, "L": 3, "XL": 3}
    for m, arq in E8.items():
        prompts_loop = set()  # E8 tem só 5 prompts: distintos dentro de cada modelo
        g = json.load(open(arq))["geracoes"]
        cands = []
        for j, x in enumerate(g):
            if x["texto"] in textos_g:
                continue
            _, t = mostrar(x["prompt_efetivo"], x["texto"])
            if rep4(t) >= 0.4:
                cands.append((j, x))
        rl.shuffle(cands)
        n = 0
        for j, x in cands:
            if n >= quota[m]:
                break
            if x["prompt_efetivo"] in prompts_loop:
                continue
            prompts_loop.add(x["prompt_efetivo"])
            _, t = mostrar(x["prompt_efetivo"], x["texto"])
            fixos.append({"prompt_orig": x["prompt_efetivo"], "texto_orig": x["texto"], "fonte": {
                "experimento": "ANCORA", "condicao": "loop_E8", "prompt": x["prompt_efetivo"][:60],
                "semente": x["semente"], "continuacao": x["continuacao"], "arquivo": str(arq.relative_to(EXP)),
                "idx": j, "modelo": m, "regra": x["regra"], "repeticao_4gramas_48p": round(rep4(t), 3),
                "nota_esperada": "baixa"}})
            n += 1
        assert n == quota[m], (m, n)

    def montar(kf, ke):
        itens = {}  # (prompt_mostrado, texto_mostrado) -> {"prompt","texto","fontes":[]}
        def add(prompt_orig, texto_orig, fonte):
            p, t = mostrar(prompt_orig, texto_orig)
            itens.setdefault((p, t), {"prompt": p, "texto": t, "fontes": []})["fontes"].append(fonte)
        for f in fixos:
            add(f["prompt_orig"], f["texto_orig"], f["fonte"])
        for e in EXPERIMENTOS:
            ordem, k = (ordem_e, ke) if e == "E-contexto-longo" else (ordem_f, kf)
            for cond in EXPERIMENTOS[e]:
                for (p, s, c) in ordem[:k]:
                    x = idx[(e, cond, p, s, c)]
                    po = x.get("prompt_juiz") if e == "A-prompt-limpo" else x["prompt_texto"]
                    to = x.get("texto_juiz") if e == "A-prompt-limpo" else x["texto"]
                    add(po, to, {"experimento": e, "condicao": cond, "prompt": p,
                                 "prompt_id_original": x["prompt_id"], "semente": s, "continuacao": c,
                                 "arquivo": f"_spark/calm-fila/r1_{e}.json"})
        return itens

    # maior k (igual para todos, até 12) que cabe em MAX_TOTAL
    escolha = None
    for k in range(MAX_UNID, 0, -1):
        it = montar(k, k)
        if len(it) <= MAX_TOTAL:
            escolha = (k, k, it)
            break
    kf, ke, itens = escolha
    # sobra: tenta subir só E (documentos próprios, sem compartilhamento)
    for k2 in range(ke + 1, MAX_UNID + 1):
        it = montar(kf, k2)
        if len(it) <= MAX_TOTAL:
            ke, itens = k2, it
        else:
            break

    lista = list(itens.values())
    for x in lista:
        h = hashlib.sha256((SAL + "|" + x["prompt"] + "|" + x["texto"]).encode()).hexdigest()
        x["id"] = "j" + h[:7]
    assert len({x["id"] for x in lista}) == len(lista)
    random.Random(SAL + "-ordem").shuffle(lista)

    (AQUI / "_chave").mkdir(exist_ok=True)
    with open(AQUI / "textos.jsonl", "w", encoding="utf-8") as f:
        for x in lista:
            f.write(json.dumps({"id": x["id"], "prompt": x["prompt"], "texto": x["texto"]}, ensure_ascii=False) + "\n")

    cobertura = {}
    for x in lista:
        for fo in x["fontes"]:
            key = f"{fo['experimento']}|{fo['condicao']}" if fo["experimento"] != "G-metrica-coerencia" else "G-metrica-coerencia"
            cobertura[key] = cobertura.get(key, 0) + 1
    gab = {
        "descricao": "Gabarito do conjunto cego da rodada 1 (NÃO mostrar aos juízes). Um id pode ter várias fontes "
                     "quando o texto mostrado (prompt+continuação) é idêntico entre condições/experimentos "
                     "(ex.: a geração oficial T=1/2 N=2000 é a mesma em A cru, B-reprojecao oficial2000, "
                     "D-densidade oficial2000 e D-filtro oficial).",
        "formato": {"prompt": f"últimas {P_PALAVRAS} palavras do prompt efetivo, detokenizado (@-@, espaços antes de "
                              "pontuação, cabeçalhos '= X =')", "texto": f"primeiras {T_PALAVRAS} palavras da "
                              "continuação, mesma detokenização (A usa prompt_juiz/texto_juiz do próprio JSON)"},
        "amostragem": {"unidades_por_condicao_familia_ABD": kf, "unidades_por_condicao_E": ke,
                       "unidades_familia_ABD": [list(u) for u in ordem_f[:kf]],
                       "unidades_E": [list(u) for u in ordem_e[:ke]],
                       "regra": "unidades (prompt, semente, continuação) estratificadas: a cada rodada uma por prompt, "
                                "semente alternada, continuação variada; MESMAS unidades em todas as condições do "
                                "experimento (e entre A/B/D, cujos prompts p0..p3 coincidem; em A wiki0/20/40/livre0 = "
                                "p0..p3). k = maior valor <= 12 que mantém o total <= 220 após deduplicar.",
                       "condicoes": EXPERIMENTOS,
                       "condicoes_fora": {"E-contexto-longo": ["c1024_bos", "c0_n200", "c1024_n200"],
                                          "B-reprojecao-ciclo": ["oficial200", "filtrado200", "relativo200"],
                                          "D-densidade-sigma": ["kde2000_c0.5", "kde2000_c2"],
                                          "motivo": "fora dos pares_juiz do experimento; teto de 220 textos"},
                       "ancoras": "10 humanos (WikiText-103 teste, docs com >=108 palavras, exceto docs usados como "
                                  "prompt; prompt = 60 palavras, continuação = 48) + 10 loops do E8 (rep. 4-gramas "
                                  ">= 0,4 nas 48 palavras; 4 M, 3 L, 3 XL; fora dos 40 do G; prompts distintos dentro de cada modelo)",
                       "G": "40 insumos de G-metrica-coerencia/juiz_insumos.jsonl (chave em juiz_chave.json)"},
        "n_textos": len(lista), "cobertura_fontes": dict(sorted(cobertura.items())),
        "gabarito": {x["id"]: x["fontes"] for x in sorted(lista, key=lambda y: y["id"])},
    }
    json.dump(gab, open(AQUI / "_chave" / "gabarito.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps({"n": len(lista), "kf": kf, "ke": ke, "cobertura": gab["cobertura_fontes"]}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
