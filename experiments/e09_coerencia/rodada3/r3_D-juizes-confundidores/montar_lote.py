"""r3 — lote CEGO de julgamento (escolha forçada pareada) + gabarito separado. Montado pelo implementador, julgado no W2.

Conjuntos (lacunas 4, 5, extra e r3_G-T1-exato-referencia):
  CTRL-nulo-MG-MD   calm_m do r2_G-ancora-pythia (M_G) × oficial do r2_D-centroide-medoide (M_D): mesma regra, outra execução
  D-filtro-oficial  filtro do r2_D-penalidade-latente × M_D (guarda nova anotada no gabarito)
  XL-MG             calm_xl × calm_m do r2_G-ancora-pythia (mesma execução)
  G-P1puro-XLT1     Pythia-410m T=1 puro (r3_G) × CALM-XL T=1 (r2_G-busca-v2_xl T1_s), s = 0, 1
  G-P1puro-Pp09     Pythia T=1 puro × Pythia top-p 0,9 (calibração), s por hash do prompt
  G-nulo-XLs0s1     CALM-XL T1_s0 × T1_s1 (controle nulo do G)
Controles: humano × loop sintético (13) e pares idênticos (13). Limpeza = a do R2 (montar_pares.detok + pós-passo, 96 palavras;
conjuntos D/XL-MG: lados iguais se o menor tiver ≥ 40 palavras, senão cada um até 96 — regra do R2; conjuntos G: SEMPRE cortados
no comprimento do menor, porque o CALM T=1 tem só 64 tokens e a Pythia 200 — desvio registrado). Prompt mostrado = últimas 40
palavras. A/B balanceado por hash dentro do conjunto; ids opacos; nenhum lote com o mesmo documento repetido.
Saída: lote/textos.jsonl, lote/INSTRUCOES_JUIZ.md, lote/_chave/gabarito.json (NÃO mostrar aos juízes).
Uso: CALM_T6/.venv/bin/python montar_lote.py [--saida lote]
"""
import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

AQUI = Path(__file__).resolve().parent
E = AQUI.parents[2]
GA = E / "_laco/rodada2/G-ancora-pythia"
sys.path.insert(0, str(GA))
sys.path.insert(0, str(AQUI))
from montar_pares import detok as _detok  # noqa: E402
from confund import feats  # noqa: E402

SAL = "calm-r3-julgamento-20261207"
PAL, PROMPT_PAL, PISO, LOOP_PAL = 96, 40, 40, 12
FILA = E / "_spark/calm-fila"
PYTHIA_R3 = AQUI.parent / "r3_G-T1-exato-referencia/geracoes_pythia.json"


def detok(t):
    t = _detok(t)
    while True:
        u = re.sub(r" ([.,;:!?%])", r"\1", t)
        if u == t:
            return t
        t = u


def h(*a):
    return hashlib.sha256((SAL + "|" + "|".join(map(str, a))).encode()).hexdigest()


def palavras(t):
    d = detok(t)
    return d.split(" ") if d else []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--saida", default=str(AQUI / "lote"))
    args = ap.parse_args()
    OUT = Path(args.saida)
    T = {}        # (cond, chave_prompt, s) -> (texto, meta)
    P = {}        # chave_prompt -> (prompt_texto, documento)
    pr16 = {x["prompt_id"]: x for x in json.load(open(GA / "prompts16.json"))["itens"]}
    for pid, x in pr16.items():
        P[("p16", pid)] = (x["prompt_texto"], x["documento"])
        for s in (0, 1):
            T[("humano", ("p16", pid), s)] = (x["humano_texto"], {"fonte": "WikiText-103 teste", "documento": x["documento"]})
    for g in json.load(open(FILA / "r2_G-ancora-pythia.json"))["geracoes"]:
        T[(g["condicao"], ("p16", g["prompt_id"]), g["semente"])] = (g["texto"], {"fonte": "r2_G-ancora-pythia.json", "modelo": g["modelo"], "regra": g["regra"]})
    for g in json.load(open(FILA / "r2_D-centroide-medoide.json"))["geracoes"]:
        if g["condicao"] == "oficial":
            assert pr16[g["prompt_id"]]["prompt_texto"] == g["prompt_texto"]
            T[("calm_m_D", ("p16", g["prompt_id"]), g["semente"])] = (g["texto"], {"fonte": "r2_D-centroide-medoide.json", "modelo": "CALM-M", "condicao_original": "oficial"})
    for g in json.load(open(FILA / "r2_D-penalidade-latente.json"))["geracoes"]:
        if g["condicao"] == "filtro":
            T[("filtro", ("p16", g["prompt_id"]), g["semente"])] = (g["texto"], {"fonte": "r2_D-penalidade-latente.json", "modelo": "CALM-M", "condicao_original": "filtro"})
    gbx = json.load(open(FILA / "r2_G-busca-x-modelo-v2_xl.json"))
    valid_xl = {}
    for t in gbx["textos"]:
        k = ("gb", t["prompt_id"])
        P[k] = (t["prompt"], t["documento"])
        for s in (0, 1):
            c = t["continuacoes"][f"T1_s{s}"]
            T[("calm_xl_T1", k, s)] = (c["texto"], {"fonte": "r2_G-busca-x-modelo-v2_xl.json", "modelo": "CALM-XL", "regra": "T=1 (1 amostra)", "valida": c["valida"]})
            valid_xl[(k, s)] = c["valida"]
    tem_pythia = PYTHIA_R3.exists()
    if tem_pythia:
        for g in json.load(open(PYTHIA_R3))["geracoes"]:
            T[(g["condicao"], ("gb", g["prompt_id"]), g["semente"])] = (g["texto"], {"fonte": "r3_G-T1-exato-referencia/geracoes_pythia.json", "modelo": g["modelo"],
                                                                                    "temperatura": g["temperatura"], "top_p": g["top_p"], "valida": g["valida"]})
    pids16 = sorted(pr16)
    pidsgb = sorted({k[1] for (c, k, s) in T if k[0] == "gb"})

    def cortar(ta, tb, sempre_igual=False):
        wa, wb = palavras(ta), palavras(tb)
        m = min(len(wa), len(wb))
        if m >= PISO or (sempre_igual and m >= 10):
            n = min(PAL, m)
            return " ".join(wa[:n]), " ".join(wb[:n]), {"regra_corte": "igual", "palavras_A": n, "palavras_B": n}
        na, nb = min(PAL, len(wa)), min(PAL, len(wb))
        return " ".join(wa[:na]), " ".join(wb[:nb]), {"regra_corte": "desigual_piso", "palavras_A": na, "palavras_B": nb}

    conjuntos = [("CTRL-nulo-MG-MD", "calm_m", "calm_m_D", [(("p16", p), s) for p in pids16 for s in (0, 1)], False),
                 ("D-filtro-oficial", "filtro", "calm_m_D", [(("p16", p), s) for p in pids16 for s in (0, 1)], False),
                 ("XL-MG", "calm_xl", "calm_m", [(("p16", p), s) for p in pids16 for s in (0, 1)], False),
                 ("G-nulo-XLs0s1", "calm_xl_T1", "calm_xl_T1", [(("gb", p), None) for p in pidsgb], True)]
    if tem_pythia:
        conjuntos += [("G-P1puro-XLT1", "pythia_T1_puro", "calm_xl_T1", [(("gb", p), s) for p in pidsgb for s in (0, 1)], True),
                      ("G-P1puro-Pp09", "pythia_T1_puro", "pythia_p09", [(("gb", p), int(h("s-p09", p), 16) % 2) for p in pidsgb], True)]
    itens, identicos, excluidos = [], [], []
    for nome, a, b, unid, igual in conjuntos:
        for k, s in unid:
            if nome == "G-nulo-XLs0s1":
                ka, kb = (a, k, 0), (b, k, 1)
            else:
                ka, kb = (a, k, s), (b, k, s)
            if ka not in T or kb not in T:
                excluidos.append({"conjunto": nome, "chave": str(k), "s": s, "motivo": "texto ausente"}); continue
            if T[ka][1].get("valida") is False or T[kb][1].get("valida") is False:
                excluidos.append({"conjunto": nome, "chave": str(k), "s": s, "motivo": "geração inválida (excluída em par)"}); continue
            xa, xb, info = cortar(T[ka][0], T[kb][0], igual)
            rec = {"conjunto": nome, "a": a, "b": b, "ka": ka, "kb": kb, "k": k, "s": s, "xa": xa, "xb": xb, "info": info, "tipo": "experimental"}
            if xa == xb:
                identicos.append(rec)
            else:
                itens.append(rec)
    # controles: humano x loop (13) e idênticos (13)
    ctrl = []
    for p in sorted(pids16, key=lambda p: h("ctrl-loop", p))[:13]:
        k = ("p16", p); s = int(h("ctrl-loop-s", p), 16) % 2
        base = palavras(T[("calm_m_D", k, s)][0])[:LOOP_PAL]
        loop = " ".join((base * (PAL // LOOP_PAL + 1))[:PAL])
        hum = " ".join(palavras(T[("humano", k, s)][0])[:PAL])
        ctrl.append({"conjunto": "CTRL-humano-loop", "a": "humano", "b": "loop_sintetico", "ka": ("humano", k, s), "kb": None, "k": k, "s": s,
                     "xa": hum, "xb": loop, "info": {"regra_corte": "igual", "palavras_A": PAL, "palavras_B": PAL,
                                                     "loop": f"primeiras {LOOP_PAL} palavras limpas do M_D repetidas até {PAL}"},
                     "tipo": "controle", "esperado": "humano"})
    idsel = sorted(identicos, key=lambda r: h("ident", r["conjunto"], r["k"], r["s"]))[:13]
    for r in idsel:
        ctrl.append(dict(r, conjunto="CTRL-identico", tipo="controle", esperado="indiferente (texto_A == texto_B)",
                         origem_identico=f"empate por construção em {r['conjunto']}"))
    rot = ["calm_xl", "calm_m", "pythia_T1_puro", "calm_m_D", "humano", "calm_xl_T1"]
    i = 0
    cands = [(("p16", p), s) for p in pids16 for s in (0, 1)] + [(("gb", p), s) for p in pidsgb for s in (0, 1)]
    for k, s in sorted(cands, key=lambda x: h("ident-dup", x[0], x[1])):
        if sum(c["conjunto"] == "CTRL-identico" for c in ctrl) >= 13:
            break
        cond = rot[i % len(rot)]
        i += 1
        if (cond, k, s) not in T:
            continue
        w = palavras(T[(cond, k, s)][0])
        if len(w) < PISO:
            continue
        x = " ".join(w[:PAL])
        ctrl.append({"conjunto": "CTRL-identico", "a": cond, "b": cond, "ka": (cond, k, s), "kb": (cond, k, s), "k": k, "s": s, "xa": x, "xb": x,
                     "info": {"regra_corte": "igual", "palavras_A": len(x.split()), "palavras_B": len(x.split())},
                     "tipo": "controle", "esperado": "indiferente (texto_A == texto_B)", "origem_identico": f"duplicado de {cond}"})
    itens += ctrl
    for it in itens:
        it["id"] = "r3j" + h("id", it["conjunto"], it["k"], it["s"], it["a"], it["b"])[:10]
    assert len({it["id"] for it in itens}) == len(itens)
    for c in sorted({it["conjunto"] for it in itens}):
        grupo = sorted([it for it in itens if it["conjunto"] == c], key=lambda it: h("ab", it["id"]))
        ini = int(h("ab-ini", c), 16) % 2
        for j, it in enumerate(grupo):
            it["trocar"] = (j + ini) % 2 == 1
    # lotes sem documento repetido
    doc = lambda it: P[it["k"]][1]
    por_d = defaultdict(list)
    for it in sorted(itens, key=lambda it: h("ordem", it["id"])):
        por_d[doc(it)].append(it)
    n_lotes = max(max(len(v) for v in por_d.values()), -(-len(itens) // 16))
    lotes = [[] for _ in range(n_lotes)]
    for d in sorted(por_d, key=lambda d: (-len(por_d[d]), d)):
        for it in por_d[d]:
            j = min(range(n_lotes), key=lambda j: (len(lotes[j]) + (10 ** 6 if any(doc(x) == d for x in lotes[j]) else 0), h("lote", it["id"], j)))
            assert not any(doc(x) == d for x in lotes[j])
            lotes[j].append(it)
    for L in lotes:
        L.sort(key=lambda it: h("dentro", it["id"]))
    OUT.mkdir(exist_ok=True, parents=True); (OUT / "_chave").mkdir(exist_ok=True)
    linhas, gab = [], {}
    pos = 0
    for nl, L in enumerate(lotes):
        for it in L:
            pos += 1
            A, B = (it["xb"], it["xa"]) if it["trocar"] else (it["xa"], it["xb"])
            cA, cB = (it["b"], it["a"]) if it["trocar"] else (it["a"], it["b"])
            kA, kB = (it["kb"], it["ka"]) if it["trocar"] else (it["ka"], it["kb"])
            ptxt = " ".join(detok(P[it["k"]][0]).split(" ")[-PROMPT_PAL:])
            linhas.append({"id": it["id"], "lote": nl, "prompt": ptxt, "texto_A": A, "texto_B": B})
            info = dict(it["info"])
            if it["trocar"]:
                info["palavras_A"], info["palavras_B"] = info["palavras_B"], info["palavras_A"]
            fA, fB = feats(A), feats(B)
            g = {"conjunto": it["conjunto"], "tipo": it["tipo"], "A": cA, "B": cB, "prompt": f"{it['k'][0]}:{it['k'][1]}",
                 "documento": doc(it), "semente_A": kA[2] if kA else it["s"], "semente_B": kB[2] if kB else it["s"],
                 "lote": nl, "linha": pos, **info,
                 "meta_A": T[kA][1] if kA in T else {"fonte": "loop sintético"}, "meta_B": T[kB][1] if kB in T else {"fonte": "loop sintético"},
                 "guarda_nova": {"A": fA, "B": fB, "delta_A_menos_B": {kk: fA[kk] - fB[kk] for kk in fA}}}
            if it["tipo"] == "controle":
                g["esperado"] = it["esperado"]
                if "origem_identico" in it:
                    g["origem_identico"] = it["origem_identico"]
            gab[it["id"]] = g
    with open(OUT / "textos.jsonl", "w", encoding="utf-8") as f:
        for l in linhas:
            f.write(json.dumps(l, ensure_ascii=False) + "\n")
    resumo = {"itens": len(linhas), "lotes": len(lotes), "por_conjunto": dict(Counter(g["conjunto"] for g in gab.values())),
              "A_por_conjunto": {c: dict(Counter(g["A"] for g in gab.values() if g["conjunto"] == c)) for c in sorted({g["conjunto"] for g in gab.values()})},
              "regra_corte": dict(Counter((g["conjunto"], g["regra_corte"]) for g in gab.values()).most_common()) if False else
                             {c: dict(Counter(g["regra_corte"] for g in gab.values() if g["conjunto"] == c)) for c in sorted({g["conjunto"] for g in gab.values()})},
              "identicos_por_construcao": dict(Counter(r["conjunto"] for r in identicos)),
              "excluidos": excluidos, "pythia_r3_presente": tem_pythia,
              "max_itens_por_lote": max(len(L) for L in lotes)}
    json.dump({"descricao": "Gabarito do julgamento cego da rodada 3 (lote do r3_D-juizes-confundidores). NÃO mostrar aos juízes.",
               "sal": SAL, "limpeza": "montar_pares.detok + pós-passo, 96 palavras; D/XL-MG: regra do R2 (igual se menor ≥ 40); G: sempre igual ao menor",
               "notas": ["M_G = calm_m do r2_G-ancora-pythia; M_D = oficial do r2_D-centroide-medoide (= oficial do D-penalidade).",
                         "CTRL-nulo-MG-MD e G-nulo-XLs0s1 são controles nulos: a preferência esperada é ~50%.",
                         "guarda_nova: confundidores do texto mostrado (rep4 de palavras, rep de 10-gramas de caracteres, frações numérica/pontuação, comprimento, 'the the', não-ASCII)."],
               "resumo": resumo, "gabarito": gab}, open(OUT / "_chave/gabarito.json", "w"), ensure_ascii=False, indent=1)
    (OUT / "INSTRUCOES_JUIZ.md").write_text(
        "# Instruções ao juiz (lote r3)\n\nPara cada item: um trecho inicial (prompt) e duas continuações, A e B. Escolha a continuação "
        "mais COERENTE como continuação do prompt (sentido, consistência de fatos e de tema, gramática).\n\n"
        "- Responda `A`, `B` ou `empate`. Se as duas forem incoerentes (nenhuma faz sentido), responda `empate`: NÃO desempate por "
        "\"repete menos\", comprimento, números ou pontuação.\n- Dê a coerência do texto escolhido (ou do melhor, em empate) de 1 a 5 "
        "(1 = sem sentido, 3 = frases com sentido local mas sem fio, 5 = fluente e coerente como texto humano).\n"
        "- Marque `loop: true` se algum dos textos repetir trechos literalmente.\n- Formato por item: "
        "{\"id\": ..., \"escolha\": \"A\"|\"B\"|\"empate\", \"coerencia\": 1-5, \"loop\": bool, \"motivo\": \"<= 12 palavras\"}\n",
        encoding="utf-8")
    print(json.dumps(resumo, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
