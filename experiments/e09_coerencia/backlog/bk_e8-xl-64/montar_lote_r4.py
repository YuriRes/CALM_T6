"""r4 — lote CEGO de julgamento (2 juízes no W2) para r4_G-juiz2-normalizado + r4_D-pares-e-voto (a). Ver PLANO.md dos dois.

Conjuntos:
  CRU:<conjunto R3>     os 236 itens da R3, MESMOS textos e mesma ordem A/B (ids novos) -> juiz 2 nos 236 + controle "sem normalização"
  G-P1puro-XLT1-N       Pythia T=1 puro × CALM-XL T=1, textos NORMALIZADOS (regras fixadas no PLANO)
  G-P1puro-Pp09-N       Pythia T=1 puro × Pythia top-p 0,9, normalizados (calibração)
  CTRL-humano-loop-N    humano normalizado × loop sintético (âncora)
  CTRL-identico-N       texto normalizado duplicado (âncora de empate)
  D-pen05-of-rep        pen_0.5 × oficial (r2_D-penalidade-latente), 4 combinações de semente, só |Δrep4| <= 0,05
  D-XL-MG-x-rep         calm_xl × calm_m (r2_G-ancora-pythia), sementes cruzadas, só |Δrep4| <= 0,05
Saída: lote/textos.jsonl, lote/INSTRUCOES_JUIZ.md, lote/_chave/gabarito.json (NÃO mostrar aos juízes), lote/resumo.json.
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
sys.path.insert(0, str(AQUI))
from montar_pares import detok as _detok  # noqa: E402  (cópia de rodada2/G-ancora-pythia)
from confund import feats, rep4  # noqa: E402            (cópia de rodada3/r3_D-juizes-confundidores)

SAL = "calm-r4-julgamento-20261207"
SAL_R3 = "calm-r3-julgamento-20261207"
PAL, PROMPT_PAL, PISO, LOOP_PAL, MIN_PAL, RAZAO_MAX = 96, 40, 40, 12, 12, 1.15
FILA = E / "_spark/calm-fila"
R3 = E / "_laco/rodada3"
GA = E / "_laco/rodada2/G-ancora-pythia"
LIM_REP = 0.05
TERM = re.compile(r"[.!?][\"'”’)\]]*$")


def detok(t):  # limpeza do R3
    t = _detok(t)
    while True:
        u = re.sub(r" ([.,;:!?%])", r"\1", t)
        if u == t:
            return t
        t = u


def limpar_artefatos(t):  # regra 1 da normalização (só formato)
    t = t.replace("<unk>", " ")
    t = "".join(" " if (ord(c) < 32 or c in " ​  ") else c for c in t)
    t = detok(t)
    t = re.sub(r"\s?@([-.,])@?\s?", r"\1", t)          # restos partidos de @-@, @,@, @.@
    t = re.sub(r"\s?([-.,])@\s?", r"\1", t)
    t = re.sub(r"(^|\s)@+(?=\s|$)", r"\1", t)
    return re.sub(r"\s+", " ", t).strip()


def h(*a, sal=SAL):
    return hashlib.sha256((sal + "|" + "|".join(map(str, a))).encode()).hexdigest()


def pal_r3(t):
    d = detok(t)
    return d.split(" ") if d else []


def cortes(w):
    return [c for c in range(MIN_PAL, min(len(w), PAL) + 1) if TERM.search(w[c - 1])]


def fechar(w):
    if TERM.search(w[-1]):
        return " ".join(w)
    u = re.sub(r"[,;:\-–—(\[\"']+$", "", w[-1])
    return " ".join(w[:-1] + ([u] if u else [])) + " …"


def normalizar_par(ta, tb):
    wa, wb = limpar_artefatos(ta).split(" "), limpar_artefatos(tb).split(" ")
    wa, wb = [x for x in wa if x], [x for x in wb if x]
    if len(wa) < MIN_PAL or len(wb) < MIN_PAL:
        return None, {"descartado": "lado vazio (< %d palavras)" % MIN_PAL, "palavras_A": len(wa), "palavras_B": len(wb)}
    melhor = None
    for ca in cortes(wa):
        for cb in cortes(wb):
            if max(ca, cb) / min(ca, cb) <= RAZAO_MAX:
                k = (min(ca, cb), -abs(ca - cb))
                if melhor is None or k > melhor[0]:
                    melhor = (k, ca, cb)
    if melhor:
        _, ca, cb = melhor
        return (" ".join(wa[:ca]), " ".join(wb[:cb])), {"regra_norm": "frase_completa", "palavras_A": ca, "palavras_B": cb}
    n = min(len(wa), len(wb), PAL)
    return (fechar(wa[:n]), fechar(wb[:n])), {"regra_norm": "reticencias_simetricas", "palavras_A": n, "palavras_B": n}


def normalizar_um(t):
    w = [x for x in limpar_artefatos(t).split(" ") if x]
    c = cortes(w)
    if c:
        return " ".join(w[:c[-1]]), "frase_completa"
    return fechar(w[:PAL]), "reticencias"


def cortar_r3(ta, tb, sempre_igual=False):
    wa, wb = pal_r3(ta), pal_r3(tb)
    m = min(len(wa), len(wb))
    if m >= PISO or (sempre_igual and m >= 10):
        n = min(PAL, m)
        return " ".join(wa[:n]), " ".join(wb[:n]), {"regra_corte": "igual", "palavras_A": n, "palavras_B": n}
    na, nb = min(PAL, len(wa)), min(PAL, len(wb))
    return " ".join(wa[:na]), " ".join(wb[:nb]), {"regra_corte": "desigual_piso", "palavras_A": na, "palavras_B": nb}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--saida", default=str(AQUI / "lote"))
    args = ap.parse_args()
    OUT = Path(args.saida)
    itens = []
    # ---------------- CRU: 236 itens da R3 ----------------
    g3 = json.load(open(R3 / "julgamento/_chave/gabarito.json"))["gabarito"]
    for l in open(R3 / "julgamento/textos.jsonl", encoding="utf-8"):
        x = json.loads(l)
        g = g3[x["id"]]
        itens.append({"conjunto": "CRU:" + g["conjunto"], "tipo": g["tipo"], "prompt_txt": x["prompt"], "A_txt": x["texto_A"], "B_txt": x["texto_B"],
                      "A": g["A"], "B": g["B"], "prompt": g["prompt"], "documento": g["documento"], "semente_A": g.get("semente_A"),
                      "semente_B": g.get("semente_B"), "fixo_AB": True, "id_r3": x["id"], "esperado": g.get("esperado"),
                      "info": {k: g[k] for k in ("regra_corte", "palavras_A", "palavras_B") if k in g}})
    # ---------------- fontes ----------------
    T, P = {}, {}
    pr16 = {x["prompt_id"]: x for x in json.load(open(GA / "prompts16.json"))["itens"]}
    for pid, x in pr16.items():
        P[("p16", pid)] = (x["prompt_texto"], x["documento"])
        for s in (0, 1):
            T[("humano", ("p16", pid), s)] = x["humano_texto"]
    for g in json.load(open(FILA / "r2_G-ancora-pythia.json"))["geracoes"]:
        T[(g["condicao"], ("p16", g["prompt_id"]), g["semente"])] = g["texto"]
    for g in json.load(open(FILA / "r2_D-penalidade-latente.json"))["geracoes"]:
        assert pr16[g["prompt_id"]]["prompt_texto"] == g["prompt_texto"]
        T[("D:" + g["condicao"], ("p16", g["prompt_id"]), g["semente"])] = g["texto"]
    valida = {}
    for t in json.load(open(FILA / "r2_G-busca-x-modelo-v2_xl.json"))["textos"]:
        k = ("gb", t["prompt_id"]); P[k] = (t["prompt"], t["documento"])
        for s in (0, 1):
            c = t["continuacoes"][f"T1_s{s}"]; T[("calm_xl_T1", k, s)] = c["texto"]; valida[("calm_xl_T1", k, s)] = bool(c["valida"])
    for g in json.load(open(R3 / "r3_G-T1-exato-referencia/geracoes_pythia.json"))["geracoes"]:
        k = (g["condicao"], ("gb", g["prompt_id"]), g["semente"]); T[k] = g["texto"]; valida[k] = bool(g["valida"])
    pids16, pidsgb = sorted(pr16), sorted({k[1] for (c, k, s) in T if k[0] == "gb"})
    ptxt = lambda k: " ".join(detok(P[k][0]).split(" ")[-PROMPT_PAL:])
    descartes = []

    def add(conj, tipo, a, b, k, sa, sb, xa, xb, info, esperado=None):
        itens.append({"conjunto": conj, "tipo": tipo, "prompt_txt": ptxt(k), "A_txt": xa, "B_txt": xb, "A": a, "B": b,
                      "prompt": f"{k[0]}:{k[1]}", "documento": P[k][1], "semente_A": sa, "semente_B": sb, "fixo_AB": False,
                      "esperado": esperado, "info": info})
    # ---------------- NORM ----------------
    for p in pidsgb:
        k = ("gb", p)
        for s in (0, 1):
            ka, kb = ("pythia_T1_puro", k, s), ("calm_xl_T1", k, s)
            if not (valida.get(ka) and valida.get(kb)):
                descartes.append({"conjunto": "G-P1puro-XLT1-N", "prompt": p, "s": s, "motivo": "geração inválida"}); continue
            par, info = normalizar_par(T[ka], T[kb])
            if par is None:
                descartes.append({"conjunto": "G-P1puro-XLT1-N", "prompt": p, "s": s, "motivo": info["descartado"]}); continue
            add("G-P1puro-XLT1-N", "experimental", "pythia_T1_puro", "calm_xl_T1", k, s, s, par[0], par[1], info)
        s = int(h("s-p09", p, sal=SAL_R3), 16) % 2
        ka, kb = ("pythia_T1_puro", k, s), ("pythia_p09", k, s)
        if valida.get(ka) and valida.get(kb):
            par, info = normalizar_par(T[ka], T[kb])
            if par is None:
                descartes.append({"conjunto": "G-P1puro-Pp09-N", "prompt": p, "s": s, "motivo": info["descartado"]})
            else:
                add("G-P1puro-Pp09-N", "experimental", "pythia_T1_puro", "pythia_p09", k, s, s, par[0], par[1], info)
    for p in sorted(pids16, key=lambda p: h("ctrl-loop", p, sal=SAL_R3))[:13]:
        k = ("p16", p); s = int(h("ctrl-loop-s", p, sal=SAL_R3), 16) % 2
        hum, regra = normalizar_um(T[("humano", k, s)])
        n = len(hum.split(" "))
        base = [x for x in limpar_artefatos(T[("D:oficial", k, s)]).split(" ") if x][:LOOP_PAL]
        loop = " ".join((base * (n // LOOP_PAL + 1))[:n])
        add("CTRL-humano-loop-N", "controle", "humano", "loop_sintetico", k, s, s, hum, loop,
            {"regra_norm": regra, "palavras_A": n, "palavras_B": n}, esperado="humano")
    for p in sorted(pidsgb, key=lambda p: h("ident-n", p))[:6]:
        k = ("gb", p); s = int(h("ident-n-s", p), 16) % 2
        if not valida.get(("pythia_T1_puro", k, s)):
            continue
        x, regra = normalizar_um(T[("pythia_T1_puro", k, s)])
        add("CTRL-identico-N", "controle", "pythia_T1_puro", "pythia_T1_puro", k, s, s, x, x,
            {"regra_norm": regra, "palavras_A": len(x.split()), "palavras_B": len(x.split())}, esperado="indiferente (texto_A == texto_B)")
    # ---------------- D: pares com |Δrep4| <= 0,05 ----------------
    candidatos_D = {"D-pen05-of-rep": [], "D-XL-MG-x-rep": [], "XL-MG-mesma-semente(no CRU)": []}
    for p in pids16:
        k = ("p16", p)
        for sa in (0, 1):
            for sb in (0, 1):
                for conj, a, b, ca, cb in (("D-pen05-of-rep", "pen_0.5", "calm_m_oficial_D", "D:pen_0.5", "D:oficial"),
                                           ("D-XL-MG-x-rep", "calm_xl", "calm_m", "calm_xl", "calm_m")):
                    xa, xb, info = cortar_r3(T[(ca, k, sa)], T[(cb, k, sb)])
                    d = rep4(xa) - rep4(xb)
                    nome = conj if not (conj == "D-XL-MG-x-rep" and sa == sb) else "XL-MG-mesma-semente(no CRU)"
                    candidatos_D[nome].append({"prompt": p, "sa": sa, "sb": sb, "delta_rep4": d, "identicos": xa == xb})
                    if nome.endswith("(no CRU)") or abs(d) > LIM_REP or xa == xb:
                        continue
                    add(conj, "experimental", a, b, k, sa, sb, xa, xb, dict(info, delta_rep4=d))
    # ---------------- ids, A/B, lotes ----------------
    for it in itens:
        it["id"] = "r4j" + h("id", it["conjunto"], it["prompt"], it["semente_A"], it["semente_B"], it["A"], it["B"], it.get("id_r3"))[:10]
    assert len({it["id"] for it in itens}) == len(itens), "ids repetidos"
    for c in sorted({it["conjunto"] for it in itens}):
        grupo = sorted([it for it in itens if it["conjunto"] == c and not it["fixo_AB"]], key=lambda it: h("ab", it["id"]))
        ini = int(h("ab-ini", c), 16) % 2
        for j, it in enumerate(grupo):
            if (j + ini) % 2 == 1:
                it["A_txt"], it["B_txt"] = it["B_txt"], it["A_txt"]
                it["A"], it["B"] = it["B"], it["A"]
                it["semente_A"], it["semente_B"] = it["semente_B"], it["semente_A"]
                inf = it["info"]
                inf["palavras_A"], inf["palavras_B"] = inf.get("palavras_B"), inf.get("palavras_A")
                if "delta_rep4" in inf:
                    inf["delta_rep4"] = -inf["delta_rep4"]
                it["trocado"] = True
    por_d = defaultdict(list)
    for it in sorted(itens, key=lambda it: h("ordem", it["id"])):
        por_d[str(it["documento"])].append(it)
    n_lotes = max(max(len(v) for v in por_d.values()), -(-len(itens) // 16))
    lotes = [[] for _ in range(n_lotes)]
    for d in sorted(por_d, key=lambda d: (-len(por_d[d]), d)):
        for it in por_d[d]:
            j = min(range(n_lotes), key=lambda j: (len(lotes[j]) + (10 ** 6 if any(str(x["documento"]) == d for x in lotes[j]) else 0), h("lote", it["id"], j)))
            assert not any(str(x["documento"]) == d for x in lotes[j])
            lotes[j].append(it)
    for L in lotes:
        L.sort(key=lambda it: h("dentro", it["id"]))
    OUT.mkdir(exist_ok=True, parents=True); (OUT / "_chave").mkdir(exist_ok=True)
    linhas, gab, pos = [], {}, 0
    for nl, L in enumerate(lotes):
        for it in L:
            pos += 1
            linhas.append({"id": it["id"], "lote": nl, "prompt": it["prompt_txt"], "texto_A": it["A_txt"], "texto_B": it["B_txt"]})
            fA, fB = feats(it["A_txt"]), feats(it["B_txt"])
            g = {k: it[k] for k in ("conjunto", "tipo", "A", "B", "prompt", "documento", "semente_A", "semente_B")}
            g.update({"lote": nl, "linha": pos, **it["info"], "id_r3": it.get("id_r3"), "trocado_AB": it.get("trocado", False),
                      "guarda": {"A": fA, "B": fB, "delta_A_menos_B": {kk: fA[kk] - fB[kk] for kk in fA}}})
            if it.get("esperado"):
                g["esperado"] = it["esperado"]
            gab[it["id"]] = g
    with open(OUT / "textos.jsonl", "w", encoding="utf-8") as f:
        for l in linhas:
            f.write(json.dumps(l, ensure_ascii=False) + "\n")
    resumo = {"itens": len(linhas), "lotes": len(lotes), "max_itens_por_lote": max(len(L) for L in lotes),
              "por_conjunto": dict(sorted(Counter(g["conjunto"] for g in gab.values()).items())),
              "regra_norm": {c: dict(Counter(g.get("regra_norm") for g in gab.values() if g["conjunto"] == c))
                             for c in sorted({g["conjunto"] for g in gab.values()}) if c.endswith("-N")},
              "descartes_norm": descartes,
              "D_candidatos": {c: {"total": len(v), "abs_delta_rep4_le_0.05": sum(abs(x["delta_rep4"]) <= LIM_REP and not x["identicos"] for x in v),
                                   "identicos": sum(x["identicos"] for x in v),
                                   "prompts_com_par": len({x["prompt"] for x in v if abs(x["delta_rep4"]) <= LIM_REP and not x["identicos"]})}
                               for c, v in candidatos_D.items()},
              "D_candidatos_detalhe": candidatos_D}
    json.dump(resumo, open(OUT / "resumo.json", "w"), ensure_ascii=False, indent=1)
    json.dump({"descricao": "Gabarito do julgamento cego da rodada 4 (r4_G-juiz2-normalizado + r4_D-pares-e-voto). NÃO mostrar aos juízes.",
               "sal": SAL, "juizes_por_lote": 2,
               "normalizacao": "PLANO.md do r4_G-juiz2-normalizado, regras 1-4 (artefatos; frase completa com razão <= 1,15; senão reticências simétricas; lado < 12 palavras descartado)",
               "notas": ["CRU:* = textos e ordem A/B idênticos aos da R3 (id_r3 aponta para rodada3/julgamento).",
                         "D-*-rep: só pares com |Δrep4| <= 0,05 no texto mostrado; delta_rep4 = A − B.",
                         "M_G = calm_m do r2_G-ancora-pythia; calm_m_oficial_D = oficial do r2_D-penalidade-latente."],
               "resumo": {k: v for k, v in resumo.items() if k != "D_candidatos_detalhe"}, "gabarito": gab},
              open(OUT / "_chave/gabarito.json", "w"), ensure_ascii=False, indent=1)
    (OUT / "INSTRUCOES_JUIZ.md").write_text(
        "# Instruções ao juiz (lote r4)\n\nPara cada item: um trecho inicial (prompt) e duas continuações, A e B. Escolha a continuação "
        "mais COERENTE como continuação do prompt (sentido, consistência de fatos e de tema, gramática).\n\n"
        "- Responda `A`, `B` ou `empate`. Se as duas forem incoerentes (nenhuma faz sentido), responda `empate`: NÃO desempate por "
        "\"repete menos\", comprimento, números ou pontuação.\n"
        "- Dê a coerência de CADA texto, de 1 a 5 (1 = sem sentido, 3 = frases com sentido local mas sem fio, 5 = fluente e coerente "
        "como texto humano): `coerencia_A` e `coerencia_B`.\n"
        "- Marque `loop: true` se algum dos textos repetir trechos literalmente.\n- Formato por item: "
        "{\"id\": ..., \"escolha\": \"A\"|\"B\"|\"empate\", \"coerencia_A\": 1-5, \"coerencia_B\": 1-5, \"loop\": bool, \"motivo\": \"<= 12 palavras\"}\n"
        "- Julgue cada item de forma independente. Não há informação sobre a origem dos textos.\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in resumo.items() if k not in ("D_candidatos_detalhe", "descartes_norm")}, indent=1, ensure_ascii=False))
    print("descartes_norm:", len(descartes))


if __name__ == "__main__":
    main()
