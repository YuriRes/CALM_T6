"""Rodada 2 — conjunto CEGO de julgamento (escolha forçada pareada) + gabarito separado.

Fontes:
  G-ancora-pythia/prompts16.json (humano, prompt), pythia_16.json (pythia_p09)
  _spark/calm-fila/r2_G-ancora-pythia.json (calm_xl; o calm_m deste arquivo NÃO é usado)
  _spark/calm-fila/r2_D-centroide-medoide.json (oficial = CALM-M oficial, centroide, medoide)
  _spark/calm-fila/r2_D-penalidade-latente.json (pen_0.5, pen_1; o oficial deste arquivo é idêntico ao do D-centroide)
Conjuntos: H-P, P-XL, P-M, XL-M (M = oficial do D-centroide-medoide), D-centroide-oficial, D-medoide-oficial,
D-pen0.5-oficial, D-pen1-oficial. Controles (10%): humano x loop sintético e pares idênticos.
Limpeza única: montar_pares.detok -> espaço único -> 96 palavras; se o lado mais curto tiver >= PISO palavras,
os dois lados são cortados no mesmo número (regra registrada); se tiver < PISO, cada lado fica com até 96
(desvio registrado: igualar a 5-20 palavras apagaria a comparação).
Prompt mostrado: últimas 40 palavras do prompt limpo.
"""
import hashlib, json, sys
from collections import Counter, defaultdict
from pathlib import Path

E = Path("<RAIZ_LINUX>/experimentos")
GA = E / "_laco/rodada2/G-ancora-pythia"
sys.path.insert(0, str(GA))
from montar_pares import detok as _detok, marcas  # mesma limpeza do implementador
import re

def detok(t):
    # pós-passo uniforme (todas as condições): o detok original corrige ' .' antes de colapsar espaços;
    # em textos com espaço duplo/quebra antes da pontuação sobrava ' .'. Reaplica até estabilizar.
    t = _detok(t)
    while True:
        u = re.sub(r" ([.,;:!?%])", r"\1", t)
        if u == t:
            return t
        t = u

OUT = E / "_laco/rodada2/julgamento"
SAL = "calm-r2-julgamento-20261207"
PAL, PROMPT_PAL, PISO, MAX_ITENS = 96, 40, 40, 260
LOOP_PAL = 12

def h(*a):
    return hashlib.sha256((SAL + "|" + "|".join(map(str, a))).encode()).hexdigest()

def palavras(t):
    return detok(t).split(" ") if detok(t) else []

prompts = {x["prompt_id"]: x for x in json.load(open(GA / "prompts16.json"))["itens"]}
T = {}   # (cond, pid, semente) -> (texto, meta)
for pid, x in prompts.items():
    for s in (0, 1):
        T[("humano", pid, s)] = (x["humano_texto"], {"fonte": "WikiText-103 teste", "documento": x["documento"]})
for g in json.load(open(GA / "pythia_16.json"))["geracoes"]:
    if g["condicao"] == "pythia_p09":
        T[("pythia_p09", g["prompt_id"], g["semente"])] = (g["texto"], {"fonte": g["modelo"], "temperatura": g["temperatura"], "top_p": g["top_p"]})
for g in json.load(open(E / "_spark/calm-fila/r2_G-ancora-pythia.json"))["geracoes"]:
    if g["condicao"] == "calm_xl":
        T[("calm_xl", g["prompt_id"], g["semente"])] = (g["texto"], {"fonte": "r2_G-ancora-pythia.json", "modelo": g["modelo"], "regra": g["regra"]})
for arq, conds in (("r2_D-centroide-medoide.json", ("oficial", "centroide", "medoide")),
                   ("r2_D-penalidade-latente.json", ("pen_0.5", "pen_1"))):
    d = json.load(open(E / "_spark/calm-fila" / arq))
    for g in d["geracoes"]:
        if g["condicao"] in conds:
            assert prompts[g["prompt_id"]]["prompt_texto"] == g["prompt_texto"]
            T[(g["condicao"], g["prompt_id"], g["semente"])] = (g["texto"], {"fonte": arq, "modelo": "CALM-M", "condicao_original": g["condicao"]})
ROTULO = {"oficial": "calm_m_oficial"}

conjuntos = [("H-P", "humano", "pythia_p09"), ("P-XL", "pythia_p09", "calm_xl"), ("P-M", "pythia_p09", "oficial"),
             ("XL-M", "calm_xl", "oficial"), ("D-centroide-oficial", "centroide", "oficial"),
             ("D-medoide-oficial", "medoide", "oficial"), ("D-pen0.5-oficial", "pen_0.5", "oficial"),
             ("D-pen1-oficial", "pen_1", "oficial")]
unid = [(pid, s) for pid in sorted(prompts) for s in (0, 1)]

def cortar(ta, tb):
    wa, wb = palavras(ta), palavras(tb)
    m = min(len(wa), len(wb))
    if m >= PISO:
        n = min(PAL, m)
        return " ".join(wa[:n]), " ".join(wb[:n]), {"regra_corte": "igual", "palavras_A": n, "palavras_B": n}
    na, nb = min(PAL, len(wa)), min(PAL, len(wb))
    return " ".join(wa[:na]), " ".join(wb[:nb]), {"regra_corte": "desigual_piso", "palavras_A": na, "palavras_B": nb}

itens_exp, empates_por_construcao = [], []
for nome, a, b in conjuntos:
    cand = []
    for pid, s in unid:
        xa, xb, info = cortar(T[(a, pid, s)][0], T[(b, pid, s)][0])
        rec = {"conjunto": nome, "a": a, "b": b, "pid": pid, "s": s, "xa": xa, "xb": xb, "info": info}
        if xa == xb:
            empates_por_construcao.append(rec)
        else:
            cand.append(rec)
    itens_exp.append((nome, cand))

N_CTRL = 26
n_exp_max = MAX_ITENS - N_CTRL
total_cand = sum(len(c) for _, c in itens_exp)
cortar_n = total_cand - n_exp_max
# corte determinístico e balanceado: retira dos conjuntos maiores, pares escolhidos por hash, nunca os 2 de um prompt
removidos = []
conts = {n: list(c) for n, c in itens_exp}
while cortar_n > 0:
    nome = max(conts, key=lambda k: (len(conts[k]), k))
    ja = Counter(r["pid"] for r in conts[nome])
    elegiveis = [r for r in conts[nome] if ja[r["pid"]] == 2]
    r = min(elegiveis, key=lambda r: h("corte", nome, r["pid"], r["s"]))
    conts[nome].remove(r); removidos.append(r); cortar_n -= 1

itens = []
for nome, _ in itens_exp:
    for r in conts[nome]:
        itens.append(dict(r, tipo="experimental"))

# controles
pids = sorted(prompts)
ctrl = []
ord_p = sorted(pids, key=lambda p: h("ctrl-loop", p))
for i, pid in enumerate(ord_p[:13]):
    s = int(h("ctrl-loop-s", pid), 16) % 2
    w_m = palavras(T[("oficial", pid, s)][0])
    base = w_m[:LOOP_PAL]
    loop = " ".join((base * (PAL // LOOP_PAL + 1))[:PAL])
    hum = " ".join(palavras(T[("humano", pid, s)][0])[:PAL])
    ctrl.append({"conjunto": "CTRL-humano-loop", "a": "humano", "b": "loop_sintetico", "pid": pid, "s": s, "xa": hum, "xb": loop,
                 "info": {"regra_corte": "igual", "palavras_A": PAL, "palavras_B": PAL,
                          "loop": f"primeiras {LOOP_PAL} palavras limpas do CALM-M oficial (mesmo prompt/semente) repetidas até {PAL}"},
                 "tipo": "controle", "esperado": "humano"})
ident = sorted(empates_por_construcao, key=lambda r: h("ident", r["conjunto"], r["pid"], r["s"]))[:13]
for r in ident:
    ctrl.append(dict(r, conjunto="CTRL-identico", tipo="controle", esperado="indiferente (texto_A == texto_B)",
                     origem_identico=f"empate por construção em {r['conjunto']} ({r['a']} == {r['b']} após limpeza)"))
rot = ["calm_xl", "pythia_p09", "oficial", "medoide", "humano", "pen_1"]
k = 0
for pid in sorted(pids, key=lambda p: h("ident-dup", p)):
    if len([c for c in ctrl if c["conjunto"] == "CTRL-identico"]) >= 13:
        break
    cond = rot[k % len(rot)]; s = int(h("ident-dup-s", pid), 16) % 2
    w = palavras(T[(cond, pid, s)][0])
    if len(w) < PISO:
        continue
    x = " ".join(w[:PAL]); k += 1
    ctrl.append({"conjunto": "CTRL-identico", "a": cond, "b": cond, "pid": pid, "s": s, "xa": x, "xb": x,
                 "info": {"regra_corte": "igual", "palavras_A": len(x.split()), "palavras_B": len(x.split())},
                 "tipo": "controle", "esperado": "indiferente (texto_A == texto_B)", "origem_identico": f"duplicado de {cond}"})
itens += ctrl
assert len(itens) <= MAX_ITENS, len(itens)

# A/B determinístico, ids opacos
for it in itens:
    it["id"] = "j" + h("id", it["conjunto"], it["pid"], it["s"], it["a"], it["b"])[:10]
# A/B balanceado por conjunto: ordena por hash e alterna (determinístico); começo sorteado por hash do conjunto
for c in sorted(set(it["conjunto"] for it in itens)):
    grupo = sorted([it for it in itens if it["conjunto"] == c], key=lambda it: h("ab", it["id"]))
    ini = int(h("ab-ini", c), 16) % 2
    for i, it in enumerate(grupo):
        it["trocar"] = (i + ini) % 2 == 1
assert len({it["id"] for it in itens}) == len(itens)

# lotes sem prompt repetido (o humano e o oficial se repetem entre conjuntos do mesmo prompt)
por_p = defaultdict(list)
for it in sorted(itens, key=lambda it: h("ordem", it["id"])):
    por_p[it["pid"]].append(it)
n_lotes = max(len(v) for v in por_p.values())
lotes = [[] for _ in range(n_lotes)]
for pid in sorted(por_p, key=lambda p: -len(por_p[p])):
    for it in por_p[pid]:
        j = min(range(n_lotes), key=lambda j: (len(lotes[j]) + (1 if any(x["pid"] == pid for x in lotes[j]) else 0) * 10**6, h("lote", it["id"], j)))
        assert not any(x["pid"] == pid for x in lotes[j])
        lotes[j].append(it)
for L in lotes:
    L.sort(key=lambda it: h("dentro", it["id"]))

OUT.mkdir(exist_ok=True); (OUT / "_chave").mkdir(exist_ok=True)
linhas, gab, mc = [], {}, defaultdict(Counter)
pos = 0
for nl, L in enumerate(lotes):
    for it in L:
        pos += 1
        A, B = (it["xb"], it["xa"]) if it["trocar"] else (it["xa"], it["xb"])
        cA, cB = (it["b"], it["a"]) if it["trocar"] else (it["a"], it["b"])
        ptxt = " ".join(detok(prompts[it["pid"]]["prompt_texto"]).split(" ")[-PROMPT_PAL:])
        linhas.append({"id": it["id"], "prompt": ptxt, "texto_A": A, "texto_B": B})
        for c, x in ((cA, A), (cB, B)):
            m = mc[ROTULO.get(c, c)]; m.update(marcas(x)); m["textos"] += 1; m["caracteres"] += len(x)
        info = dict(it["info"])
        if it["trocar"]:
            info["palavras_A"], info["palavras_B"] = info["palavras_B"], info["palavras_A"]
        g = {"conjunto": it["conjunto"], "tipo": it["tipo"], "A": ROTULO.get(cA, cA), "B": ROTULO.get(cB, cB),
             "prompt_id": it["pid"], "semente": it["s"], "lote": nl, "linha": pos, **info,
             "meta_A": T[(cA, it["pid"], it["s"])][1] if (cA, it["pid"], it["s"]) in T else {"fonte": "loop sintético"},
             "meta_B": T[(cB, it["pid"], it["s"])][1] if (cB, it["pid"], it["s"]) in T else {"fonte": "loop sintético"}}
        if it["tipo"] == "controle":
            g["esperado"] = it["esperado"]
            if "origem_identico" in it: g["origem_identico"] = it["origem_identico"]
        gab[it["id"]] = g

with open(OUT / "textos.jsonl", "w", encoding="utf-8") as f:
    for l in linhas:
        f.write(json.dumps(l, ensure_ascii=False) + "\n")

proib = ("@", "=", "quebra", "<|", "espaco_duplo", "espaco_antes_pontuacao")
resumo = {
    "n_itens": len(linhas), "n_experimentais": sum(g["tipo"] == "experimental" for g in gab.values()),
    "n_controles": sum(g["tipo"] == "controle" for g in gab.values()),
    "por_conjunto": dict(Counter(g["conjunto"] for g in gab.values())),
    "empates_por_construcao (texto idêntico após limpeza; fora do conjunto experimental; contar como empate 0,5)":
        dict(Counter(r["conjunto"] for r in empates_por_construcao)),
    "empates_detalhe": [{"conjunto": r["conjunto"], "prompt_id": r["pid"], "semente": r["s"], "usado_como_controle": r in ident} for r in empates_por_construcao],
    "removidos_pelo_teto_260": [{"conjunto": r["conjunto"], "prompt_id": r["pid"], "semente": r["s"]} for r in removidos],
    "pares_desiguais_piso": dict(Counter(g["conjunto"] for g in gab.values() if g["regra_corte"] == "desigual_piso")),
    "pares_cortados_abaixo_de_96": dict(Counter(g["conjunto"] for g in gab.values() if min(g["palavras_A"], g["palavras_B"]) < PAL)),
    "posicao_A_por_conjunto": {c: dict(Counter(g["A"] for g in gab.values() if g["conjunto"] == c)) for c in set(g["conjunto"] for g in gab.values())},
    "lotes": {"n": n_lotes, "tamanhos": [len(L) for L in lotes], "regra": "textos.jsonl está em ordem de lote: blocos consecutivos (ver 'linha'/'lote'); nenhum lote repete prompt_id. Cada lote vai para um juiz/contexto separado."},
    "marcas_por_1000_caracteres_por_condicao": {c: {k: round(v / max(m['caracteres'], 1) * 1000, 3) for k, v in m.items() if k not in ('textos', 'caracteres')} for c, m in mc.items()},
    "guarda_formatacao_ok": all(mc[c][k] == 0 for c in mc for k in proib),
    "guarda_nota": "artefatos do WikiText (@-@, '= T =', quebras, espaço antes de pontuação) zerados em todas as condições; '@' e '=' residuais nos textos do CALM são conteúdo gerado pelo modelo (citações/markdown estilo Pile, ex.: [@pone...], {width=...}) e foram mantidos",
}
json.dump({"descricao": "Gabarito do julgamento cego da rodada 2. NÃO mostrar aos juízes.", "sal": SAL,
           "limpeza": f"montar_pares.detok -> espaço único -> {PAL} palavras; lados iguais se o menor tiver >= {PISO} palavras, senão cada lado até {PAL} (desvio registrado); prompt = últimas {PROMPT_PAL} palavras",
           "notas": ["CALM-M = braço 'oficial' do r2_D-centroide-medoide.json (idêntico ao oficial do D-penalidade-latente nas 32 gerações). O calm_m do r2_G-ancora-pythia.json coincide em só 8/32 (não determinismo) e não foi usado.",
                     "O mesmo texto (humano, oficial) aparece em vários pares do mesmo prompt: IC por prompt (cluster, n=16) além do Wilson.",
                     "Controles: CTRL-humano-loop (esperado: humano) e CTRL-identico (texto_A == texto_B; mede viés de posição)."],
           "resumo": resumo, "gabarito": gab},
          open(OUT / "_chave" / "gabarito.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps(resumo, indent=1, ensure_ascii=False)[:5000])
