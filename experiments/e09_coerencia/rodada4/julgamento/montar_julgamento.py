"""Monta o conjunto CEGO de julgamento da rodada 4 (<= 260 itens) a partir do lote
r4_G-juiz2-normalizado/lote (que já contém os pares D-* do r4_D-pares-e-voto).
Escolha forçada pareada; A/B já sorteados por hash no lote de origem (mantidos).
Saídas: julgamento/textos.jsonl (id, prompt, texto_A, texto_B) e julgamento/_chave/gabarito.json."""
import json, hashlib, re, os, collections, unicodedata
BASE = "<RAIZ_LINUX>/experimentos/_laco/rodada4"
SRC = f"{BASE}/r4_G-juiz2-normalizado/lote"
OUT = f"{BASE}/julgamento"
SAL = "calm-r4-julgamento-final-20261207"
MAX = 260

# Seleção (fixada antes de olhar resultados; não há resultados ainda)
INTEIROS = ["G-P1puro-XLT1-N", "G-P1puro-Pp09-N", "CTRL-humano-loop-N", "CTRL-identico-N",
            "D-pen05-of-rep", "D-XL-MG-x-rep",
            "CRU:G-P1puro-XLT1",   # par cru do NORM (diferença NORM - CRU pareada; juiz1-R3 x juiz R4)
            "CRU:XL-MG",           # D usa XL-MG de mesma semente junto com D-XL-MG-x-rep
            "CRU:G-P1puro-Pp09"]   # par cru da calibração
PARCIAIS = {"CRU:CTRL-humano-loop": 4, "CRU:CTRL-identico": 3}  # completa ~10% de controles
FORA = ["CRU:CTRL-nulo-MG-MD", "CRU:D-filtro-oficial", "CRU:G-nulo-XLs0s1"]

def h(s): return hashlib.sha256((SAL + s).encode()).hexdigest()

_CTRL = re.compile(r"[\u0000-\u0008\u000b-\u001f\u007f-\u009f​-‏  ﻿]")
def limpar(t):
    """Limpeza ÚNICA aplicada a todos os campos de todos os itens (só formato)."""
    t = unicodedata.normalize("NFC", t)
    t = _CTRL.sub("", t).replace(" ", " ").replace(" ", " ")
    t = t.replace("<unk>", " ")
    # restos partidos de @-@ / @,@ / @.@ (emenda do r4_G-juiz2-normalizado): viram o sinal sem espaços
    t = re.sub(r"\s*@-@\s*", "-", t); t = re.sub(r"\s*@,@\s*", ",", t); t = re.sub(r"\s*@\.@\s*", ".", t)
    t = re.sub(r"\s*@-\s*(?=\S)", "-", t); t = re.sub(r"(?<=\S)\s*-@\s*", "-", t)
    t = re.sub(r"[ \t\r\n]+", " ", t).strip()
    return t

g_all = json.load(open(f"{SRC}/_chave/gabarito.json"))
gab = g_all["gabarito"]
linhas = [json.loads(l) for l in open(f"{SRC}/textos.jsonl")]
por_conj = collections.defaultdict(list)
for x in linhas: por_conj[gab[x["id"]]["conjunto"]].append(x)
for c in INTEIROS + list(PARCIAIS) + FORA: assert c in por_conj, c
assert set(por_conj) == set(INTEIROS) | set(PARCIAIS) | set(FORA), set(por_conj)

sel = []
for c in INTEIROS: sel += por_conj[c]
for c, k in PARCIAIS.items(): sel += sorted(por_conj[c], key=lambda x: h(x["id"]))[:k]
assert len(sel) <= MAX, len(sel)

# ordem: por hash (embaralha conjuntos), sem a coluna "lote"
sel.sort(key=lambda x: h("ordem" + x["id"]))
os.makedirs(f"{OUT}/_chave", exist_ok=True)
mudados = collections.Counter(); itens_gab = {}
with open(f"{OUT}/textos.jsonl", "w") as f:
    for i, x in enumerate(sel):
        y = {"id": x["id"]}
        for k in ("prompt", "texto_A", "texto_B"):
            y[k] = limpar(x[k])
            if y[k] != x[k]: mudados[(gab[x["id"]]["conjunto"], k)] += 1
        f.write(json.dumps(y, ensure_ascii=False) + "\n")
        e = dict(gab[x["id"]]); e["lote_origem"] = e.pop("lote", None); e["ordem"] = i
        e["limpeza_alterou"] = [k for k in ("prompt", "texto_A", "texto_B") if y[k] != x[k]]
        itens_gab[x["id"]] = e

cont = collections.Counter(e["conjunto"] for e in itens_gab.values())
ctrl = sum(v for k, v in cont.items() if "CTRL" in k)
troc = collections.Counter((e["conjunto"], e.get("trocado_AB")) for e in itens_gab.values())
saida = {
    "descricao": "Gabarito do conjunto CEGO de julgamento final da rodada 4 (subconjunto <=260 do lote r4_G-juiz2-normalizado, que inclui os pares D-* do r4_D-pares-e-voto). NÃO mostrar aos juízes.",
    "sal": SAL, "fonte": SRC, "formato": "escolha forçada pareada (A/B/empate + coerencia_A/B 1-5); A/B sorteado por hash no lote de origem",
    "instrucoes_juiz": f"{SRC}/INSTRUCOES_JUIZ.md",
    "selecao": {"inteiros": INTEIROS, "parciais": PARCIAIS, "fora_por_teto_260": {c: len(por_conj[c]) for c in FORA}},
    "limpeza_unica": "NFC; remove caracteres de controle/largura zero e <unk>; nbsp->espaço; restos partidos de @-@/@,@/@.@ e '@-'/'-@' viram o sinal; colapsa espaços. Aplicada igualmente a prompt e textos de todos os itens.",
    "limpeza_alterou": {f"{c}|{k}": v for (c, k), v in mudados.items()},
    "resumo": {"itens": len(itens_gab), "controles": ctrl, "frac_controles": round(ctrl / len(itens_gab), 3),
               "por_conjunto": dict(sorted(cont.items())),
               "trocado_AB_por_conjunto": {f"{c}|{t}": v for (c, t), v in sorted(troc.items(), key=str)}},
    "notas_origem": g_all.get("notas"), "normalizacao_origem": g_all.get("normalizacao"),
    "gabarito": itens_gab,
}
json.dump(saida, open(f"{OUT}/_chave/gabarito.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps(saida["resumo"], ensure_ascii=False, indent=1)); print(saida["limpeza_alterou"])
