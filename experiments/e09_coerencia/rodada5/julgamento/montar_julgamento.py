"""Monta o conjunto CEGO de julgamento da rodada 5 (W2).
Fontes: r5_D-busca-vs-pythia/lote (56) + lote_juiz3 (101) + 5 controles humano×loop extras da R4 (não usados no juiz3).
Mesma limpeza para todos; ids novos por hash; ordem embaralhada de forma determinística; A/B preservado dos lotes
(o lote_juiz3 PRECISA manter A/B e textos da R4 para a concordância)."""
import hashlib, json, re, random
B = "<RAIZ_LINUX>/experimentos/_laco"
D = B + "/rodada5/r5_D-busca-vs-pythia"
OUT = B + "/rodada5/julgamento"
SAL = "calm-r5-julgamento-20261207"
def h(*a): return hashlib.sha256("|".join(map(str, (SAL,) + a)).encode()).hexdigest()

CIT = [re.compile(r"\\?\[\[@[^\]]*\](?:,\s*\[@[^\]]*\])*\\?\]"),  # \[[@B7-...],[@B8-...]\]
       re.compile(r"\\?\[@[^\]]*\\?\]"),                         # [@ref] solto
       re.compile(r"\\?\[?\[@[^\]\s]*"),                   # citação truncada no fim
       re.compile(r"\\\[|\\\]")]
def limpar(t):
    s = t
    for r in CIT: s = r.sub("", s)
    if s != t:  # só arruma pontuação deixada pela remoção de citação (artefatos do próprio modelo ficam)
        s = re.sub(r"\s+([,.;:)])", r"\1", s)
        s = re.sub(r",(\s*,)+", ",", s)
    s = re.sub(r"\s{2,}", " ", s).strip()
    return s
def prompt40(p): w = limpar(p).split(); return " ".join(w[-40:])

itens = []  # (registro_publico, chave)
def add(fonte, t, g, extra=None):
    alt = []
    pub = {"prompt": prompt40(t["prompt"])}
    for f in ("texto_A", "texto_B"):
        pub[f] = limpar(t[f])
        if pub[f] != t[f]: alt.append(f)
    if pub["prompt"] != t["prompt"]: alt.append("prompt")
    k = dict(g); k.update({"fonte_lote": fonte, "id_origem": t["id"], "limpeza_alterou": alt})
    k["juiz"] = "juiz3_outro_modelo" if fonte == "lote_juiz3" else "juizes_1e2"
    if extra: k.update(extra)
    itens.append((pub, k))

for fonte in ("lote", "lote_juiz3"):
    gab = json.load(open(f"{D}/{fonte}/_chave/gabarito.json"))["gabarito"]
    for l in open(f"{D}/{fonte}/textos.jsonl"):
        t = json.loads(l); add(fonte, t, gab[t["id"]])

# controles extras: humano×loop da R4 não reaproveitados no juiz3, preferindo humano em B (corrige 3/3 humano em A do lote)
r4g = json.load(open(B + "/rodada4/julgamento/_chave/gabarito.json"))["gabarito"]
r4t = {json.loads(l)["id"]: json.loads(l) for l in open(B + "/rodada4/julgamento/textos.jsonl")}
usados = {v.get("id_r4") for v in json.load(open(f"{D}/lote_juiz3/_chave/gabarito.json"))["gabarito"].values()}
cand = sorted([k for k, v in r4g.items() if isinstance(v, dict) and v.get("conjunto") == "CTRL-humano-loop-N"
               and k not in usados and k in r4t], key=lambda k: h("ctrl", k))
prompts_vistos, extra = set(), []
for k in sorted(cand, key=lambda k: (r4g[k]["B"] != "humano", h("ctrl", k))):
    if r4t[k]["texto_A"] in prompts_vistos or len(extra) >= 5: continue
    prompts_vistos.add(r4t[k]["texto_A"]); extra.append(k)
for k in extra:
    v = dict(r4g[k]); v["conjunto"] = "CTRL-humano-loop-R4extra"; v["tipo"] = "controle"; v["esperado"] = "humano"
    add("rodada4_extra", r4t[k], {kk: v[kk] for kk in ("conjunto", "tipo", "A", "B", "esperado")}, {"id_r4": k})

random.Random(SAL).shuffle(itens)
pub_out, chave = [], {}
for i, (pub, k) in enumerate(itens):
    nid = "r5x" + h("id", k["fonte_lote"], k["id_origem"])[:10]
    assert nid not in chave
    pub_out.append({"id": nid, **pub}); k["ordem"] = i; chave[nid] = k
assert len(pub_out) <= 260
for p in pub_out:
    assert set(p) == {"id", "prompt", "texto_A", "texto_B"} and all(p.values())
with open(OUT + "/textos.jsonl", "w") as f:
    for p in pub_out: f.write(json.dumps(p, ensure_ascii=False) + "\n")
import collections
res = {"itens": len(pub_out), "por_conjunto": collections.Counter(k["conjunto"] for k in chave.values()),
       "por_juiz": collections.Counter(k["juiz"] for k in chave.values()),
       "controles": sum(k["tipo"] == "controle" for k in chave.values()),
       "limpeza_alterou_itens": sum(bool(k["limpeza_alterou"]) for k in chave.values())}
json.dump({"descricao": "Gabarito do julgamento cego R5 (W2). NÃO mostrar aos juízes.", "sal": SAL,
           "fontes": [D + "/lote", D + "/lote_juiz3", B + "/rodada4/julgamento (controles extras)"],
           "formato": "escolha forçada pareada; resposta A|B|empate + coerencia_A/coerencia_B 1-5 + loop",
           "instrucoes_juiz": D + "/lote/INSTRUCOES_JUIZ.md",
           "nota_juiz3": "itens com juiz=juiz3_outro_modelo devem ser julgados por modelo Claude DIFERENTE do da R4 (registrar em notas_juiz3.json); os demais por 2 juízes",
           "limpeza": "remoção de marcação de citação do Pile (\\[[@...]\\], [@...]), espaço antes de pontuação, espaços duplicados; prompt = últimas 40 palavras",
           "resumo": res, "gabarito": chave}, open(OUT + "/_chave/gabarito.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps(res, indent=1, ensure_ascii=False))
