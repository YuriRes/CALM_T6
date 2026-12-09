"""Conjunto cego para a geração da leitura v7L sobre o h do CALM-XL ou L (complemento 6 do Adendo 9).
Pares: X1 leitura(XL|L) × leitura(M, v7L); X2 leitura(XL|L) × pythia_T1. Controles: 12 idênticos, 8 pythia × oficial(M).
Uso: python3 montar_juiz_escala.py xl|l"""
import hashlib, json, random, sys
from pathlib import Path
R = Path("<RAIZ_LINUX>/experimentos")
m = sys.argv[1]
def carregar(arq, renomear):
    d = json.load(open(R / "_spark/calm-fila" / arq)); out = {}
    for c in d["cego"]:
        b = d["_chave"][c["codigo"]]
        if b in renomear: out[(renomear[b], c["prompt_id"])] = c
    return out
txt = {}
txt.update(carregar(f"dec_geracao_v7L_{m}.json", {"calm_leitura7_T1": f"{m}_leitura7_T1"}))
txt.update(carregar("dec_geracao_v7L.json", {"calm_leitura7_T1": "m_leitura7_T1"}))
txt.update(carregar("dec_geracao_v3.json", {"pythia_T1": "pythia_T1", "calm_oficial_T1": "calm_oficial_T1"}))
alvo = f"{m}_leitura7_T1"
pids = sorted({p for (b, p) in txt if b == alvo}); assert len(pids) == 64
for p in pids: assert txt[(alvo, p)]["prompt_texto"] == txt[("pythia_T1", p)]["prompt_texto"] == txt[("m_leitura7_T1", p)]["prompt_texto"], p
itens = []
for j, y in (("X1", "m_leitura7_T1"), ("X2", "pythia_T1")):
    for pid in pids:
        cx, cy = txt[(alvo, pid)], txt[(y, pid)]
        troca = int(hashlib.sha256(f"esc-{m}-{j}-{pid}".encode()).hexdigest(), 16) % 2
        a, b = (cy, cx) if troca else (cx, cy)
        itens.append({"prompt": cx["prompt_texto"], "texto_A": a["texto"], "texto_B": b["texto"],
                      "_c": {"par": j, "prompt_id": pid, "A": y if troca else alvo, "B": alvo if troca else y}})
rng = random.Random(11 if m == "xl" else 12)
for pid in rng.sample(pids, 12):
    b = rng.choice([alvo, "pythia_T1", "m_leitura7_T1"]); c = txt[(b, pid)]
    itens.append({"prompt": c["prompt_texto"], "texto_A": c["texto"], "texto_B": c["texto"], "_c": {"par": "CTRL_identico", "prompt_id": pid, "A": b, "B": b}})
for i, pid in enumerate(rng.sample(pids, 8)):
    x, y = ("pythia_T1", "calm_oficial_T1") if i % 2 else ("calm_oficial_T1", "pythia_T1")
    itens.append({"prompt": txt[(x, pid)]["prompt_texto"], "texto_A": txt[(x, pid)]["texto"], "texto_B": txt[(y, pid)]["texto"],
                  "_c": {"par": "CTRL_pythia_x_oficial", "prompt_id": pid, "A": x, "B": y}})
rng.shuffle(itens)
D = R / "_laco/decisivo" / f"julgamento_v7L_{m}"; (D / "_chave").mkdir(parents=True, exist_ok=True)
chave = {}
with open(D / "textos.jsonl", "w") as f:
    for i, it in enumerate(itens):
        iid = f"q{i:03d}"; chave[iid] = it.pop("_c"); f.write(json.dumps({"id": iid, **it}, ensure_ascii=False) + "\n")
json.dump(chave, open(D / "_chave/gabarito.json", "w"), indent=1)
print(len(itens), "itens em", D)
