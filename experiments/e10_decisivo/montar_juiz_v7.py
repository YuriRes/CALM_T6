"""Conjunto cego de pares para a geração da v7 (Adendo 9, complemento 4). Braços novos de dec_geracao_v7.json;
calm_oficial_T1, pythia_T1 e calm_leitura_T1 (leitura v3) reaproveitados de dec_geracao_v3.json (mesmos prompts)."""
import hashlib, json, random, sys
from pathlib import Path
R = Path("<RAIZ_LINUX>/experimentos")
ARQ7 = sys.argv[1] if len(sys.argv) > 1 else "dec_geracao_v7.json"
DEST = sys.argv[2] if len(sys.argv) > 2 else "julgamento_v7"
d3 = json.load(open(R / "_spark/calm-fila/dec_geracao_v3.json")); d7 = json.load(open(R / "_spark/calm-fila" / ARQ7))
txt = {}
for d in (d3, d7):
    for c in d["cego"]:
        txt[(d["_chave"][c["codigo"]], c["prompt_id"])] = c
pids = sorted({c["prompt_id"] for c in d7["cego"]})
assert pids == sorted({c["prompt_id"] for c in d3["cego"]}) and len(pids) == 64
for p in pids:
    assert txt[("calm_leitura7_T1", p)]["prompt_texto"] == txt[("calm_oficial_T1", p)]["prompt_texto"], p
PARES = {"K1": ("calm_leitura7_T1", "calm_oficial_T1"), "K2": ("calm_leitura7_T1", "pythia_T1"),
         "K3": ("calm_leitura7_T1", "calm_leitura_T1")}
itens = []
for j, (x, y) in PARES.items():
    for pid in pids:
        cx, cy = txt[(x, pid)], txt[(y, pid)]
        troca = int(hashlib.sha256(f"v7-{j}-{pid}".encode()).hexdigest(), 16) % 2
        a, b = (cy, cx) if troca else (cx, cy)
        itens.append({"prompt": cx["prompt_texto"], "texto_A": a["texto"], "texto_B": b["texto"],
                      "_c": {"par": j, "prompt_id": pid, "A": y if troca else x, "B": x if troca else y}})
rng = random.Random(7)
for pid in rng.sample(pids, 12):
    b = rng.choice(["calm_leitura7_T1", "pythia_T1", "calm_oficial_T1"]); c = txt[(b, pid)]
    itens.append({"prompt": c["prompt_texto"], "texto_A": c["texto"], "texto_B": c["texto"],
                  "_c": {"par": "CTRL_identico", "prompt_id": pid, "A": b, "B": b}})
for i, pid in enumerate(rng.sample(pids, 8)):
    x, y = ("pythia_T1", "calm_oficial_T1") if i % 2 else ("calm_oficial_T1", "pythia_T1")
    itens.append({"prompt": txt[(x, pid)]["prompt_texto"], "texto_A": txt[(x, pid)]["texto"], "texto_B": txt[(y, pid)]["texto"],
                  "_c": {"par": "CTRL_pythia_x_oficial", "prompt_id": pid, "A": x, "B": y}})
rng.shuffle(itens)
D = R / "_laco/decisivo" / DEST; (D / "_chave").mkdir(parents=True, exist_ok=True)
chave = {}
with open(D / "textos.jsonl", "w") as f:
    for i, it in enumerate(itens):
        iid = f"q{i:03d}"; chave[iid] = it.pop("_c")
        f.write(json.dumps({"id": iid, **it}, ensure_ascii=False) + "\n")
json.dump(chave, open(D / "_chave/gabarito.json", "w"), indent=1)
print(len(itens), "itens em", D)
