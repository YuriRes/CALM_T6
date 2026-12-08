"""Monta o conjunto cego de pares J1-J3 (PLANO §2.6) a partir de dec_geracao_v3.json. Exploratório (Adendo 9a)."""
import hashlib, json, random
from pathlib import Path
R = Path("<RAIZ_LINUX>/experimentos")
d = json.load(open(R / "_spark/calm-fila/dec_geracao_v3.json"))
inv = {v: k for k, v in d["_chave"].items()}
txt = {(c["codigo"], c["prompt_id"]): c for c in d["cego"]}
PARES = {"J1": ("calm_leitura_T1", "calm_oficial_T1"), "J2": ("calm_leitura_T1", "pythia_leitura_T1"),
         "J3": ("pythia_leitura_T1", "pythia_T1")}
itens, chave = [], {}
for j, (x, y) in PARES.items():
    for pid in sorted({c["prompt_id"] for c in d["cego"]}):
        cx, cy = txt[(inv[x], pid)], txt[(inv[y], pid)]
        troca = int(hashlib.sha256(f"{j}-{pid}".encode()).hexdigest(), 16) % 2
        a, b = (cy, cx) if troca else (cx, cy)
        itens.append({"prompt": cx["prompt_texto"], "texto_A": a["texto"], "texto_B": b["texto"],
                      "_c": {"par": j, "prompt_id": pid, "A": y if troca else x, "B": x if troca else y}})
# controles: 12 pares idênticos (resposta esperada: empate) e 8 pares pythia_T1 x calm_oficial_T1 (esperado: pythia)
rng = random.Random(0)
pids = sorted({c["prompt_id"] for c in d["cego"]})
for pid in rng.sample(pids, 12):
    b = rng.choice(["calm_leitura_T1", "pythia_T1", "calm_oficial_T1"]); c = txt[(inv[b], pid)]
    itens.append({"prompt": c["prompt_texto"], "texto_A": c["texto"], "texto_B": c["texto"],
                  "_c": {"par": "CTRL_identico", "prompt_id": pid, "A": b, "B": b}})
for i, pid in enumerate(rng.sample(pids, 8)):
    x, y = ("pythia_T1", "calm_oficial_T1") if i % 2 else ("calm_oficial_T1", "pythia_T1")
    itens.append({"prompt": txt[(inv[x], pid)]["prompt_texto"], "texto_A": txt[(inv[x], pid)]["texto"],
                  "texto_B": txt[(inv[y], pid)]["texto"], "_c": {"par": "CTRL_pythia_x_oficial", "prompt_id": pid, "A": x, "B": y}})
rng.shuffle(itens)
D = R / "_laco/decisivo/julgamento_v3"; (D / "_chave").mkdir(parents=True, exist_ok=True)
with open(D / "textos.jsonl", "w") as f:
    for i, it in enumerate(itens):
        iid = f"q{i:03d}"; chave[iid] = it.pop("_c")
        f.write(json.dumps({"id": iid, **it}, ensure_ascii=False) + "\n")
json.dump(chave, open(D / "_chave/gabarito.json", "w"), indent=1)
print(len(itens), "itens em", D)
