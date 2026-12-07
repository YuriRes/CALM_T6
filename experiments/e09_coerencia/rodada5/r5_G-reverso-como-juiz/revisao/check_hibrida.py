"""Revisor G2: reproduz a híbrida corrigida (unidade juiz,par e item-maioria) só com o cache GPT-2 da R4 (sem GPU)."""
import hashlib, json, sys
from pathlib import Path
from collections import defaultdict
import numpy as np
AQUI = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(AQUI))
from rodar import FONTES, carregar_notas, TOL_REP
from confund import rep4
cache = json.load(open(AQUI / "_cache_gpt2_r4.json"))
def g(p, t):
    k = hashlib.sha256((p + "\x00" + t).encode()).hexdigest(); return cache.get(k)
itens, obs, falta = {}, [], 0
for rod, p in FONTES.items():
    gab = json.load(open(p / "_chave/gabarito.json"))["gabarito"]
    notas = carregar_notas(p / "notas_juizes.json")
    if rod == "R3": notas = [n for n in notas if len(n[1]) > 50]
    for l in open(p / "textos.jsonl", encoding="utf-8"):
        x = json.loads(l); iid = x["id"]; c = gab[iid]["conjunto"]
        if c.endswith("CTRL-identico") or c.endswith("CTRL-identico-N"): continue
        a, b = g(x["prompt"], x["texto_A"]), g(x["prompt"], x["texto_B"])
        if a is None or b is None: falta += 1; continue
        itens[(rod, iid)] = {"c": c, "db": a["bruta"] - b["bruta"], "dr": rep4(x["texto_A"]) - rep4(x["texto_B"])}
        for j, nj in notas:
            if iid in nj and nj[iid].get("escolha") in ("A", "B"): obs.append(((rod, iid), 1.0 if nj[iid]["escolha"] == "A" else 0.0))
ok = {k for k, v in itens.items() if np.isfinite(v["db"]) and np.isfinite(v["dr"])}
def hib(v): return float(v["dr"] < 0) if abs(v["dr"]) > TOL_REP else float(v["db"] < 0)
ac = [float(hib(itens[k]) == y) for k, y in obs if k in ok]
print("faltam no cache", falta, "itens", len(itens), "nao finitos", len(itens) - len(ok))
print("hibrida juiz_par", len(ac), round(np.mean(ac), 4))
pyt = ("H-P", "P-XL", "P-M", "P1puro")
ac2 = [float(hib(itens[k]) == y) for k, y in obs if k in ok and not any(s in itens[k]["c"] for s in pyt)]
print("hibrida juiz_par sem conjuntos com texto Pythia", len(ac2), round(np.mean(ac2), 4))
