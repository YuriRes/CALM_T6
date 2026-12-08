"""Análise do julgamento cego exploratório da v3 (Adendo 9a)."""
import json, math, random
from pathlib import Path
D = Path("<RAIZ_LINUX>/experimentos/_laco/decisivo/" + (__import__("sys").argv[1] if len(__import__("sys").argv) > 1 else "julgamento_v7"))
gab = json.load(open(D / "_chave/gabarito.json"))
ALVO = {"K1": "calm_leitura7_T1", "K2": "calm_leitura7_T1", "K3": "calm_leitura7_T1", "CTRL_pythia_x_oficial": "pythia_T1"}
def wilson(k, n, z=1.96):
    if n == 0: return (float("nan"),) * 2
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - m) / d, (c + m) / d)
res = {}; votos = {}
for arq in sorted(D.glob("notas_juiz*.json")):
    j = json.load(open(arq)); nome = arq.stem; res[nome] = {}
    porid = {x["id"]: x for x in j["julgamentos"]}
    assert len(porid) == len(gab), (nome, len(porid))
    for par in ("K1", "K2", "K3", "CTRL_pythia_x_oficial", "CTRL_identico"):
        ids = [i for i, g in gab.items() if g["par"] == par]
        v = e = 0; na, no = [], []
        for i in ids:
            g, x = gab[i], porid[i]; esc = x["escolha"].strip()
            if par == "CTRL_identico":
                e += esc.lower() == "empate"; continue
            lado = "A" if g["A"] == ALVO[par] else "B"
            na.append(x["nota_" + lado]); no.append(x["nota_" + ("B" if lado == "A" else "A")])
            if esc.lower() == "empate": e += 1; r = 0.5
            else: r = float(esc == lado); v += esc == lado
            votos.setdefault((par, g["prompt_id"]), {})[nome] = r
        if par == "CTRL_identico":
            res[nome][par] = {"empates": e, "n": len(ids)}; continue
        n = len(ids) - e; lo, hi = wilson(v, n)
        res[nome][par] = {"alvo": ALVO[par], "vitorias": v, "derrotas": n - v, "empates": e, "pref": round(v / n, 3) if n else None,
                          "wilson95": [round(lo, 3), round(hi, 3)], "nota_alvo": round(sum(na) / len(na), 2), "nota_outro": round(sum(no) / len(no), 2)}
juizes = sorted(res)
if len(juizes) == 2:
    rng = random.Random(0); conc = {}
    for par in ("K1", "K2", "K3"):
        ks = [k for k in votos if k[0] == par]
        ab = [(votos[k][juizes[0]], votos[k][juizes[1]]) for k in ks]
        conc[par] = {"concordancia": round(sum(a == b for a, b in ab) / len(ab), 3)}
        med = [(a + b) / 2 for a, b in ab]; bs = []
        for _ in range(5000):
            s = [med[rng.randrange(len(med))] for _ in med]; bs.append(sum(s) / len(s))
        bs.sort(); conc[par].update({"pref_media_2juizes": round(sum(med) / len(med), 3), "ic95_boot_prompt": [round(bs[125], 3), round(bs[4875], 3)]})
    res["dois_juizes"] = conc
json.dump(res, open(D / "analise.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps(res, indent=1, ensure_ascii=False))
