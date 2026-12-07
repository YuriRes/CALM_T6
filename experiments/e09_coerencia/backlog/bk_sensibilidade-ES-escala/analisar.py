"""bk_sensibilidade-ES-escala — análise conjunta M/L/XL (N0, CPU; depois do bin/trazer.sh).

Lê os JSONs por modelo (mesmas posições: doc, j), recalcula a razão de custo por ponto de acc_tok com o MESMO
bootstrap por documento para os três modelos (réplicas pareadas) e dá a razão XL/M e L/M dessa razão.
Uso: python analisar.py --entradas m.json l.json xl.json --saida analise.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rodar import BRACOS, DISTORCOES, NOMES, Boot  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--entradas", nargs="+", required=True)
    ap.add_argument("--saida", required=True)
    ap.add_argument("--n-bootstrap", type=int, default=5000)
    a = ap.parse_args()
    dados = {}
    for f in a.entradas:
        d = json.load(open(f))
        pp = d["por_posicao"]
        dados[d["resumo"]["modelo"]] = {"chave": list(zip(pp["doc"], pp["j"])),
                                        "met": {b: {k: np.asarray(pp[b][k]) for k in NOMES} for b in BRACOS}}
    mods = list(dados)
    ref = dados[mods[0]]["chave"]
    for m in mods[1:]:
        assert dados[m]["chave"] == ref, f"posições diferentes entre {mods[0]} e {m}"
    docs = np.asarray([c[0] for c in ref])
    bt = Boot(docs, a.n_bootstrap)          # mesmas réplicas para todos os modelos
    out = {"modelos": mods, "posicoes": len(ref), "documentos": int(len(set(docs.tolist()))), "por_modelo": {}, "escala": {}}
    reps = {}
    for m in mods:
        met = dados[m]["met"]
        out["por_modelo"][m] = {}
        for b in DISTORCOES:
            r = bt.razao(met, b, "es")
            out["por_modelo"][m][b] = r
            _, rm = bt.custo(met, b)
            _, rp = bt.custo(met, "perm_total")
            reps[(m, b)] = rm / rp
            reps[(m, b, "inv")] = rp / rm
        out["por_modelo"][m]["delta_rel_acc_tok_perm"] = bt.rel(met["perm_total"]["acc_tok"], met["original"]["acc_tok"])
        out["por_modelo"][m]["delta_rel_es_perm"] = bt.rel(met["perm_total"]["es"], met["original"]["es"])
    base = "m" if "m" in mods else mods[0]
    for m in mods:
        if m == base:
            continue
        for b in DISTORCOES:
            pt = out["por_modelo"][m][b]["valor"] / out["por_modelo"][base][b]["valor"]
            rr = reps[(m, b)] / reps[(base, b)]
            out["escala"][f"{m}_sobre_{base}_{b}"] = {"valor": float(pt), "ic95": Boot.ic(rr)}
            # [revisor] mesma leitura na inversa (estável se ΔES_perm ≈ 0): ι_m/ι_base; [0,5; 2] ↔ mesma ordem de grandeza
            pi = out["por_modelo"][m][b]["inversa"]["valor"] / out["por_modelo"][base][b]["inversa"]["valor"]
            ri = reps[(m, b, "inv")] / reps[(base, b, "inv")]
            out["escala"][f"{m}_sobre_{base}_{b}_inversa"] = {"valor": float(pi), "ic95": Boot.ic(ri)}
    json.dump(out, open(a.saida, "w"), indent=1, ensure_ascii=False)
    for m in mods:
        print(m, {b: (round(out["por_modelo"][m][b]["valor"], 2), [round(x, 2) for x in out["por_modelo"][m][b]["ic95"]])
                  for b in DISTORCOES})
    print(json.dumps(out["escala"], indent=1))


if __name__ == "__main__":
    main()
