"""G-metrica-coerencia, previsão 3: Spearman(métrica, nota dos juízes Claude às cegas) com IC bootstrap.

Uso: CALM_T6/.venv/bin/python experimentos/_laco/rodada1/G-metrica-coerencia/analisar_juizes.py notas.json [notas2.json ...]
notas.json: lista [{"id": "t01", "nota": 7}, ...] ou dict {"t01": 7, ...}. Vários arquivos (vários juízes) → média por id.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

AQUI = Path(__file__).resolve().parent
B = 5000


def ler(arq):
    d = json.load(open(arq))
    if isinstance(d, dict):
        return {k: float(v) for k, v in d.items()}
    return {x["id"]: float(x["nota"]) for x in d}


def main():
    chave = json.load(open(AQUI / "_chave" / "juiz_chave.json"))["chave"]
    notas = [ler(a) for a in sys.argv[1:]]
    ids = sorted(set(chave) & set.intersection(*[set(n) for n in notas]))
    y = np.array([np.mean([n[i] for n in notas]) for i in ids])
    # todas orientadas para "maior = mais coerente"
    mets = {"S_nova": [-chave[i]["S"] for i in ids], "ppl_crua": [-math.log(chave[i]["ppl_crua"]) for i in ids],
            "ppl_novos": [-math.log(chave[i]["ppl_novos"]) for i in ids],
            "frac_copiada": [-chave[i]["frac_copiada"] for i in ids], "distinct2": [chave[i]["distinct2"] for i in ids]}
    mets = {k: np.array(v) for k, v in mets.items()}
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(ids), (B, len(ids)))
    res = {}
    boots = {}
    for k, x in mets.items():
        rho = spearmanr(x, y).statistic
        bs = np.array([spearmanr(x[j], y[j]).statistic for j in idx])
        boots[k] = bs
        res[k] = {"spearman": float(rho), "ic95": [float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))]}
    dif = boots["S_nova"] - boots["ppl_crua"]
    out = {"n_textos": len(ids), "n_juizes": len(notas), "spearman": res,
           "dif_S_nova_menos_ppl_crua": {"media": float(res["S_nova"]["spearman"] - res["ppl_crua"]["spearman"]),
                                          "ic95": [float(np.nanpercentile(dif, 2.5)), float(np.nanpercentile(dif, 97.5))]},
           "criterio_promocao": None}
    ic = out["dif_S_nova_menos_ppl_crua"]["ic95"]
    # guardas do PLANO (revisor G1): humano > loop >= 90% nos sintéticos e humano melhor que TODAS as configs CALM
    n0 = json.load(open(AQUI / "resultado_n0.json"))
    g_loop = n0["previsao1_sinteticos"]["loop"]["S"]["acuracia"] >= 0.9
    g_cfg = bool(n0["previsao2_todas_configs_piores_que_humano"]["S"])
    out["guardas"] = {"humano_vs_loop_ge_0.9": bool(g_loop), "humano_melhor_que_todas_configs": g_cfg,
                      "configs_nao_piores": n0["previsao2_configs_nao_piores_que_humano"]["S"]}
    out["criterio_spearman"] = bool(ic[0] > 0 and res["S_nova"]["spearman"] >= 0.5)
    out["criterio_promocao"] = bool(out["criterio_spearman"] and g_loop and g_cfg)
    if len(notas) > 1:
        a = np.array([[n[i] for i in ids] for n in notas])
        out["concordancia_entre_juizes_spearman_medio"] = float(np.mean(
            [spearmanr(a[p], a[q]).statistic for p in range(len(a)) for q in range(p + 1, len(a))]))
    (AQUI / "resultado_juizes.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
