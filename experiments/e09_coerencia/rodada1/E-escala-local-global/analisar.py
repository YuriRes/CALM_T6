"""E-escala-local-global (N0): fonte e início dos loops por modelo no E8 (M/L/XL). Ver PLANO.md.

Uso (Linux): CALM_T6/.venv/bin/python experimentos/_laco/rodada1/E-escala-local-global/analisar.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

AQUI = Path(__file__).resolve().parent
EXP = AQUI.parents[2]
sys.path.insert(0, str(AQUI))
sys.path.insert(0, str(EXP / "CALM_T6" / "src"))
from lacos import analisar_sequencia  # noqa: E402
from calm_t6.registro import metadados, salvar_json  # noqa: E402
from calm_t6.upstream import carregar_tokenizer  # noqa: E402

ARQ = {"M": EXP / "CALM_T6/results/e08_n_extremo/geracao_m.json",
       "L": EXP / "_spark/calm-fila/e8_l_fp32.json",
       "XL": EXP / "_spark/calm-fila/e8_xl_fp32.json"}
TAM = {"M": 1, "L": 2, "XL": 3}
B = 5000
rng = np.random.default_rng(0)


def boot_media(x, n=B):
    x = np.asarray(x, float)
    if len(x) == 0:
        return [None, None]
    m = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def main():
    tok = carregar_tokenizer("m")
    linhas = []
    for mod, arq in ARQ.items():
        d = json.load(open(arq))
        cache = {}
        for g in d["geracoes"]:
            p = g["prompt_efetivo"]
            if p not in cache:
                cache[p] = tok(p, add_special_tokens=False)["input_ids"]
            c = tok(g["texto"], add_special_tokens=False)["input_ids"]
            r = analisar_sequencia(cache[p], c)
            linhas.append({"modelo": mod, "regra": g["regra"], "prompt": p[:40], "semente": g["semente"],
                           "continuacao": g["continuacao"], **r})
    regras = list(dict.fromkeys(l["regra"] for l in linhas))
    prompts = list(dict.fromkeys(l["prompt"] for l in linhas))

    def resumo(sel, defin):
        """defin: 'principal' | 'estrita'."""
        out = {}
        for mod in ARQ:
            ls = [l for l in sel if l["modelo"] == mod]
            lp = [l for l in ls if l["loop"] and (defin == "principal" or l["estrita"])]
            ini = [l["inicio"] for l in lp]
            fp = [l["fonte_prompt"] for l in lp]
            out[mod] = {"geracoes": len(ls), "loops": len(lp), "frac_loops": len(lp) / max(len(ls), 1),
                        "inicio_mediano": float(np.median(ini)) if ini else None,
                        "frac_fonte_prompt": float(np.mean(fp)) if fp else None,
                        "frac_fonte_prompt_ic95": boot_media(fp),
                        "frac_fonte_prompt_primeiro": float(np.mean([l["fonte_prompt_primeiro"] for l in lp])) if lp else None,
                        "frac_4gramas_do_prompt_media": float(np.mean([l["frac_fonte_prompt"] for l in lp])) if lp else None,
                        "frac_copiada_media": float(np.mean([l["frac_copiada"] for l in ls])),
                        "frouxa_loops": sum(l["frouxa"] for l in ls),
                        "frouxa_inicio_mediano": float(np.median([l["frouxa_inicio"] for l in ls if l["frouxa"]]))
                        if any(l["frouxa"] for l in ls) else None}
        # pareado XL - M por célula (prompt, semente, regra): fração de loops com fonte no prompt (entre loops)
        # e fração de gerações com loop-de-prompt (definida mesmo sem loop)
        def celula(mod, pr, se, rg, alvo):
            ls = [l for l in sel if l["modelo"] == mod and l["prompt"] == pr and l["semente"] == se and l["regra"] == rg]
            lp = [l for l in ls if l["loop"] and (defin == "principal" or l["estrita"])]
            if alvo == "entre_loops":
                return np.mean([l["fonte_prompt"] for l in lp]) if lp else np.nan
            return np.mean([bool(l["loop"] and (defin == "principal" or l["estrita"]) and l["fonte_prompt"]) for l in ls])
        rg_sel = list(dict.fromkeys(l["regra"] for l in sel))
        pareado = {}
        for alvo in ("entre_loops", "por_geracao"):
            difs = []   # (prompt, dif)
            for pr in prompts:
                for se in (0, 1):
                    for rg in rg_sel:
                        a, b = celula("XL", pr, se, rg, alvo), celula("M", pr, se, rg, alvo)
                        if not (np.isnan(a) or np.isnan(b)):
                            difs.append((pr, a - b))
            dv = np.array([x[1] for x in difs])
            por_prompt = {pr: [x[1] for x in difs if x[0] == pr] for pr in prompts}
            pp = np.array([np.mean(v) for v in por_prompt.values() if v])
            bp = pp[rng.integers(0, len(pp), (B, len(pp)))].mean(1) if len(pp) else np.array([np.nan])
            pareado[alvo] = {"celulas": len(dv), "dif_media_XL_menos_M": float(dv.mean()) if len(dv) else None,
                             "ic95_bootstrap_celulas": boot_media(dv),
                             "dif_por_prompt": {k[:30]: float(np.mean(v)) if v else None for k, v in por_prompt.items()},
                             "ic95_bootstrap_prompts": [float(np.nanpercentile(bp, 2.5)), float(np.nanpercentile(bp, 97.5))]}
        out["pareado_XL_menos_M"] = pareado
        # início vs tamanho a regra fixa
        rhos, xs, ys = [], [], []
        for rg in rg_sel:
            lp = [l for l in sel if l["regra"] == rg and l["loop"] and (defin == "principal" or l["estrita"])]
            if len({l["modelo"] for l in lp}) >= 2 and len(lp) >= 6:
                r = spearmanr([TAM[l["modelo"]] for l in lp], [l["inicio"] for l in lp]).statistic
                if not np.isnan(r):
                    rhos.append((rg, float(r), len(lp)))
            if lp:
                med = np.median([l["inicio"] for l in lp])
                xs += [TAM[l["modelo"]] for l in lp]; ys += [l["inicio"] - med for l in lp]
        out["spearman_inicio_tamanho"] = {"por_regra": rhos,
                                          "media_por_regra": float(np.mean([r[1] for r in rhos])) if rhos else None,
                                          "centrado_por_regra": float(spearmanr(xs, ys).statistic) if len(xs) > 5 else None,
                                          "n_loops": len(xs)}
        # mesma conta com a definição frouxa (a usada nos números que motivaram a hipótese)
        rf, xf, yf = [], [], []
        for rg in rg_sel:
            lf = [l for l in sel if l["regra"] == rg and l["frouxa"]]
            if len({l["modelo"] for l in lf}) >= 2 and len(lf) >= 6:
                r = spearmanr([TAM[l["modelo"]] for l in lf], [l["frouxa_inicio"] for l in lf]).statistic
                if not np.isnan(r):
                    rf.append((rg, float(r), len(lf)))
            if lf:
                med = np.median([l["frouxa_inicio"] for l in lf])
                xf += [TAM[l["modelo"]] for l in lf]; yf += [l["frouxa_inicio"] - med for l in lf]
        out["spearman_inicio_tamanho_frouxa"] = {"por_regra": rf,
                                                 "media_por_regra": float(np.mean([r[1] for r in rf])) if rf else None,
                                                 "centrado_por_regra": float(spearmanr(xf, yf).statistic) if len(xf) > 5 else None,
                                                 "n_loops": len(xf)}
        return out

    res = {}
    for nome, sel in (("todas_regras", linhas), ("sem_T1_4", [l for l in linhas if l["regra"] != "T=1/4 N=20000"]),
                      ("so_T1_2", [l for l in linhas if l["regra"].startswith("T=1/2")])):
        res[nome] = {d: resumo(sel, d) for d in ("principal", "estrita")}
    por_regra = {}
    for rg in regras:
        por_regra[rg] = {}
        for mod in ARQ:
            ls = [l for l in linhas if l["modelo"] == mod and l["regra"] == rg]
            lp = [l for l in ls if l["loop"]]
            por_regra[rg][mod] = {"loops": len(lp), "estritos": sum(l["estrita"] for l in ls),
                                  "frouxa": sum(l["frouxa"] for l in ls),
                                  "inicio_mediano": float(np.median([l["inicio"] for l in lp])) if lp else None,
                                  "fonte_prompt": int(sum(l["fonte_prompt"] for l in lp))}
    saida = {"meta": metadados("r1 E-escala-local-global (N0): fonte e início dos loops por modelo no E8",
                               entradas={k: str(v.relative_to(EXP)) for k, v in ARQ.items()},
                               tokenizador="CALM-M (re-tokenização do texto; o E8 não gravou ids)"),
             "config": {"run_minimo_copiado": 8, "bootstrap": B, "semente_bootstrap": 0},
             "resultado": res, "por_regra": por_regra, "por_geracao": linhas}
    salvar_json(AQUI / "resultado_n0.json", saida)
    for nome in res:
        for d in res[nome]:
            r = res[nome][d]
            print(f"== {nome} / {d}")
            for mod in ARQ:
                print(" ", mod, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r[mod].items()
                                 if k in ("loops", "inicio_mediano", "frac_fonte_prompt", "frac_fonte_prompt_ic95", "frouxa_loops")})
            print("  pareado", json.dumps(r["pareado_XL_menos_M"]["entre_loops"], ensure_ascii=False)[:400])
            print("  pareado/geracao", r["pareado_XL_menos_M"]["por_geracao"]["dif_media_XL_menos_M"], r["pareado_XL_menos_M"]["por_geracao"]["ic95_bootstrap_prompts"])
            print("  spearman", r["spearman_inicio_tamanho"]["media_por_regra"], r["spearman_inicio_tamanho"]["centrado_por_regra"])


if __name__ == "__main__":
    main()
