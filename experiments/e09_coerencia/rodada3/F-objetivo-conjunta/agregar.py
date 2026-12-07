"""Agrega os braços do brinquedo do G3 contra o controle ES puro (mesmas sementes e contextos).
Diferença pareada braço − controle, média de sementes × contextos; IC95% por bootstrap de contextos (mesmos contextos em
todas as sementes) e, secundário, de unidades semente×contexto. Veredito pelas regras do PLANO.md de cada item.
Uso: python agregar.py --item objetivo|receita [--saida resultado_n0.json]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
OBJ = AQUI.parent / "F-objetivo-conjunta"
REC = AQUI.parent / "F-receita-posto-brinquedo"
METR = ["frac_moldes", "tv_conjunta", "nll_gerador", "distintos", "es_val", "acc_tok", "tv_marginal", "dist_sigma_mediana"]
NB = 5000


def carregar(dir_, braco, sementes):
    out = {}
    for s in sementes:
        f = dir_ / f"{braco}_s{s}.json"
        if f.exists():
            out[s] = json.load(open(f))
    return out


def matriz(d, m):
    """(S, C) da métrica m."""
    return np.array([[l[m] for l in d[s]["por_contexto"]] for s in sorted(d)])


def boot(A, Bm, est, nb=NB, semente=0):
    """A, B: (S, C) pareados. est(A, B) -> escalar. Bootstrap de contextos e de unidades semente×contexto."""
    rng = np.random.default_rng(semente)
    S, C = A.shape
    bc, bu = [], []
    for _ in range(nb):
        i = rng.integers(0, C, C)
        bc.append(est(A[:, i], Bm[:, i]))
        u = rng.integers(0, S * C, S * C)
        bu.append(est(A.reshape(-1)[u][None], Bm.reshape(-1)[u][None]))
    return [float(np.percentile(bc, 2.5)), float(np.percentile(bc, 97.5))], [float(np.percentile(bu, 2.5)), float(np.percentile(bu, 97.5))]


def comparar(arm, ctrl):
    ss = sorted(set(arm) & set(ctrl))
    arm = {s: arm[s] for s in ss}
    ctrl = {s: ctrl[s] for s in ss}
    r = {"sementes": ss}
    for m in METR:
        A, Bm = matriz(arm, m), matriz(ctrl, m)
        dif = lambda a, b: float((a - b).mean())
        ic_c, ic_u = boot(A, Bm, dif, nb=NB if m in ("frac_moldes", "tv_conjunta", "es_val") else 1000)
        r[m] = {"braco": float(A.mean()), "controle": float(Bm.mean()), "dif": dif(A, Bm), "ic95_ctx": ic_c, "ic95_sem_ctx": ic_u,
                "por_semente_braco": [float(x) for x in A.mean(1)], "por_semente_controle": [float(x) for x in Bm.mean(1)]}
    # razões
    A, Bm = matriz(arm, "es_val"), matriz(ctrl, "es_val")
    piora = lambda a, b: float((b.mean() - a.mean()) / abs(b.mean()))              # ES de validação: maior é melhor
    r["piora_rel_es"] = {"valor": piora(A, Bm), "ic95_ctx": boot(A, Bm, piora, nb=2000)[0]}
    A, Bm = matriz(arm, "distintos"), matriz(ctrl, "distintos")
    r["razao_distintos"] = float(A.mean() / Bm.mean())
    A, Bm = matriz(arm, "dist_sigma_mediana"), matriz(ctrl, "dist_sigma_mediana")
    r["razao_dist_sigma"] = {"valor": float(A.mean() / Bm.mean()),
                             "ic95_ctx": boot(A, Bm, lambda a, b: float(a.mean() / b.mean()), nb=2000)[0]}
    r["extra"] = {str(s): arm[s].get("extra", {}) for s in ss}
    r["segundos"] = {str(s): arm[s]["meta"].get("segundos_total") for s in ss}
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--item", choices=["objetivo", "receita"], required=True)
    ap.add_argument("--sementes", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--dir-controle", default=str(OBJ / "_bracos"))
    ap.add_argument("--dir-bracos", default=None)
    ap.add_argument("--saida", default=None)
    a = ap.parse_args()
    dctl = Path(a.dir_controle)
    if a.item == "objetivo":
        bracos, dbr = ["es_b0.5", "es_b0.25", "es_vs", "es_lse", "ar"], Path(a.dir_bracos or OBJ / "_bracos")
    else:
        bracos, dbr = ["alvo_mu", "nx32", "passos16k", "ruido4", "ruido8", "ruido16"], Path(a.dir_bracos or REC / "_bracos")
    ctrl = carregar(dctl, "es", a.sementes)
    if not ctrl:
        sys.exit("controle ausente")
    s0 = next(iter(ctrl.values()))
    ref = s0["referencia_gerador"]
    resumo_ctrl = {m: float(matriz(ctrl, m).mean()) for m in METR}
    out = {"item": a.item, "controle": {"braco": "es", "sementes": sorted(ctrl), "medias": resumo_ctrl,
                                        "por_semente_frac_moldes": [float(x) for x in matriz(ctrl, "frac_moldes").mean(1)]},
           "gerador_verdadeiro_2000": {k: float(np.mean([r[k] for r in ref])) for k in ("frac_moldes", "tv_conjunta", "nll_gerador", "distintos")},
           "bracos": {}}
    for b in bracos:
        d = carregar(dbr, b, a.sementes)
        if not d:
            out["bracos"][b] = "ausente"
            continue
        out["bracos"][b] = comparar(d, ctrl)
    # ------------------------------------------------ veredito
    ok = {b: v for b, v in out["bracos"].items() if isinstance(v, dict)}
    ver = {}
    if a.item == "objetivo":
        for b, v in ok.items():
            fm = v["frac_moldes"]
            ver[b] = {"ganho_moldes": fm["dif"], "ganho_ge_0_2": fm["dif"] >= 0.2, "ganho_ge_0_1": fm["dif"] >= 0.1,
                      "ic_ctx_exclui_0": fm["ic95_ctx"][0] > 0 or fm["ic95_ctx"][1] < 0,
                      "guarda_es_le_10pc": v["piora_rel_es"]["valor"] <= 0.10,
                      "tv_conjunta_menor": v["tv_conjunta"]["dif"] < 0 and v["tv_conjunta"]["ic95_ctx"][1] < 0,
                      "distintos_ge_80pc": v["razao_distintos"] >= 0.8}
            ver[b]["condicao_N3a_sem_validacao"] = bool(ver[b]["ganho_ge_0_2"] and fm["ic95_ctx"][0] > 0 and ver[b]["guarda_es_le_10pc"]
                                                        and ver[b]["tv_conjunta_menor"] and ver[b]["distintos_ge_80pc"])
        ver["previsao_algum_braco_ge_0_2"] = any(v["ganho_ge_0_2"] for k, v in ver.items() if isinstance(v, dict))
        ver["parte2_cai_nenhum_ge_0_1"] = not any(v["ganho_ge_0_1"] for k, v in ver.items() if isinstance(v, dict))
    else:
        for b, v in ok.items():
            fm = v["frac_moldes"]
            ver[b] = {"dif_moldes": fm["dif"], "ic95_ctx": fm["ic95_ctx"],
                      "sobe_ge_0_10": fm["dif"] >= 0.10, "sobe_ge_0_20": fm["dif"] >= 0.20,
                      "cai_lt_0_05_ic_contem_0": abs(fm["dif"]) < 0.05 and fm["ic95_ctx"][0] <= 0 <= fm["ic95_ctx"][1],
                      "guarda_es_le_10pc": v["piora_rel_es"]["valor"] <= 0.10,
                      # guardas anti-colapso (revisor R3, so informativas; nao mudam as previsoes registradas)
                      "distintos_ge_80pc": v["razao_distintos"] >= 0.8,
                      "tv_conjunta_dif": v["tv_conjunta"]["dif"], "tv_conjunta_ic95_ctx": v["tv_conjunta"]["ic95_ctx"],
                      "moldes_acima_do_gerador": v["frac_moldes"]["braco"] > out["gerador_verdadeiro_2000"]["frac_moldes"]}
        nula = [b for b in ("alvo_mu", "nx32", "passos16k") if b in ver]
        ver["nula_principal_nenhum_abc_ge_0_10"] = not any(ver[b]["sobe_ge_0_10"] for b in nula) if nula else None
        ver["alternativa_algum_abc_ge_0_20"] = any(ver[b]["sobe_ge_0_20"] for b in nula) if nula else None
        if "ruido8" in ok:
            v = ok["ruido8"]
            ver["posto_ruido8"] = {"moldes_abaixo_ge_0_15": v["frac_moldes"]["dif"] <= -0.15,
                                   "dist_rms_ge_1_3x": v["razao_dist_sigma"]["valor"] >= 1.3,
                                   "es_lt_2pc": abs(v["piora_rel_es"]["valor"]) < 0.02}
            ver["posto_ruido8"]["previsao_posto_confirmada"] = all(ver["posto_ruido8"].values())
        ver["curva_posto_moldes"] = {b: ok[b]["frac_moldes"]["braco"] for b in ("ruido4", "ruido8", "ruido16") if b in ok}
        ver["curva_posto_moldes"]["ruido32_controle"] = resumo_ctrl["frac_moldes"]
    out["veredito"] = ver
    sys.path.insert(0, str(AQUI.parents[2] / "CALM_T6/src"))
    from calm_t6.registro import metadados, salvar_json
    saida = Path(a.saida) if a.saida else (OBJ if a.item == "objetivo" else REC) / "resultado_n0.json"
    salvar_json(saida, {"meta": metadados(f"r3 G3 brinquedo, agregado do item {a.item}"), **out})
    curto = {b: (v if not isinstance(v, dict) else {"moldes": v["frac_moldes"]["braco"], "dif": v["frac_moldes"]["dif"],
                                                    "ic": v["frac_moldes"]["ic95_ctx"], "tvj_dif": v["tv_conjunta"]["dif"],
                                                    "piora_es": v["piora_rel_es"]["valor"], "distintos": v["razao_distintos"],
                                                    "dist_sigma": v["razao_dist_sigma"]["valor"]})
             for b, v in out["bracos"].items()}
    print(json.dumps({"controle": out["controle"], "gerador": out["gerador_verdadeiro_2000"], "bracos": curto, "veredito": ver},
                     indent=1, ensure_ascii=False))
    print("salvo em", saida)


if __name__ == "__main__":
    main()
