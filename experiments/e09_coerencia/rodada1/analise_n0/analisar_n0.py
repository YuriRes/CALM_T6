"""Analista do grupo n0 (rodada 1): G-metrica-coerencia, C-confianca-antes-do-loop, E-escala-local-global.
Reconfere efeitos com IC95% bootstrap, aplica critérios REGISTRADOS nos PLANO.md e cruza com os juízes Claude.
Uso: CALM_T6/.venv/bin/python experimentos/_laco/rodada1/_analise_n0/analisar_n0.py
"""
from __future__ import annotations
import json, math, sys
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr, pearsonr, kendalltau

AQUI = Path(__file__).resolve().parent
R1 = AQUI.parent
EXP = R1.parents[1]
B = 5000
rng = np.random.default_rng(0)


def ic(a):
    a = np.asarray(a, float); a = a[~np.isnan(a)]
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]


def boot_mean(x):
    x = np.asarray(x, float)
    m = x[rng.integers(0, len(x), (B, len(x)))].mean(1)
    return float(x.mean()), ic(m)


# ---------------- juízes ----------------
notas = json.load(open(R1 / "julgamento/notas_juizes.json"))
gab = json.load(open(R1 / "julgamento/_chave/gabarito.json"))["gabarito"]
J = [{x["id"]: x for x in j["notas"]} for j in notas]
ids = sorted(set(gab) & set(J[0]) & set(J[1]))
n1 = np.array([J[0][i]["coerencia"] for i in ids], float)
n2 = np.array([J[1][i]["coerencia"] for i in ids], float)
media = {i: (J[0][i]["coerencia"] + J[1][i]["coerencia"]) / 2 for i in ids}
loopflag = {i: (bool(J[0][i]["loop"]) + bool(J[1][i]["loop"])) / 2 for i in ids}


def kappa_pond(a, b, k=5):
    a = a.astype(int) - 1; b = b.astype(int) - 1
    O = np.zeros((k, k))
    for x, y in zip(a, b): O[x, y] += 1
    O /= O.sum()
    E = np.outer(O.sum(1), O.sum(0))
    W = np.array([[(i - j) ** 2 for j in range(k)] for i in range(k)]) / (k - 1) ** 2
    return float(1 - (W * O).sum() / (W * E).sum())


idx = rng.integers(0, len(ids), (B, len(ids)))
conc = {"n_textos": len(ids), "escala": "1-5 (coerencia)",
        "spearman": float(spearmanr(n1, n2).statistic),
        "spearman_ic95": ic([spearmanr(n1[j], n2[j]).statistic for j in idx[:2000]]),
        "pearson": float(pearsonr(n1, n2).statistic),
        "kappa_ponderado_quadratico": kappa_pond(n1, n2),
        "concordancia_exata": float(np.mean(n1 == n2)), "concordancia_mais_menos_1": float(np.mean(abs(n1 - n2) <= 1)),
        "media_juiz1": float(n1.mean()), "media_juiz2": float(n2.mean()),
        "loop_flag_concordancia": float(np.mean([bool(J[0][i]["loop"]) == bool(J[1][i]["loop"]) for i in ids])),
        "distribuicao_juiz1": {str(k): int((n1 == k).sum()) for k in range(1, 6)},
        "distribuicao_juiz2": {str(k): int((n2 == k).sum()) for k in range(1, 6)}}

def grupo(pred):
    return [i for i in ids if any(pred(f) for f in gab[i])]
hum = grupo(lambda f: f["experimento"] == "ANCORA" and f["condicao"] == "humano")
lop = grupo(lambda f: f["experimento"] == "ANCORA" and f["condicao"] == "loop_E8")
gG = grupo(lambda f: f["experimento"] == "G-metrica-coerencia")
yh = np.array([media[i] for i in hum]); yl = np.array([media[i] for i in lop])
# diferença humano - loop (bootstrap independente dos dois grupos) e AUC
bh = yh[rng.integers(0, len(yh), (B, len(yh)))].mean(1); bl = yl[rng.integers(0, len(yl), (B, len(yl)))].mean(1)
auc = float(np.mean([(a > b) + 0.5 * (a == b) for a in yh for b in yl]))
ancoras = {"humano": {"n": len(yh), "media": float(yh.mean()), "min": float(yh.min()), "notas": yh.tolist()},
           "loop_E8": {"n": len(yl), "media": float(yl.mean()), "max": float(yl.max()), "notas": yl.tolist(),
                       "loop_flag_medio": float(np.mean([loopflag[i] for i in lop]))},
           "dif_humano_menos_loop": float(yh.mean() - yl.mean()), "dif_ic95": ic(bh - bl),
           "auc_humano_acima_de_loop": auc,
           "comportaram": bool(auc >= 0.95 and ic(bh - bl)[0] > 0)}
yG = np.array([media[i] for i in gG])
ancoras["G_CALM_E8"] = {"n": len(yG), "media": float(yG.mean()),
                        "frac_nota_ge_3": float(np.mean(yG >= 3))}

# ---------------- G ----------------
chaveG = json.load(open(R1 / "G-metrica-coerencia/_chave/juiz_chave.json"))["chave"]
mapG = {}
for i in gG:
    for f in gab[i]:
        if f["experimento"] == "G-metrica-coerencia":
            mapG[f["id_original"]] = i
tids = sorted(mapG)
y = np.array([media[mapG[t]] for t in tids])
y1 = np.array([J[0][mapG[t]]["coerencia"] for t in tids], float); y2 = np.array([J[1][mapG[t]]["coerencia"] for t in tids], float)
mets = {"S_nova": np.array([-chaveG[t]["S"] for t in tids]),
        "ppl_crua": np.array([-math.log(chaveG[t]["ppl_crua"]) for t in tids]),
        "ppl_novos": np.array([-math.log(chaveG[t]["ppl_novos"]) for t in tids]),
        "frac_copiada": np.array([-chaveG[t]["frac_copiada"] for t in tids]),
        "distinct2": np.array([chaveG[t]["distinct2"] for t in tids])}
idg = rng.integers(0, len(tids), (B, len(tids)))
bs = {}; sp = {}
for k, x in mets.items():
    bs[k] = np.array([spearmanr(x[j], y[j]).statistic for j in idg])
    sp[k] = {"spearman": float(spearmanr(x, y).statistic), "ic95": ic(bs[k]),
             "spearman_juiz1": float(spearmanr(x, y1).statistic), "spearman_juiz2": float(spearmanr(x, y2).statistic),
             "kendall_tau_b": float(kendalltau(x, y).statistic)}
dif = bs["S_nova"] - bs["ppl_crua"]
n0G = json.load(open(R1 / "G-metrica-coerencia/resultado_n0.json"))
g_loop = n0G["previsao1_sinteticos"]["loop"]["S"]["acuracia"]
g_cfg = n0G["previsao2_todas_configs_piores_que_humano"]["S"]
# config que violou a guarda: comparação S config vs humanos (IC)
xl = n0G["previsao2_por_config"]["XL"]["T=1/2 N=20000"]
hh = n0G["previsao2_humano"]
# juízes: o texto julgado dessa config vs âncoras humanas
cfg_viol = [mapG[t] for t in tids if chaveG[t]["modelo"] == "XL" and chaveG[t]["regra"] == "T=1/2 N=20000"]
G = {"n_textos_G": len(tids), "spearman": sp,
     "dif_spearman_S_menos_crua": {"media": sp["S_nova"]["spearman"] - sp["ppl_crua"]["spearman"], "ic95": ic(dif)},
     "dif_spearman_S_menos_frac_copiada": {"media": sp["S_nova"]["spearman"] - sp["frac_copiada"]["spearman"],
                                           "ic95": ic(bs["S_nova"] - bs["frac_copiada"])},
     "concordancia_juizes_nos_40": float(spearmanr(y1, y2).statistic),
     "notas_media_distribuicao": {str(v): int((y == v).sum()) for v in sorted(set(y))},
     "previsoes": {
         "p1_humano_vs_loop_S": g_loop, "p1_humano_vs_loop_ppl_crua": n0G["previsao1_sinteticos"]["loop"]["ppl_crua"]["acuracia"],
         "p1_embaralhado_S": n0G["previsao1_sinteticos"]["embaralhado"]["S"]["acuracia"],
         "p1_salada_S": n0G["previsao1_sinteticos"]["salada"]["S"]["acuracia"],
         "p1_ok": bool(g_loop >= 0.95 and n0G["previsao1_sinteticos"]["loop"]["ppl_crua"]["acuracia"] <= 0.40
                       and n0G["previsao1_sinteticos"]["embaralhado"]["S"]["acuracia"] >= 0.8
                       and n0G["previsao1_sinteticos"]["salada"]["S"]["acuracia"] >= 0.8),
         "p2_todas_configs_piores_que_humano_S": g_cfg,
         "p2_violacoes_S": n0G["previsao2_configs_nao_piores_que_humano"]["S"],
         "p2_XL_T1_2_N20000_S": [xl["S_media"], xl["S_ic95"]], "p2_humano_S": [hh["S_media"], hh["S_ic95"]],
         "p2_humano_normalizado_S": json.load(open(R1 / "G-metrica-coerencia/resultado_n0_humano_normalizado.json"))["previsao2_humano_normalizado"]["S_media"],
         "p3_spearman_S_ge_0.6": bool(sp["S_nova"]["spearman"] >= 0.6),
         "p3_spearman_crua_le_0.3": bool(sp["ppl_crua"]["spearman"] <= 0.3),
         "p3_falsifica_spearman_lt_0.4": bool(sp["S_nova"]["spearman"] < 0.4)},
     "juizes_texto_da_config_violadora": [media[i] for i in cfg_viol],
     "guardas": {"humano_vs_loop_ge_0.9": bool(g_loop >= 0.9), "humano_melhor_que_todas_configs_S": bool(g_cfg)}}
crit_sp = bool(G["dif_spearman_S_menos_crua"]["ic95"][0] > 0 and sp["S_nova"]["spearman"] >= 0.5)
G["criterio_spearman"] = crit_sp
G["criterio_promocao"] = bool(crit_sp and G["guardas"]["humano_vs_loop_ge_0.9"] and G["guardas"]["humano_melhor_que_todas_configs_S"])
# exploratório: S nas âncoras? (não temos S das âncoras humanas do julgamento) -> só os 40

# ---------------- C ----------------
C0 = json.load(open(R1 / "C-confianca-antes-do-loop/resultado_n0.json"))
Cres = {}
for defin in ("principal", "estrita", "frouxa"):
    for fonte in ("E03", "E05"):
        dl, dc = [], []
        for k, v in C0["resultado"].items():
            if k.startswith(fonte) and defin in v:
                dl += v[defin]["d_loop"]; dc += v[defin]["d_controle"]
        dl, dc = np.array(dl), np.array(dc)
        ml, il = boot_mean(dl); mc, icc = boot_mean(dc)
        bd = dl[rng.integers(0, len(dl), (B, len(dl)))].mean(1) - dc[rng.integers(0, len(dc), (B, len(dc)))].mean(1)
        Cres[f"{fonte}|{defin}"] = {"n_loops": len(dl), "media_d": ml, "ic95_d": il, "razao_geom": math.exp(ml),
                                    "ic95_razao": [math.exp(il[0]), math.exp(il[1])],
                                    "frac_r_ge_3": float(np.mean(dl >= math.log(3) - 1e-9)),
                                    "frac_r_le_1": float(np.mean(dl <= 1e-9)),
                                    "controle_n": len(dc), "controle_razao": math.exp(mc),
                                    "controle_ic95_razao": [math.exp(icc[0]), math.exp(icc[1])],
                                    "controle_contem_1": bool(icc[0] <= 0 <= icc[1]),
                                    "dif_loop_menos_controle_d": float(dl.mean() - dc.mean()), "dif_ic95": ic(bd),
                                    "razao_loop_sobre_controle": math.exp(dl.mean() - dc.mean())}
# verificação independente do d_loop a partir das séries por geração (E03 principal)
ver = []
for g in C0["por_geracao"]:
    if g["fonte"] == "E03" and g["loop"] and g["inicio"] is not None:
        e = g["inicio"] // 4
        if e >= 2:
            ver.append(math.log(g["serie"][e]) - math.log(np.median(g["serie"][:e])))
ref = sorted(sum((v["principal"]["d_loop"] for k, v in C0["resultado"].items() if k.startswith("E03")), []))
Cver = {"n_recalc": len(ver), "n_ref": len(ref), "max_abs_dif_ordenado": float(np.max(np.abs(np.sort(ver) - np.array(ref)))) if len(ver) == len(ref) else None}
pE = Cres["E03|principal"]
C = {"agregado": Cres, "verificacao_d_por_serie": Cver,
     "previsao_frac_r_ge_3_ge_0.7": bool(pE["frac_r_ge_3"] >= 0.7),
     "criterio": {"ic_d_exclui_0": bool(pE["ic95_d"][0] > 0), "razao_ge_2": bool(pE["razao_geom"] >= 2),
                  "controle_contem_1": pE["controle_contem_1"]}}
C["criterio_promocao"] = bool(all(C["criterio"].values()))
C["incerteza_maioria_r_le_1"] = bool(pE["frac_r_le_1"] > 0.5)

# ---------------- E ----------------
sys.path.insert(0, str(R1 / "E-escala-local-global")); sys.path.insert(0, str(EXP / "CALM_T6" / "src"))
from lacos import analisar_sequencia  # noqa
from calm_t6.upstream import carregar_tokenizer  # noqa
ARQ = {"M": EXP / "CALM_T6/results/e08_n_extremo/geracao_m.json", "L": EXP / "_spark/calm-fila/e8_l_fp32.json",
       "XL": EXP / "_spark/calm-fila/e8_xl_fp32.json"}
TAM = {"M": 1, "L": 2, "XL": 3}
tok = carregar_tokenizer("m")
L = []
for mod, arq in ARQ.items():
    cache = {}
    for g in json.load(open(arq))["geracoes"]:
        p = g["prompt_efetivo"]
        if p not in cache: cache[p] = tok(p, add_special_tokens=False)["input_ids"]
        r = analisar_sequencia(cache[p], tok(g["texto"], add_special_tokens=False)["input_ids"])
        L.append({"modelo": mod, "regra": g["regra"], "prompt": p[:40], "semente": g["semente"], "cont": g["continuacao"], **r})
prompts = list(dict.fromkeys(l["prompt"] for l in L))


def e_resumo(sel, estrita):
    isl = lambda l: l["loop"] and (not estrita or l["estrita"])
    out = {}
    for m in ARQ:
        lp = [l for l in sel if l["modelo"] == m and isl(l)]
        fp = [float(l["fonte_prompt"]) for l in lp]
        out[m] = {"loops": len(lp), "frac_fonte_prompt": float(np.mean(fp)) if fp else None,
                  "ic95": boot_mean(fp)[1] if fp else None, "inicio_mediano": float(np.median([l["inicio"] for l in lp])) if lp else None}
    difs = []
    for pr in prompts:
        for se in (0, 1):
            for rg in dict.fromkeys(l["regra"] for l in sel):
                v = {}
                for m in ("XL", "M"):
                    lp = [l for l in sel if l["modelo"] == m and l["prompt"] == pr and l["semente"] == se and l["regra"] == rg and isl(l)]
                    v[m] = np.mean([l["fonte_prompt"] for l in lp]) if lp else np.nan
                if not np.isnan(v["XL"]) and not np.isnan(v["M"]): difs.append((pr, v["XL"] - v["M"]))
    dv = np.array([d for _, d in difs])
    pp = np.array([np.mean([d for p, d in difs if p == pr]) for pr in prompts if any(p == pr for p, _ in difs)])
    bp = pp[rng.integers(0, len(pp), (B, len(pp)))].mean(1)
    out["dif_XL_menos_M"] = {"celulas": len(dv), "media": float(dv.mean()), "ic95_prompts": ic(bp),
                             "ic95_celulas": boot_mean(dv)[1], "n_prompts": len(pp)}
    rhos, xs, ys = [], [], []
    for rg in dict.fromkeys(l["regra"] for l in sel):
        lp = [l for l in sel if l["regra"] == rg and isl(l)]
        if len({l["modelo"] for l in lp}) >= 2 and len(lp) >= 6:
            r = spearmanr([TAM[l["modelo"]] for l in lp], [l["inicio"] for l in lp]).statistic
            if not np.isnan(r): rhos.append(float(r))
        if lp:
            md = np.median([l["inicio"] for l in lp]); xs += [TAM[l["modelo"]] for l in lp]; ys += [l["inicio"] - md for l in lp]
    xs, ys = np.array(xs), np.array(ys)
    ji = rng.integers(0, len(xs), (2000, len(xs)))
    out["spearman_inicio_tamanho"] = {"media_por_regra": float(np.mean(rhos)), "centrado": float(spearmanr(xs, ys).statistic),
                                      "centrado_ic95": ic([spearmanr(xs[j], ys[j]).statistic for j in ji])}
    return out


E = {}
for nome, sel in (("todas", L), ("sem_T1_4", [l for l in L if l["regra"] != "T=1/4 N=20000"])):
    for estr in (False, True):
        E[f"{nome}|{'estrita' if estr else 'principal'}"] = e_resumo(sel, estr)
pr = E["todas|principal"]
E["previsao_XL_ge_0.5"] = bool(pr["XL"]["frac_fonte_prompt"] >= 0.5)
E["previsao_M_lt_0.3"] = bool(pr["M"]["frac_fonte_prompt"] < 0.3)
E["previsao_spearman_le_-0.3"] = bool(pr["spearman_inicio_tamanho"]["media_por_regra"] <= -0.3 and pr["spearman_inicio_tamanho"]["centrado"] <= -0.3)
E["criterio_promocao"] = bool(all(E[k]["dif_XL_menos_M"]["ic95_prompts"][0] > 0 or E[k]["dif_XL_menos_M"]["ic95_prompts"][1] < 0
                                  for k in ("todas|principal", "sem_T1_4|principal", "todas|estrita")))
# juízes por modelo nos 40 do G (exploratório)
E["juizes_por_modelo_G"] = {m: {"n": sum(chaveG[t]["modelo"] == m for t in tids),
                                "nota_media": float(np.mean([media[mapG[t]] for t in tids if chaveG[t]["modelo"] == m])),
                                "loop_flag": float(np.mean([loopflag[mapG[t]] for t in tids if chaveG[t]["modelo"] == m]))}
                            for m in ("M", "L", "XL")}

out = {"meta": {"analista": "grupo n0, rodada 1", "data": "2026-12-06", "bootstrap": B, "semente": 0,
                "script": str(Path(__file__).relative_to(EXP))},
       "juizes": {"concordancia": conc, "ancoras": ancoras}, "G-metrica-coerencia": G,
       "C-confianca-antes-do-loop": C, "E-escala-local-global": E}
(R1 / "analise_n0.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print(json.dumps(out, indent=1, ensure_ascii=False))
