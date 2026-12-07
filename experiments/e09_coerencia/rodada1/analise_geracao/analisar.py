"""Analista do grupo 'geracao' (rodada 1): reconfere efeitos pareados com IC95% bootstrap e cruza com juízes cegos.

Uso (Linux): CALM_T6/.venv/bin/python experimentos/_laco/rodada1/_analise_geracao/analisar.py
Sem GPU. Lê só JSONs. Grava experimentos/_laco/rodada1/analise_geracao.json.
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
R1 = AQUI.parent
EXP = R1.parents[1]
FILA = EXP / "_spark" / "calm-fila"
JUL = R1 / "julgamento"
B = 10000
RNG = np.random.default_rng(20261206)


def carregar(e):
    return json.load(open(FILA / f"r1_{e}.json"))


def boot_mean(x, b=B):
    x = np.asarray(x, float)
    if len(x) == 0:
        return None
    idx = RNG.integers(0, len(x), (b, len(x)))
    m = x[idx].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def boot_cluster(vals, grupos, b=B):
    vals = np.asarray(vals, float)
    g = np.asarray(grupos)
    ug = sorted(set(g.tolist()))
    por = [vals[g == u] for u in ug]
    ms = []
    for _ in range(b):
        esc = RNG.integers(0, len(ug), len(ug))
        v = np.concatenate([por[i] for i in esc])
        ms.append(v.mean())
    return [float(np.percentile(ms, 2.5)), float(np.percentile(ms, 97.5))], len(ug)


def resumo_dif(d, grupos=None, nome=None):
    d = np.asarray(d, float)
    out = {"media": float(d.mean()), "ic95_unidade": boot_mean(d), "n": int(len(d))}
    if grupos is not None:
        ic, ng = boot_cluster(d, grupos)
        out["ic95_cluster_prompt"] = ic
        out["n_grupos"] = ng
    out["exclui_0_unidade"] = bool(out["ic95_unidade"][0] > 0 or out["ic95_unidade"][1] < 0)
    if grupos is not None:
        out["exclui_0_cluster"] = bool(out["ic95_cluster_prompt"][0] > 0 or out["ic95_cluster_prompt"][1] < 0)
    return out


def wilson(k, n, z=1.96):
    if n == 0:
        return [None, None]
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [c - h, c + h]


def idx_ger(d, mapa=None):
    out = {}
    for x in d["geracoes"]:
        p = x["prompt_id"]
        if mapa:
            p = mapa.get(p, p)
        out[(x["condicao"], p, x["semente"], x["continuacao"])] = x
    return out


def pareado_ger(ix, a, b, metrica, transf=None, filtro_prompt=None):
    ds, gs = [], []
    for (c, p, s, k), x in ix.items():
        if c != a:
            continue
        if filtro_prompt and not filtro_prompt(p):
            continue
        y = ix.get((b, p, s, k))
        if y is None:
            continue
        va, vb = x.get(metrica), y.get(metrica)
        if va is None or vb is None:
            continue
        if transf:
            va, vb = transf(va), transf(vb)
        ds.append(va - vb)
        gs.append(p)
    if not ds:
        return None
    return resumo_dif(ds, gs)


def media_cond(ix, c, metrica, filtro_prompt=None):
    v = [x[metrica] for (cc, p, s, k), x in ix.items() if cc == c and x.get(metrica) is not None
         and (filtro_prompt is None or filtro_prompt(p))]
    return float(np.mean(v)) if v else None


def geo_ppl(ix, c, filtro_prompt=None):
    v = [math.log(x["ppl_gpt2"]) for (cc, p, s, k), x in ix.items() if cc == c and x.get("ppl_gpt2")
         and (filtro_prompt is None or filtro_prompt(p))]
    return float(math.exp(np.mean(v))) if v else None


def razao_ppl(ix, a, b, filtro_prompt=None):
    r = pareado_ger(ix, a, b, "ppl_gpt2", transf=math.log, filtro_prompt=filtro_prompt)
    if r is None:
        return None
    return {"razao_geometrica": math.exp(r["media"]),
            "ic95_unidade": [math.exp(v) for v in r["ic95_unidade"]],
            "ic95_cluster_prompt": [math.exp(v) for v in r["ic95_cluster_prompt"]], "n": r["n"]}


def fallback_ger(d):
    """fração de passos com fallback_total por geração."""
    acc = defaultdict(list)
    for p in d["passos"]:
        acc[(p["condicao"], p["prompt_id"], p["semente"], p["continuacao"])].append(bool(p["fallback_total"]))
    return {k: float(np.mean(v)) for k, v in acc.items()}


def add_fallback(ix, d, mapa=None):
    fb = fallback_ger(d)
    for (c, p, s, k), v in fb.items():
        pp = mapa.get(p, p) if mapa else p
        if (c, pp, s, k) in ix:
            ix[(c, pp, s, k)]["_fallback"] = v


# --------------------------------------------------------------------------- juízes
def juizes():
    notas = json.load(open(JUL / "notas_juizes.json"))
    gab = json.load(open(JUL / "_chave" / "gabarito.json"))["gabarito"]
    j1 = {x["id"]: x for x in notas[0]["notas"]}
    j2 = {x["id"]: x for x in notas[1]["notas"]}
    ids = sorted(j1)
    a = np.array([j1[i]["coerencia"] for i in ids], float)
    b = np.array([j2[i]["coerencia"] for i in ids], float)
    # concordância
    def kappa_q(x, y, k=5):
        x = x.astype(int) - 1
        y = y.astype(int) - 1
        O = np.zeros((k, k))
        for i, j in zip(x, y):
            O[i, j] += 1
        W = np.array([[(i - j) ** 2 for j in range(k)] for i in range(k)]) / (k - 1) ** 2
        E = np.outer(O.sum(1), O.sum(0)) / O.sum()
        return float(1 - (W * O).sum() / (W * E).sum())
    from scipy.stats import spearmanr, pearsonr
    loopa = np.array([j1[i]["loop"] for i in ids])
    loopb = np.array([j2[i]["loop"] for i in ids])
    conc = {"n_textos": len(ids), "pearson": float(pearsonr(a, b)[0]), "spearman": float(spearmanr(a, b)[0]),
            "kappa_ponderado_quadratico": kappa_q(a, b), "acordo_exato": float((a == b).mean()),
            "acordo_ate_1": float((abs(a - b) <= 1).mean()), "media_j1": float(a.mean()), "media_j2": float(b.mean()),
            "vies_j1_menos_j2": float((a - b).mean()), "acordo_flag_loop": float((loopa == loopb).mean())}
    media = {i: (j1[i]["coerencia"] + j2[i]["coerencia"]) / 2 for i in ids}
    # nota por fonte
    por_fonte = {}
    anc = defaultdict(list)
    for i, fontes in gab.items():
        for f in fontes:
            e, c = f["experimento"], f["condicao"]
            if e == "ANCORA":
                anc[c].append((media[i], j1[i]["coerencia"], j2[i]["coerencia"]))
            elif e != "G-metrica-coerencia":
                por_fonte[(e, c, f["prompt"], f["semente"], f["continuacao"])] = (media[i], i)
    h = np.array(anc["humano"])
    l = np.array(anc["loop_E8"])
    ancoras = {"humano": {"n": len(h), "media": float(h[:, 0].mean()), "j1": float(h[:, 1].mean()),
                          "j2": float(h[:, 2].mean()), "min": float(h[:, 0].min())},
               "loop_E8": {"n": len(l), "media": float(l[:, 0].mean()), "j1": float(l[:, 1].mean()),
                           "j2": float(l[:, 2].mean()), "max": float(l[:, 0].max())}}
    ancoras["humano_menos_loop"] = float(h[:, 0].mean() - l[:, 0].mean())
    ancoras["ic95_dif"] = None
    hh = RNG.choice(h[:, 0], (B, len(h))).mean(1) - RNG.choice(l[:, 0], (B, len(l))).mean(1)
    ancoras["ic95_dif"] = [float(np.percentile(hh, 2.5)), float(np.percentile(hh, 97.5))]
    ancoras["separacao_perfeita"] = bool(h[:, 0].min() > l[:, 0].max())
    ancoras["comportou"] = bool(ancoras["ic95_dif"][0] > 0 and h[:, 1].mean() > l[:, 1].mean()
                                and h[:, 2].mean() > l[:, 2].mean())
    return conc, ancoras, por_fonte, media


def juiz_pareado(por_fonte, e, a, b):
    ds, gs, va, vb, mesmos = [], [], [], [], 0
    for (ee, c, p, s, k), (v, i) in por_fonte.items():
        if ee != e or c != a:
            continue
        y = por_fonte.get((e, b, p, s, k))
        if y is None:
            continue
        ds.append(v - y[0])
        gs.append(p)
        va.append(v)
        vb.append(y[0])
        mesmos += int(i == y[1])
    if not ds:
        return None
    r = resumo_dif(ds, gs)
    r.update({"nota_media_a": float(np.mean(va)), "nota_media_b": float(np.mean(vb)), "a": a, "b": b,
              "pares_texto_identico": mesmos,
              "prefere_a": float(np.mean(np.array(ds) > 0)), "prefere_b": float(np.mean(np.array(ds) < 0)),
              "empate": float(np.mean(np.array(ds) == 0))})
    return r


def nota_cond(por_fonte, e, c):
    v = [x[0] for (ee, cc, p, s, k), x in por_fonte.items() if ee == e and cc == c]
    return {"media": float(np.mean(v)), "ic95": boot_mean(v), "n": len(v)} if v else None


# --------------------------------------------------------------------------- análises
def analise_A(J):
    e = "A-prompt-limpo"
    d = carregar(e)
    # TF: média das sementes por documento × bloco
    tf = defaultdict(dict)
    for r in d["teacher_forcing"]:
        tf[(r["prompt_id"], r["bloco"])].setdefault(r["variante"], []).append(r)
    def dif_tf(a, b, campo):
        ds, gs = [], []
        for (p, bl), v in tf.items():
            if a in v and b in v:
                ds.append(np.mean([x[campo] for x in v[a]]) - np.mean([x[campo] for x in v[b]]))
                gs.append(p)
        return resumo_dif(ds, gs)
    out = {"tf": {"limpo-cru": {c: dif_tf("limpo", "cru", c) for c in
                                ("acc_oficial", "acc_amostras", "fracao_bloco_mais_votado")},
                  "limpo_bos-limpo": {c: dif_tf("limpo_bos", "limpo", c) for c in
                                      ("acc_oficial", "acc_amostras", "fracao_bloco_mais_votado")}}}
    ix = idx_ger(d)
    wiki = lambda p: p.startswith("wiki")
    livre = lambda p: p.startswith("livre")
    ger = {}
    for a, b in (("limpo", "cru"), ("limpo_bos", "limpo")):
        g = {}
        for nome, f in (("wiki", wiki), ("livre", livre)):
            g[nome] = {m: pareado_ger(ix, a, b, m, filtro_prompt=f) for m in
                       ("log_fracao_bloco_mais_votado_mediana", "repeticao_4gramas", "the_the_por_100_palavras",
                        "primeiro_4grama_repetido_bloco")}
            g[nome]["razao_ppl"] = razao_ppl(ix, a, b, filtro_prompt=f)
        ger[f"{a}-{b}"] = g
    out["geracao"] = ger
    # controle negativo: livre cru == limpo token a token?
    iguais = tot = 0
    for (c, p, s, k), x in ix.items():
        if c == "cru" and livre(p):
            tot += 1
            iguais += int(x["tokens"] == ix[("limpo", p, s, k)]["tokens"])
    ent_iguais = all(
        [en["prompt_ids"] for en in d["entradas"] if en["prompt_id"] == pid and en["variante"] == "cru"] ==
        [en["prompt_ids"] for en in d["entradas"] if en["prompt_id"] == pid and en["variante"] == "limpo"]
        for pid in ("livre0", "livre1"))
    out["controle_negativo_livres"] = {"geracoes_identicas_cru_limpo": f"{iguais}/{tot}", "prompts_identicos": ent_iguais}
    # fração mediana top (N=2000) relativa nas gerações wiki
    fr = {c: float(np.median([x["fracao_bloco_mais_votado_mediana"] for (cc, p, s, k), x in ix.items()
                              if cc == c and wiki(p)])) for c in ("cru", "limpo", "limpo_bos")}
    out["fracao_top_mediana_wiki"] = fr
    # juízes (A: p0..p2 wiki, p3 = livre0)
    pf = J["por_fonte"]
    out["juizes"] = {"limpo-cru": juiz_pareado(pf, e, "limpo", "cru"),
                     "limpo_bos-limpo": juiz_pareado(pf, e, "limpo_bos", "limpo"),
                     "notas": {c: nota_cond(pf, e, c) for c in ("cru", "limpo", "limpo_bos")}}
    # só wiki (p0..p2)
    pf_w = {k: v for k, v in pf.items() if k[2] in ("p0", "p1", "p2")}
    out["juizes"]["limpo-cru_so_wiki"] = juiz_pareado(pf_w, e, "limpo", "cru")
    tfp = out["tf"]["limpo-cru"]["acc_oficial"]
    rep = out["geracao"]["limpo-cru"]["wiki"]["repeticao_4gramas"]
    ppl = out["geracao"]["limpo-cru"]["wiki"]["razao_ppl"]
    out["criterio"] = {
        "texto": "IC95% bootstrap doc×posição da dif. pareada de acc TF (limpo−cru) exclui 0; guardas: livres IC∋0, rep4 e ppl não pioram",
        "ic_tf_doc_x_pos_exclui_0": tfp["exclui_0_unidade"],
        "guarda_livres_identicos": iguais == tot,
        "guarda_rep4_nao_piora": rep["media"] <= 0,
        "guarda_ppl_nao_piora": ppl["razao_geometrica"] <= 1.0,
    }
    return out


def analise_E(J):
    e = "E-contexto-longo"
    d = carregar(e)
    ix = idx_ger(d)
    add_fallback(ix, d)
    out = {}
    for a, b in (("c1024", "c0"), ("c256", "c0"), ("c1024_bos", "c1024"), ("c1024_n200", "c0_n200")):
        r = {m: pareado_ger(ix, a, b, m) for m in ("log_fracao_bloco_mais_votado_mediana", "repeticao_4gramas",
                                                    "the_the_por_100_palavras", "copia_4gramas_contexto",
                                                    "_fallback", "primeiro_4grama_repetido_bloco")}
        r["razao_ppl"] = razao_ppl(ix, a, b)
        out[f"{a}-{b}"] = r
    fr = {c: float(np.median([x["fracao_bloco_mais_votado_mediana"] for (cc, p, s, k), x in ix.items() if cc == c]))
          for c in ("c0", "c256", "c1024", "c1024_bos")}
    out["fracao_top_mediana"] = fr
    out["razao_fracao_top_1024_0_geometrica"] = math.exp(out["c1024-c0"]["log_fracao_bloco_mais_votado_mediana"]["media"])
    pf = J["por_fonte"]
    out["juizes"] = {"c1024-c0": juiz_pareado(pf, e, "c1024", "c0"), "c256-c0": juiz_pareado(pf, e, "c256", "c0"),
                     "c1024-c256": juiz_pareado(pf, e, "c1024", "c256"),
                     "notas": {c: nota_cond(pf, e, c) for c in ("c0", "c256", "c1024")}}
    m = out["c1024-c0"]
    jz = out["juizes"]["c1024-c0"]
    out["criterio"] = {
        "texto": "dif. pareada log(fração top) 1024−0 com IC95% bootstrap sobre prompts (cluster) exclui 0; guardas: juiz não prefere o curto (IC não abaixo de 0), rep4 não sobe >5 p.p.",
        "ic_cluster_exclui_0": m["log_fracao_bloco_mais_votado_mediana"]["exclui_0_cluster"],
        "guarda_juiz": jz["ic95_unidade"][1] >= 0,
        "guarda_rep4": m["repeticao_4gramas"]["media"] <= 0.05,
    }
    return out


def analise_Bthe(J):
    e = "B-thethe-fase-decoder"
    d = carregar(e)
    ix = idx_ger(d)
    out = {}
    for a, b in (("restrito_pos4", "oficial"), ("restrito_todas", "oficial")):
        r = {m: pareado_ger(ix, a, b, m) for m in ("the_the_por_100_palavras", "repeticao_4gramas",
                                                    "fracao_bloco_mais_votado_mediana")}
        r["razao_ppl"] = razao_ppl(ix, a, b)
        r["reducao_relativa_the_the"] = 1 - media_cond(ix, a, "the_the_por_100_palavras") / media_cond(ix, b, "the_the_por_100_palavras")
        out[f"{a}-{b}"] = r
    # duplicações por posição (ids reais) recontadas dos passos
    cont = defaultdict(lambda: [0, 0, 0, 0])
    marg = defaultdict(list)
    for p in d["passos"]:
        c = p["condicao"]
        cont[c][0] += p["dup_fronteira"]
        cont[c][1] += p["dup_12"]
        cont[c][2] += p["dup_23"]
        cont[c][3] += p["dup_34"]
        if c == "oficial" and p.get("margem_por_posicao"):
            marg[bool(p["dup_34"])].append(p["margem_por_posicao"][3])
    dup = {}
    for c, v in cont.items():
        n = sum(v)
        dup[c] = {"contagens_pos_i%4": v, "total": n, "fracao_pos3": v[3] / n if n else None,
                  "wilson_pos3": wilson(v[3], n)}
    out["duplicacoes_recontadas"] = dup
    out["duplicacoes_json"] = d["resumo"]["duplicacoes"]
    mc, ms = np.array(marg[True]), np.array(marg[False])
    out["margem_pos4_oficial"] = {"n_dup34": len(mc), "n_sem": len(ms),
                                  "frac_margem_lt_0.2_dup34": float((mc < 0.2).mean()),
                                  "wilson_dup34": wilson(int((mc < 0.2).sum()), len(mc)),
                                  "frac_margem_lt_0.2_sem": float((ms < 0.2).mean()),
                                  "mediana_dup34": float(np.median(mc)), "mediana_sem": float(np.median(ms))}
    pf = J["por_fonte"]
    out["juizes"] = {"restrito_pos4-oficial": juiz_pareado(pf, e, "restrito_pos4", "oficial"),
                     "restrito_todas-oficial": juiz_pareado(pf, e, "restrito_todas", "oficial"),
                     "notas": {c: nota_cond(pf, e, c) for c in ("oficial", "restrito_pos4", "restrito_todas")}}
    r = out["restrito_pos4-oficial"]
    out["criterio"] = {
        "texto": "dif. the the/100 (restrito_pos4−oficial) IC95% por geração exclui 0 E Wilson da fração 3→4 > 25%; guardas: ppl muda ≤10%, juiz IC ∋0 ou positivo",
        "the_the_ic_exclui_0": r["the_the_por_100_palavras"]["exclui_0_unidade"] and r["the_the_por_100_palavras"]["media"] < 0,
        "wilson_pos3_acima_25": dup["oficial"]["wilson_pos3"][0] > 0.25,
        "guarda_ppl_pontual_dentro_10pc": abs(r["razao_ppl"]["razao_geometrica"] - 1) <= 0.10,
        "guarda_ppl_nao_piora_10pc": r["razao_ppl"]["razao_geometrica"] <= 1.10,
        "guarda_juiz": out["juizes"]["restrito_pos4-oficial"]["ic95_unidade"][1] >= 0,
    }
    return out


def analise_Breproj(J):
    e = "B-reprojecao-ciclo"
    d = carregar(e)
    ix = idx_ger(d)
    add_fallback(ix, d)
    out = {"calibracao_limiar_p99": d["resumo"]["calibracao"]["limiar_p99"]}
    # fração off por passo (mediana) das condições oficiais
    off = defaultdict(list)
    for p in d["passos"]:
        if p.get("fracao_off") is not None:
            off[p["condicao"]].append(p["fracao_off"])
    out["fracao_off_mediana_por_passo"] = {c: float(np.median(v)) for c, v in off.items()}
    comps = (("filtrado2000", "oficial2000"), ("filtrado200", "oficial200"), ("relativo2000", "metade2000"),
             ("relativo2000", "oficial2000"), ("relativo200", "oficial200"), ("metade2000", "oficial2000"))
    for a, b in comps:
        r = {m: pareado_ger(ix, a, b, m) for m in ("the_the_por_100_palavras", "_fallback", "repeticao_4gramas")}
        r["razao_ppl"] = razao_ppl(ix, a, b)
        r["rep4_a"], r["rep4_b"] = media_cond(ix, a, "repeticao_4gramas"), media_cond(ix, b, "repeticao_4gramas")
        r["razao_tempo"] = media_cond(ix, a, "segundos_por_token") / media_cond(ix, b, "segundos_por_token")
        out[f"{a}-{b}"] = r
    out["por_passo_json"] = d["resumo"]["por_passo"]
    pf = J["por_fonte"]
    out["juizes"] = {"filtrado2000-oficial2000": juiz_pareado(pf, e, "filtrado2000", "oficial2000"),
                     "relativo2000-metade2000": juiz_pareado(pf, e, "relativo2000", "metade2000"),
                     "relativo2000-oficial2000": juiz_pareado(pf, e, "relativo2000", "oficial2000"),
                     "metade2000-oficial2000": juiz_pareado(pf, e, "metade2000", "oficial2000"),
                     "notas": {c: nota_cond(pf, e, c) for c in ("oficial2000", "filtrado2000", "relativo2000", "metade2000")}}
    crit = {}
    for a, b in (("filtrado2000", "oficial2000"), ("filtrado200", "oficial200"), ("relativo2000", "metade2000")):
        r = out[f"{a}-{b}"]
        tt, fb = r["the_the_por_100_palavras"], r["_fallback"]
        crit[f"{a}-{b}"] = {
            "the_the_ic_exclui_0_favoravel": tt["exclui_0_unidade"] and tt["media"] < 0,
            "fallback_ic_exclui_0_favoravel": fb["exclui_0_unidade"] and fb["media"] < 0,
            "fallback_ic_exclui_0_desfavoravel": fb["exclui_0_unidade"] and fb["media"] > 0,
            "guarda_rep4_relativa": r["rep4_a"] / r["rep4_b"] - 1,
            "guarda_rep4_ok_10pc": r["rep4_a"] <= 1.10 * r["rep4_b"],
            "guarda_ppl_ok_10pc": r["razao_ppl"]["razao_geometrica"] <= 1.10,
            "guarda_tempo_ok": r["razao_tempo"] <= 1.5,
        }
    crit["fracao_off_>=5pc"] = out["fracao_off_mediana_por_passo"].get("oficial2000", 0) >= 0.05
    crit["texto"] = "dif. pareada the the/100 OU fallback (filtrado−oficial, mesmo N; relativo2000−metade2000 pela emenda) IC95% exclui 0 E off-manifold ≥5%; guardas: rep4 e ppl não pioram >10%, tempo ≤1,5×"
    out["criterio"] = crit
    return out


def analise_Dfiltro(J):
    e = "D-filtro-candidatos"
    d = carregar(e)
    ix = idx_ger(d)
    add_fallback(ix, d)
    out = {}
    for a, b in (("filtro", "oficial"), ("filtro_emenda", "oficial")):
        r = {m: pareado_ger(ix, a, b, m) for m in ("repeticao_4gramas", "the_the_por_100_palavras", "_fallback",
                                                    "primeiro_4grama_repetido_bloco")}
        r["razao_ppl"] = razao_ppl(ix, a, b)
        out[f"{a}-{b}"] = r
    out["filtro_json"] = d["resumo"]["filtro"]
    pf = J["por_fonte"]
    out["juizes"] = {"filtro-oficial": juiz_pareado(pf, e, "filtro", "oficial"),
                     "filtro_emenda-oficial": juiz_pareado(pf, e, "filtro_emenda", "oficial"),
                     "notas": {c: nota_cond(pf, e, c) for c in ("oficial", "filtro", "filtro_emenda")}}
    crit = {"texto": "dif. pareada rep4 com IC95% exclui 0; 'conserto de coerência' só se dif. da nota dos juízes também exclui 0; guardas: fallback +≤10 p.p., ppl ≤1,3×"}
    for k in ("filtro-oficial", "filtro_emenda-oficial"):
        r = out[k]
        jz = out["juizes"][k]
        crit[k] = {"rep4_ic_exclui_0": r["repeticao_4gramas"]["exclui_0_unidade"],
                   "juiz_ic_exclui_0": jz["exclui_0_unidade"],
                   "previsao_principal_coerencia_nao_sobe_>0.5": jz["media"] <= 0.5,
                   "previsao_principal_ic_sup_<=0.5": jz["ic95_unidade"][1] <= 0.5,
                   "guarda_fallback_<=10pp": r["_fallback"]["media"] <= 0.10,
                   "guarda_ppl_<=1.3x": r["razao_ppl"]["razao_geometrica"] <= 1.3,
                   "rep4_<0.03": media_cond(ix, k.split("-")[0], "repeticao_4gramas") < 0.03,
                   "the_the_<0.3": media_cond(ix, k.split("-")[0], "the_the_por_100_palavras") < 0.3}
    out["criterio"] = crit
    return out


def analise_Ddens(J):
    e = "D-densidade-sigma"
    d = carregar(e)
    ix = idx_ger(d)
    out = {}
    for a, b in (("kde2000", "oficial2000"), ("kde2000", "oficial20000"), ("kde2000_med", "oficial2000"),
                 ("kde2000_med", "oficial20000"), ("oficial20000", "oficial2000")):
        r = {m: pareado_ger(ix, a, b, m) for m in ("log_fracao_do_bloco_escolhido_mediana", "fracao_do_bloco_escolhido_mediana",
                                                    "the_the_por_100_palavras", "repeticao_4gramas")}
        r["razao_ppl"] = razao_ppl(ix, a, b)
        r["razao_tempo"] = media_cond(ix, a, "segundos_por_token") / media_cond(ix, b, "segundos_por_token")
        out[f"{a}-{b}"] = r
    out["kde_json"] = d["resumo"]["kde"]
    pf = J["por_fonte"]
    out["juizes"] = {k: juiz_pareado(pf, e, *k.split("-")) for k in
                     ("kde2000-oficial2000", "kde2000-oficial20000", "kde2000_med-oficial2000",
                      "kde2000_med-oficial20000", "oficial20000-oficial2000")}
    out["juizes"]["notas"] = {c: nota_cond(pf, e, c) for c in ("oficial2000", "oficial20000", "kde2000", "kde2000_med")}
    crit = {"texto": "dif. KDE2000−oficial2000 (nota dos juízes OU fração do bloco escolhido) IC95% exclui 0 com sinal favorável E dif. vs oficial20000 com IC inf ≥ −0,2; guardas: tempo ≤1/3 do N=20000, rep4 ≤ oficial20000+5 p.p."}
    for kde in ("kde2000", "kde2000_med"):
        j2 = out["juizes"][f"{kde}-oficial2000"]
        j20 = out["juizes"][f"{kde}-oficial20000"]
        fr = out[f"{kde}-oficial2000"]["log_fracao_do_bloco_escolhido_mediana"]
        crit[kde] = {"juiz_vs2000_exclui_0_favoravel": j2["exclui_0_unidade"] and j2["media"] > 0,
                     "fracao_vs2000_exclui_0_favoravel": fr["exclui_0_unidade"] and fr["media"] > 0,
                     "juiz_vs20000_ic_inf_>=-0.2": j20["ic95_unidade"][0] >= -0.2,
                     "pior_que_oficial2000_juiz_IC<0": j2["ic95_unidade"][1] < 0,
                     "guarda_tempo_<=1/3": out[f"{kde}-oficial20000"]["razao_tempo"] <= 1 / 3,
                     "guarda_rep4": media_cond(ix, kde, "repeticao_4gramas") <= media_cond(ix, "oficial20000", "repeticao_4gramas") + 0.05}
    out["criterio"] = crit
    return out


def main():
    conc, anc, pf, media = juizes()
    J = {"por_fonte": pf}
    res = {
        "meta": {"analista": "grupo geracao (rodada 1, julgamento)", "data_hora": datetime.now().astimezone().isoformat(),
                 "script": str(Path(__file__).relative_to(EXP.parent)), "bootstrap": B, "semente_rng": 20261206,
                 "notas": "IC95% percentil; 'unidade' = geração (ou doc×bloco no TF de A; par prompt×semente×continuação nos juízes); 'cluster' = reamostra prompts. Nota dos juízes = média dos 2 juízes (escala 1–5)."},
        "juizes": {"concordancia": conc, "ancoras": anc},
        "A-prompt-limpo": analise_A(J),
        "E-contexto-longo": analise_E(J),
        "B-thethe-fase-decoder": analise_Bthe(J),
        "B-reprojecao-ciclo": analise_Breproj(J),
        "D-filtro-candidatos": analise_Dfiltro(J),
        "D-densidade-sigma": analise_Ddens(J),
    }
    destino = R1 / "analise_geracao.json"
    json.dump(res, open(destino, "w"), ensure_ascii=False, indent=1)
    print("gravado", destino)


if __name__ == "__main__":
    main()
