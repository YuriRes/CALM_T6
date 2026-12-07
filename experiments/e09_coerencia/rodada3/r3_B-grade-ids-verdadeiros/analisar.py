"""r3_B-grade-ids-verdadeiros (N0, CPU): viés pos4 com ids verdadeiros, excesso de surpresa GPT-2 por posição e déficit
logp_CALM − logp_GPT2 por posição no bloco. Ver PLANO.md.
Uso: CALM_T6/.venv/bin/python analisar.py [--rapido] [--saida resultado_n0.json]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

AQUI = Path(__file__).resolve().parent
EXP = AQUI.parents[2]
os.environ.setdefault("HF_HOME", str(EXP.parent / "_dados" / "hf"))
sys.path.insert(0, str(AQUI))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from alinhar import surpresa_por_token_calm  # noqa: E402
from calm_t6.registro import metadados, salvar_json  # noqa: E402
from calm_t6.upstream import carregar_tokenizer  # noqa: E402

FILA = EXP / "_spark/calm-fila"
GA_PROMPTS = EXP / "_laco/rodada2/G-ancora-pythia/prompts16.json"
K, NB, N_RB = 4, 5000, 2000
PISO_RB = math.log(1 / (2 * N_RB))


# ------------------------------------------------------------------ (1) contagens de ' the' por posição
def cont_texto(blocos, the_id):
    the, tot = np.zeros(4), np.zeros(4)
    for b in blocos:
        if len(b) != K:
            continue
        for k, t in enumerate(b):
            tot[k] += 1
            the[k] += t == the_id
    return np.concatenate([the, tot])


def blocos_de(tokens):
    n = len(tokens) - len(tokens) % K
    return [tokens[i:i + K] for i in range(0, n, K)]


def R_de(v):
    p = v[:4] / np.maximum(v[4:], 1)
    m = p[:3].mean()
    return p[3] / m if m > 0 else np.nan


def boot_hier(clusters, nb=NB, semente=0):
    """clusters: lista de arrays (n_textos, 8). Reamostra clusters e, dentro, textos. Devolve somas (nb, 8)."""
    rng = np.random.default_rng(semente)
    out = np.zeros((nb, 8))
    nc = len(clusters)
    for r in range(nb):
        s = np.zeros(8)
        for c in rng.integers(0, nc, nc):
            X = clusters[c]
            s += X[rng.integers(0, len(X), len(X))].sum(0)
        out[r] = s
    return out


def R_boot(somas):
    p = somas[:, :4] / np.maximum(somas[:, 4:], 1)
    return p[:, 3] / p[:, :3].mean(1)


def descrever_R(clusters, semente=0):
    tot = np.concatenate(clusters).sum(0)
    rb = R_boot(boot_hier(clusters, semente=semente))
    p = tot[:4] / np.maximum(tot[4:], 1)
    return {"n_clusters": len(clusters), "n_textos": int(sum(len(c) for c in clusters)), "tokens_por_posicao": tot[4:].tolist(),
            "p_the": p.tolist(), "R": float(R_de(tot)), "ic95_R": [float(np.nanpercentile(rb, 2.5)), float(np.nanpercentile(rb, 97.5))],
            "max_sobre_min": float(p.max() / p.min()) if p.min() > 0 else None}, rb


def ic(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rapido", action="store_true")
    ap.add_argument("--saida", default=str(AQUI / "resultado_n0.json"))
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    t0 = time.time()
    tc = carregar_tokenizer("m")
    the_id = tc(" the", add_special_tokens=False).input_ids[0]
    gb = {e: json.loads((FILA / f"r2_G-busca-x-modelo-v2_{e}.json").read_text()) for e in ("m", "l", "xl")}
    if args.rapido:
        for e in gb:
            gb[e]["textos"] = gb[e]["textos"][:4]
    saida = {"meta": metadados("r3 B-grade-ids-verdadeiros N0: viés pos4 (ids verdadeiros), surpresa GPT-2 e déficit por posição",
                               id="r3_B-grade-ids-verdadeiros"),
             "config": {"the_id": the_id, "K": K, "bootstrap": f"hierárquico prompt→texto, {NB} réplicas",
                        "piso_rb": f"log(1/(2N)), N={N_RB} = {PISO_RB:.3f}",
                        "surpresa_gpt2": "gpt2 (124M) CPU; texto = decode(prompt+cont) clean_up=False; BOS na frente; "
                                         "surpresa distribuída aos tokens do CALM por sobreposição de caracteres",
                        "rapido": args.rapido},
             "conferencias": {}}

    # ---- conferências de grade
    conf = {"g_busca_prompt_128_mod4": {e: sorted({len(t["prompt_ids"]) % K for t in gb[e]["textos"]}) for e in gb}}
    pr16 = {x["prompt_id"]: x for x in json.loads(GA_PROMPTS.read_text())["itens"]}
    conf["prompts16_n_tokens_mod4"] = sorted({x["n_tokens_prompt"] % K for x in pr16.values()})
    saida["conferencias"] = conf

    # ================= (1) viés pos4
    def clusters_gbusca(e, vs, so_validas=True):
        cl = []
        for t in gb[e]["textos"]:
            X = [cont_texto(blocos_de(t["continuacoes"][v]["tokens"]), the_id) for v in vs
                 if (t["continuacoes"][v]["valida"] or not so_validas) and len(t["continuacoes"][v]["tokens"]) == 64]
            if X:
                cl.append(np.array(X))
        return cl

    def clusters_geracoes(arq, cond, campo_cond="condicao", usar_blocos=True, filtro=None):
        d = json.loads((FILA / arq).read_text())
        por = defaultdict(list)
        for g in d["geracoes"] if "geracoes" in d else d["textos"]:
            if g.get(campo_cond) != cond or (filtro and not filtro(g)):
                continue
            bl = g["blocos"] if (usar_blocos and "blocos" in g) else blocos_de(g["tokens"])
            por[g["prompt_id"]].append(cont_texto(bl, the_id))
        return {p: np.array(v) for p, v in por.items()}

    r1 = {}
    boots = {}
    T1 = ["T1_s0", "T1_s1", "T1_s2"]
    for e in ("m", "l", "xl"):
        r1[f"T1_{e}"], boots[f"T1_{e}"] = descrever_R(clusters_gbusca(e, T1), semente=1)
    r1["humano_gbusca"], boots["humano_gbusca"] = descrever_R(clusters_gbusca("m", ["humano"]), semente=2)
    r1["embaralhado_gbusca"], _ = descrever_R(clusters_gbusca("m", ["embaralhado"]), semente=3)
    # votação
    fontes_vot_m = {"G-ancora_calm_m": ("r2_G-ancora-pythia.json", "calm_m"),
                    "D-centroide_oficial": ("r2_D-centroide-medoide.json", "oficial"),
                    "r1_B-thethe_oficial": ("r1_B-thethe-fase-decoder.json", "oficial"),
                    "r1_D-filtro_oficial": ("r1_D-filtro-candidatos.json", "oficial"),
                    "E-cascata_calm_t05": ("r2_E-cascata-controle.json", "calm_t05")}
    cl_vot_m = {}
    for nome, (arq, cond) in fontes_vot_m.items():
        campo = "contexto" if "E-cascata" in nome else "condicao"
        c = clusters_geracoes(arq, cond, campo)
        cl_vot_m[nome] = c
        r1[f"vot_m_{nome}"], _ = descrever_R(list(c.values()), semente=4)
    # agregado M: cluster = (fonte_prompts, prompt_id); G-ancora e D-centroide compartilham prompts16
    agreg = defaultdict(list)
    for nome, c in cl_vot_m.items():
        fam = "p16" if nome in ("G-ancora_calm_m", "D-centroide_oficial") else nome
        for p, X in c.items():
            agreg[(fam, p)].append(X)
    cl_agreg = [np.concatenate(v) for v in agreg.values()]
    r1["vot_m_agregado"], boots["vot_m"] = descrever_R(cl_agreg, semente=5)
    c_xl = clusters_geracoes("r2_G-ancora-pythia.json", "calm_xl")
    r1["vot_xl_G-ancora"], boots["vot_xl"] = descrever_R(list(c_xl.values()), semente=6)
    r1["vot_m_G-ancora_mesma_execucao"], boots["vot_m_ga"] = descrever_R(list(cl_vot_m["G-ancora_calm_m"].values()), semente=7)
    # humanos na grade dos prompts16 (D-centroide 'humanos', ids verdadeiros)
    dd = json.loads((FILA / "r2_D-centroide-medoide.json").read_text())
    hum16 = [np.array([cont_texto(blocos_de(h["tokens"]), the_id)]) for h in dd["humanos"]]
    r1["humano_prompts16"], boots["humano_p16"] = descrever_R(hum16, semente=8)
    # CALM T=1 sem loop (rejeição) do E-cascata: não é T=1 puro, só relato
    r1["E-cascata_calm_t1_semloop (rejeicao, nao puro)"], _ = descrever_R(
        list(clusters_geracoes("r2_E-cascata-controle.json", "calm_t1_semloop", "contexto").values()), semente=9)

    # razões
    # pareado por prompt (mesmos 32 prompts nas 3 escalas, T=1)
    def boot_pareado_T1(ea, eb, semente=11):
        rng = np.random.default_rng(semente)
        ca, cb = clusters_gbusca(ea, T1), clusters_gbusca(eb, T1)
        ida = [t["prompt_id"] for t in gb[ea]["textos"]]
        assert ida == [t["prompt_id"] for t in gb[eb]["textos"]]
        out = []
        n = len(ca)
        if len(ca) != len(cb):
            return None
        for _ in range(NB):
            idx = rng.integers(0, n, n)
            sa = sum(ca[i][rng.integers(0, len(ca[i]), len(ca[i]))].sum(0) for i in idx)
            sb = sum(cb[i][rng.integers(0, len(cb[i]), len(cb[i]))].sum(0) for i in idx)
            out.append(R_de(sa) / R_de(sb))
        return np.array(out)

    raz = {}
    for a, b in (("xl", "m"), ("l", "m")):
        q = boot_pareado_T1(a, b)
        raz[f"R_T1_{a}/R_T1_{b}"] = {"pontual": r1[f"T1_{a}"]["R"] / r1[f"T1_{b}"]["R"], "ic95_pareado_prompt": ic(q)}
    for nome, num, den in (("R_vot_m/R_T1_m", "vot_m", "T1_m"), ("R_vot_m_G-ancora/R_T1_m", "vot_m_ga", "T1_m"),
                           ("R_vot_xl/R_T1_xl", "vot_xl", "T1_xl"), ("R_vot_xl/R_vot_m_G-ancora", "vot_xl", "vot_m_ga")):
        pn = {"vot_m": r1["vot_m_agregado"]["R"], "vot_m_ga": r1["vot_m_G-ancora_mesma_execucao"]["R"],
              "vot_xl": r1["vot_xl_G-ancora"]["R"], "T1_m": r1["T1_m"]["R"], "T1_xl": r1["T1_xl"]["R"]}
        raz[nome] = {"pontual": pn[num] / pn[den], "ic95_boot_independente": ic(boots[num] / boots[den])}
    # vot_xl / vot_m G-ancora: mesmos prompts16 -> pareado
    rng = np.random.default_rng(13)
    pids = sorted(set(c_xl) & set(cl_vot_m["G-ancora_calm_m"]))
    q = []
    for _ in range(NB):
        idx = rng.integers(0, len(pids), len(pids))
        sa = sum(c_xl[pids[i]][rng.integers(0, len(c_xl[pids[i]]), len(c_xl[pids[i]]))].sum(0) for i in idx)
        cm = cl_vot_m["G-ancora_calm_m"]
        sb = sum(cm[pids[i]][rng.integers(0, len(cm[pids[i]]), len(cm[pids[i]]))].sum(0) for i in idx)
        q.append(R_de(sa) / R_de(sb))
    raz["R_vot_xl/R_vot_m_G-ancora"]["ic95_pareado_prompt"] = ic(q)
    saida["vies_pos4"] = {"por_fonte": r1, "razoes": raz}
    print(json.dumps({k: (round(v["R"], 3), np.round(v["ic95_R"], 3).tolist()) for k, v in r1.items()}, indent=0), flush=True)
    print(json.dumps(raz, indent=0), flush=True)

    # ================= (2) e (3): GPT-2 por token do CALM
    tl = AutoTokenizer.from_pretrained("gpt2")
    lm = AutoModelForCausalLM.from_pretrained("gpt2", torch_dtype=torch.float32).eval()
    cache = {}

    def sur(pids, toks):
        key = (tuple(pids), tuple(toks))
        if key not in cache:
            cache[key] = surpresa_por_token_calm(lm, tl, tc, pids, toks)
        return cache[key]

    VARS = ["humano", "humano_S2", "T1_s0", "T1_s1", "T1_s2", "embaralhado", "pythia_T05"]
    reg = {}   # reg[e][prompt_id][v] = dict(sur(64), alinh(64), logp_rb(64), valida)
    for e in ("m", "l", "xl"):
        reg[e] = {}
        for t in gb[e]["textos"]:
            reg[e][t["prompt_id"]] = {}
            for v in VARS:
                c = t["continuacoes"][v]
                if len(c["tokens"]) != 64:
                    continue
                r = sur(t["prompt_ids"], c["tokens"])
                reg[e][t["prompt_id"]][v] = {"sur": r["surpresa"], "alinh": r["alinhado"],
                                             "logp_rb": np.array(c["logp_rb_por_token"], float) if c.get("logp_rb_por_token") else None,
                                             "valida": bool(c["valida"])}
            print(f"[gpt2] {e} prompt {t['prompt_id']} ({time.time() - t0:.0f}s, cache {len(cache)})", flush=True)

    pos = np.arange(64) % K

    def media_pos(x, mask=None):
        out = np.full(4, np.nan)
        for k in range(4):
            m = pos == k if mask is None else (pos == k) & mask
            if m.any():
                out[k] = x[m].mean()
        return out

    # ---- (2) excesso de surpresa por posição
    def excesso(e, variantes, so_alinhados=False, semente=21):
        P = sorted(reg[e])
        por_p = []   # (prompt) -> array (n_textos, 4) excesso
        for p in P:
            h = reg[e][p].get("humano")
            if h is None:
                continue
            mh = media_pos(h["sur"], h["alinh"] if so_alinhados else None)
            X = []
            for v in variantes:
                c = reg[e][p].get(v)
                if c is None or not c["valida"]:
                    continue
                X.append(media_pos(c["sur"], c["alinh"] if so_alinhados else None) - mh)
            if X:
                por_p.append(np.array(X))
        tot = np.concatenate(por_p)

        def resumo_de(lista):
            m = np.nanmean(np.stack([x.mean(0) for x in lista]), 0)
            return m, np.nanmean(m[1:]) - m[0]

        m, D = resumo_de(por_p)
        rng = np.random.default_rng(semente)
        Db, Mb = [], []
        for _ in range(2000):
            amostra = [por_p[i][rng.integers(0, len(por_p[i]), len(por_p[i]))] for i in rng.integers(0, len(por_p), len(por_p))]
            mb, db = resumo_de(amostra)
            Db.append(db); Mb.append(mb)
        Mb = np.array(Mb)
        return {"n_prompts": len(por_p), "n_textos": int(len(tot)), "excesso_por_posicao": m.tolist(),
                "ic95_excesso_por_posicao": [ic(Mb[:, k]) for k in range(4)],
                "D_pos234_menos_pos1": float(D), "ic95_D": ic(Db)}

    exc = {}
    for e in ("m", "l", "xl"):
        exc[e] = {"T1": excesso(e, T1), "T1_so_alinhados": excesso(e, T1, True),
                  "embaralhado_teto": excesso(e, ["embaralhado"]), "pythia_T05": excesso(e, ["pythia_T05"]),
                  "humano_S2_controle": excesso(e, ["humano_S2"])}
    # surpresa absoluta por posição (humano e T1, M)
    abs_pos = {}
    for v in ("humano", "T1_s0", "embaralhado", "pythia_T05"):
        abs_pos[v] = np.nanmean([media_pos(reg["m"][p][v]["sur"]) for p in reg["m"] if v in reg["m"][p]], 0).tolist()
    saida["excesso_surpresa"] = {"por_escala": exc, "surpresa_media_por_posicao_m": abs_pos,
                                 "fracao_tokens_alinhados_m": {v: float(np.mean([reg["m"][p][v]["alinh"].mean() for p in reg["m"] if v in reg["m"][p]]))
                                                               for v in ("humano", "T1_s0")}}
    print(json.dumps({e: {k: (round(x["D_pos234_menos_pos1"], 3), np.round(x["ic95_D"], 3).tolist()) for k, x in exc[e].items()} for e in exc}, indent=0), flush=True)

    # ---- (3) déficit logp_CALM − logp_GPT2 por posição no humano
    def deficit_por_prompt(e, versoes=("humano", "humano_S2"), acima_piso=True):
        out = {}
        for p in sorted(reg[e]):
            h = reg[e][p].get("humano")
            if h is None:
                continue
            lps = [reg[e][p][v]["logp_rb"] for v in versoes if v in reg[e][p] and reg[e][p][v]["logp_rb"] is not None]
            if not lps:
                continue
            lp = np.mean(lps, 0)
            d = lp - (-h["sur"])
            mask = (lp > PISO_RB) if acima_piso else None
            out[p] = (media_pos(d, mask), media_pos((lp <= PISO_RB).astype(float)))
        return out

    def incl(m):
        k = np.arange(1, 5)
        ok = ~np.isnan(m)
        return float(np.polyfit(k[ok], m[ok], 1)[0]) if ok.sum() >= 2 else np.nan

    defi = {}
    dpp = {}
    for e in ("m", "l", "xl"):
        for nome, kw in (("acima_piso", {"acima_piso": True}), ("todos", {"acima_piso": False}),
                         ("S1_acima_piso", {"versoes": ("humano",)}), ("S2_acima_piso", {"versoes": ("humano_S2",)})):
            dpp[(e, nome)] = deficit_por_prompt(e, **kw)
    P = sorted(set(dpp[("m", "acima_piso")]) & set(dpp[("xl", "acima_piso")]) & set(dpp[("l", "acima_piso")]))
    rng = np.random.default_rng(31)
    B = [rng.integers(0, len(P), len(P)) for _ in range(NB)]
    for e in ("m", "l", "xl"):
        defi[e] = {}
        for nome in ("acima_piso", "todos", "S1_acima_piso", "S2_acima_piso"):
            M = np.array([dpp[(e, nome)][p][0] for p in P])
            F = np.array([dpp[(e, nome)][p][1] for p in P])
            m = np.nanmean(M, 0)
            ib = [incl(np.nanmean(M[b], 0)) for b in B]
            defi[e][nome] = {"deficit_por_posicao": m.tolist(), "inclinacao_nat_por_posicao": incl(m), "ic95_inclinacao": ic(ib),
                             "fracao_no_piso_por_posicao": np.nanmean(F, 0).tolist(), "n_prompts": len(P)}
    razoes_incl = {}
    for a in ("xl", "l"):
        Ma = np.array([dpp[(a, "acima_piso")][p][0] for p in P])
        Mm = np.array([dpp[("m", "acima_piso")][p][0] for p in P])
        q = [incl(np.nanmean(Ma[b], 0)) / incl(np.nanmean(Mm[b], 0)) for b in B]
        razoes_incl[f"inclinacao_{a}/inclinacao_m"] = {"pontual": defi[a]["acima_piso"]["inclinacao_nat_por_posicao"] /
                                                      defi["m"]["acima_piso"]["inclinacao_nat_por_posicao"], "ic95_pareado": ic(q)}
    reprod = {e: abs(defi[e]["S1_acima_piso"]["inclinacao_nat_por_posicao"] - defi[e]["S2_acima_piso"]["inclinacao_nat_por_posicao"])
              for e in defi}
    saida["deficit_por_posicao"] = {"por_escala": defi, "razoes": razoes_incl, "abs_dif_inclinacao_S1_S2": reprod}
    print(json.dumps({e: {k: (np.round(v["deficit_por_posicao"], 3).tolist(), round(v["inclinacao_nat_por_posicao"], 3),
                              np.round(v["ic95_inclinacao"], 3).tolist()) for k, v in defi[e].items()} for e in defi}, indent=0))
    print(json.dumps(razoes_incl, indent=0), flush=True)

    # ================= previsões
    pv = {}
    pv["1a_R_T1_ge_1_3_ic_exclui_1"] = {e: {"R": r1[f"T1_{e}"]["R"], "ic95": r1[f"T1_{e}"]["ic95_R"],
                                            "cumpre": r1[f"T1_{e}"]["R"] >= 1.3 and r1[f"T1_{e}"]["ic95_R"][0] > 1} for e in ("m", "l", "xl")}
    x = raz["R_vot_m/R_T1_m"]
    pv["1b_Rvot_RT1_m_ge_1_5_ic_exclui_1"] = {**x, "cumpre": x["pontual"] >= 1.5 and x["ic95_boot_independente"][0] > 1}
    x = raz["R_T1_xl/R_T1_m"]
    pv["1c_R_xl_R_m_ic_contem_1"] = {**x, "cumpre": x["ic95_pareado_prompt"][0] <= 1 <= x["ic95_pareado_prompt"][1]}
    x = exc["m"]["T1"]
    pv["2_D_m_ge_0_3_ic_exclui_0"] = {"D": x["D_pos234_menos_pos1"], "ic95": x["ic95_D"],
                                      "cumpre": x["D_pos234_menos_pos1"] >= 0.3 and x["ic95_D"][0] > 0}
    x = defi["m"]["acima_piso"]
    y = razoes_incl["inclinacao_xl/inclinacao_m"]
    pv["3a_inclinacao_m_le_menos_0_3"] = {"inclinacao": x["inclinacao_nat_por_posicao"], "ic95": x["ic95_inclinacao"],
                                          "cumpre": x["inclinacao_nat_por_posicao"] <= -0.3 and x["ic95_inclinacao"][1] < 0}
    pv["3b_xl_encolhe_ge_30pc"] = {**y, "cumpre": y["pontual"] <= 0.7 and y["ic95_pareado"][1] < 1}
    saida["previsoes"] = pv
    saida["guardas"] = {"humano_R_gbusca": r1["humano_gbusca"], "humano_R_prompts16": r1["humano_prompts16"],
                        "embaralhado_R_igual_humano": abs(r1["embaralhado_gbusca"]["R"] - r1["humano_gbusca"]["R"]) < 1e-9,
                        "reprodutibilidade_S1_S2_lt_0_1": {e: v < 0.1 for e, v in reprod.items()},
                        "fracao_piso_rb_por_posicao_m": defi["m"]["todos"]["fracao_no_piso_por_posicao"]}
    saida["segundos"] = time.time() - t0
    print(json.dumps(pv, indent=1, ensure_ascii=False))
    salvar_json(Path(args.saida), saida)
    print("salvo em", args.saida)


if __name__ == "__main__":
    main()
