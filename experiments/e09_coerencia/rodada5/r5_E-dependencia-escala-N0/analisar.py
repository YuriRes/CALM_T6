"""r5_E-dependencia-escala-N0: colisões sem pseudo-contagem (r4_E-cobertura) e D_n do Brier-n oficial (M/L/XL, 35 blocos × 10 sementes)."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
EXP = AQUI.parents[2]
BRIER = {"m": EXP / "CALM_T6/results/e01_piloto/brierlm_m_bs8192_bf16.json",
         "l": EXP / "_spark/calm-fila/e2_l_bs8192_s1-10.json",
         "xl": EXP / "_spark/calm-fila/e2_xl_bs8192_s1-10.json"}
COB = EXP / "_spark/calm-fila/r4_E-cobertura-escala-holdout.json"
B, SEM = 5000, 0
PARES = (("xl", "l"), ("l", "m"), ("xl", "m"))


def ic(x):
    x = np.asarray(x)[np.isfinite(x)]
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def brier():
    por = {}
    sementes = {}
    for m, f in BRIER.items():
        d = json.load(open(f))
        sementes[m] = [s["semente"] for s in d["por_semente"]]
        assert d["config"]["block_size"] == 8192 and d["config"]["n_blocos"] == 35, m
        por[m] = np.mean([np.asarray(s["por_bloco"]) for s in d["por_semente"]], axis=0)  # (35, 4)
        meta = {k: d["meta"].get(k) for k in ("data_hora", "commit_repositorio", "hardware")}
        sementes[m + "_meta"] = {**meta, "precisao": d["config"]["precisao"], "calculo": d["config"].get("calculo")}
    assert sementes["m"] == sementes["l"] == sementes["xl"]
    nb = 35
    rng = np.random.default_rng(SEM)
    idx = rng.integers(0, nb, (B, nb))

    def Dn(Bm):  # Bm (..., 4) médias sobre blocos
        return {f"D{n}": Bm[..., n - 1] / Bm[..., n - 2] / Bm[..., 0] for n in (2, 3, 4)} | \
               {f"r{n}": Bm[..., n - 1] / Bm[..., n - 2] for n in (2, 3, 4)}

    res = {"por_modelo": {}, "diferencas": {}, "media_por_bloco": {}}
    pt, bs = {}, {}
    for m in por:
        pt[m] = Dn(por[m].mean(0))
        bs[m] = Dn(por[m][idx].mean(1))
        res["por_modelo"][m] = {"brier_n_medio": por[m].mean(0).tolist(),
                                **{k: {"ponto": float(pt[m][k]), "ic95": ic(bs[m][k])} for k in pt[m]}}
        pb = por[m]
        dpb = {f"D{n}": pb[:, n - 1] / pb[:, n - 2] / pb[:, 0] for n in (2, 3, 4)}
        res["media_por_bloco"][m] = {k: {"ponto": float(v.mean()), "ic95": ic(v[idx].mean(1)), "min_bloco": float(v.min())}
                                     for k, v in dpb.items()}
    for a, b in PARES:
        res["diferencas"][f"{a}-{b}"] = {k: {"ponto": float(pt[a][k] - pt[b][k]), "ic95": ic(bs[a][k] - bs[b][k])} for k in pt[a]}
    for a, b in PARES:
        dif = {}
        for n in (2, 3, 4):
            va = np.array([por[a][:, n - 1] / por[a][:, n - 2] / por[a][:, 0]]).ravel()
            vb = np.array([por[b][:, n - 1] / por[b][:, n - 2] / por[b][:, 0]]).ravel()
            dif[f"D{n}"] = {"ponto": float((va - vb).mean()), "ic95": ic((va - vb)[idx].mean(1))}
        res["media_por_bloco"][f"dif_{a}-{b}"] = dif
    return res, sementes


def colisoes():
    d = json.load(open(COB))["resultado"]["modelos"]
    chaves = None
    X = {}
    for m in ("m", "l", "xl"):
        pp = d[m]["por_posicao"]
        k = [(l["doc"], l["j"]) for l in pp]
        chaves = k if chaves is None else chaves
        assert k == chaves, "posições diferentes entre modelos"
        X[m] = {"c4": np.array([l["c4"] for l in pp]), "c4e": np.array([l["c4_embaralhado"] for l in pp]),
                "pck": np.array([np.prod(l["ck"]) for l in pp]), "ab": np.array([l["acc_bloco"] for l in pp]),
                "pat": np.array([np.prod(l["acc_tok_k"]) for l in pp])}
    docs = np.array([c[0] for c in chaves])
    u, inv = np.unique(docs, return_inverse=True)
    rng = np.random.default_rng(SEM)
    W = np.zeros((B, len(u)))
    for r in range(B):
        np.add.at(W[r], rng.integers(0, len(u), len(u)), 1)
    S = lambda x: (float(x.sum()), W @ np.bincount(inv, weights=x, minlength=len(u)))
    metr = {"R_emb": ("c4", "c4e"), "R_verd": ("ab", "pat"), "R_prod_ck_reproducao": ("c4", "pck")}
    res = {"n_posicoes": len(chaves), "n_docs": int(len(u)), "por_modelo": {}, "razoes": {}, "contagens": {}}
    val = {}
    for nome, (a, b) in metr.items():
        for m in X:
            na, ra = S(X[m][a])
            nb_, rb = S(X[m][b])
            val[(nome, m)] = (na / nb_ if nb_ > 0 else np.nan, ra / rb)
            res["por_modelo"].setdefault(nome, {})[m] = {"ponto": val[(nome, m)][0], "ic95": ic(val[(nome, m)][1])}
        for x, y in PARES:
            res["razoes"].setdefault(nome, {})[f"{x}/{y}"] = {"ponto": val[(nome, x)][0] / val[(nome, y)][0],
                                                              "ic95": ic(val[(nome, x)][1] / val[(nome, y)][1])}
    for m in X:
        res["contagens"][m] = {"pos_acc_bloco_gt0": int((X[m]["ab"] > 0).sum()), "pos_c4_gt0": int((X[m]["c4"] > 0).sum()),
                               "pos_c4emb_gt0": int((X[m]["c4e"] > 0).sum()),
                               "fracao_soma_c4_top5_pos": float(np.sort(X[m]["c4"])[-5:].sum() / X[m]["c4"].sum()),
                               "fracao_soma_acc_bloco_top5_pos": float(np.sort(X[m]["ab"])[-5:].sum() / max(X[m]["ab"].sum(), 1e-12))}
    # sensibilidade: média por posição de log(c4/c4e) onde ambos > 0 nos 3 modelos
    ok = np.all([(X[m]["c4"] > 0) & (X[m]["c4e"] > 0) for m in X], axis=0)
    lg = {m: np.log(X[m]["c4"][ok] / X[m]["c4e"][ok]) for m in X}
    inv_ok = inv[ok]
    res["sens_log_c4_sobre_emb_ambos_pos"] = {"n": int(ok.sum())}
    for x, y in PARES:
        dd = lg[x] - lg[y]
        reps = (W @ np.bincount(inv_ok, weights=dd, minlength=len(u))) / (W @ np.bincount(inv_ok, minlength=len(u)))
        res["sens_log_c4_sobre_emb_ambos_pos"][f"{x}/{y}"] = {"razao_geom": float(np.exp(dd.mean())), "ic95": [float(np.exp(v)) for v in ic(reps)]}
    return res


def main():
    br, sem = brier()
    co = colisoes()
    exc1 = lambda r: r["ic95"][0] > 1
    exc0 = lambda r: r["ic95"][0] > 0
    xl_l_col = [k for k in ("R_emb", "R_verd") if exc1(co["razoes"][k]["xl/l"])]
    l_m_col = all(exc1(co["razoes"][k]["l/m"]) for k in ("R_emb", "R_verd"))
    xl_l_D = [f"D{n}" for n in (2, 3, 4) if exc0(br["diferencas"]["xl-l"][f"D{n}"])]
    l_m_D = all(exc0(br["diferencas"]["l-m"][f"D{n}"]) for n in (2, 3, 4))
    contem = lambda r, nulo: r["ic95"][0] <= nulo <= r["ic95"][1]
    v = {"colisoes_xl_gt_l_metricas_ic_exclui_1": xl_l_col, "colisoes_l_gt_m_todas": bool(l_m_col),
         "brier_xl_gt_l_n_ic_exclui_0": xl_l_D, "brier_l_gt_m_todos_n": bool(l_m_D),
         "xl_l_contem_nulo_nas_duas_familias": bool(all(contem(co["razoes"][k]["xl/l"], 1) for k in ("R_emb", "R_verd")) and
                                                    all(contem(br["diferencas"]["xl-l"][f"D{n}"], 0) for n in (2, 3, 4))),
         "cresce_M_L_XL_pode_ser_dito": bool(len(xl_l_col) >= 1 and len(xl_l_D) >= 1)}
    out = {"meta": {"experimento": "r5_E-dependencia-escala-N0: colisões sem pseudo-contagem + D_n do Brier-n oficial",
                    "data_hora": datetime.now().isoformat(timespec="seconds"), "fontes": {k: str(f) for k, f in BRIER.items()} | {"colisoes": str(COB)}},
           "config": {"B": B, "semente": SEM, "D_n": "(B̄_n/B̄_{n−1})/B̄_1, B̄ = média sobre 35 blocos de B_n(b) = média de 10 sementes",
                      "r_n": "B̄_n/B̄_{n−1}", "bootstrap_brier": "por bloco, pareado entre modelos", "bootstrap_colisoes": "por documento, pareado",
                      "sementes_e_meta": sem,
                      "substituicao": "c_{1:k}/c_{1:k−1} não está no JSON (só c4, c_k marginais, c4_embaralhado); usados R_emb e R_verd"},
           "brier_n": br, "colisoes": co, "veredito": v}
    (AQUI / "resultado_n0.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps({"brier_por_modelo": {m: {k: round(x["ponto"], 4) for k, x in r.items() if k != "brier_n_medio"} for m, r in br["por_modelo"].items()},
                      "brier_dif": br["diferencas"], "colisoes_modelo": co["por_modelo"], "colisoes_razoes": co["razoes"],
                      "sens": co["sens_log_c4_sobre_emb_ambos_pos"], "contagens": co["contagens"], "veredito": v}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
