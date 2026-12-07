"""r5_C-perfil-vazamento-N0 — (i) entropia × vazamento, (ii) c4/Brier × vazamento, (iii) identidade de colisão R = acc/c4.

N0 (CPU). Ver PLANO.md (registrado antes). Uso (de experimentos/_laco):
  python3 rodada5/r5_C-perfil-vazamento-N0/analisar.py --saida rodada5/r5_C-perfil-vazamento-N0/resultado_n0.json [--B 5000]
          [--nativo fila_ou_spark/r5_G-pontuador-nativo.json]   # habilita o placebo A×B
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

AQUI = Path(__file__).resolve().parent
LACO = AQUI.parents[1]
EXP = LACO.parent
F_VAZ = LACO / "fila3050/saidas/r4_C-vazamento-reverso.json"
F_XL = EXP / "_spark/calm-fila/r3_E-escala-cabeca-XL.json"
F_M = EXP / "_spark/calm-fila/r3_C-calibracao-orcamento-M.json"
F_COB = EXP / "_spark/calm-fila/r4_E-cobertura-escala-holdout.json"
F_COB_LM = LACO / "fila3050/saidas/r4_E-cobertura-escala-holdout_lm.json"
N_CALM = 2000


def spearman(x, y):
    rx, ry = rankdata(x), rankdata(y)
    rx, ry = rx - rx.mean(), ry - ry.mean()
    d = np.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    return float((rx * ry).sum() / d) if d > 0 else float("nan")


def parcial(x, y, z):
    """Spearman parcial por resíduos de posto (regressão linear dos postos de x e y nos postos de z)."""
    rx, ry, rz = rankdata(x), rankdata(y), rankdata(z)
    A = np.c_[np.ones(len(rz)), rz]
    ex = rx - A @ np.linalg.lstsq(A, rx, rcond=None)[0]
    ey = ry - A @ np.linalg.lstsq(A, ry, rcond=None)[0]
    return float(np.corrcoef(ex, ey)[0, 1])


class Boot:
    def __init__(self, docs, B, semente=0):
        self.docs = np.asarray(docs)
        self.ud = np.unique(self.docs)
        self.idx = {d: np.where(self.docs == d)[0] for d in self.ud}
        rng = np.random.default_rng(semente)
        self.amostras = [np.concatenate([self.idx[d] for d in rng.choice(self.ud, len(self.ud))]) for _ in range(B)]

    def ic(self, f):
        """f(índices) -> escalar."""
        pt = f(np.arange(len(self.docs)))
        reps = np.array([f(ii) for ii in self.amostras], dtype=np.float64)
        r = reps[np.isfinite(reps)]
        return {"ponto": float(pt), "ic95": [float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))] if len(r) else [None, None],
                "replicas_invalidas": int((~np.isfinite(reps)).sum())}


def parte_i_ii(V, xl, mm, B, nativo):
    por = V["por_posicao"]
    chave = lambda p: (int(p["doc"]), int(p["j"]))
    f = lambda p, k: np.nan if p.get(k) is None else float(p[k])
    docs = np.array([int(p["doc"]) for p in por])
    est = np.array([p["estrato"] for p in por])
    mxl, mm_, mpy, mg2 = (np.array([f(p, k) for p in por]) for k in ("med_xl", "med_m", "med_pythia410m", "med_gpt2medium"))
    oov_xl = np.array([p["oov_xl"][0] / max(p["oov_xl"][1], 1) for p in por])
    c4x = np.array([xl[chave(p)]["c4"] for p in por])
    accx = np.array([xl[chave(p)]["acc_bloco"] for p in por])
    c4m = np.array([mm[chave(p)]["c4"] if chave(p) in mm else np.nan for p in por])
    accm = np.array([mm[chave(p)]["acc_bloco"] if chave(p) in mm else np.nan for p in por])
    H = -mg2
    vaz = mpy - mxl
    vazm = mpy - mm_
    out = {}
    # ---------------- (i)
    ab = (est == "aberta") & np.isfinite(H) & np.isfinite(vaz) & np.isfinite(vazm)
    ia = np.where(ab)[0]
    bt = Boot(docs[ia], B)
    Ha, va, vma, oa = H[ia], vaz[ia], vazm[ia], oov_xl[ia]
    q = rankdata(Ha) / len(Ha)
    quint = np.minimum((q * 5 - 1e-9).astype(int), 4)
    rho = bt.ic(lambda ii: spearman(Ha[ii], va[ii]))
    rho_m = bt.ic(lambda ii: spearman(Ha[ii], vma[ii]))
    q_baixo = bt.ic(lambda ii: float(np.mean(va[ii][quint[ii] == 0])) if (quint[ii] == 0).any() else np.nan)
    por_quintil = {f"Q{k + 1}": {"n": int((quint == k).sum()), "H_media": float(Ha[quint == k].mean()),
                                 "vaz_xl_media": float(va[quint == k].mean()), "vaz_m_media": float(vma[quint == k].mean())}
                   for k in range(5)}
    baixo_oov = oa <= np.median(oa)
    ib = np.where(baixo_oov)[0]
    guarda_oov = {"rho_parcial_dado_oov_xl": parcial(Ha, va, oa),
                  "rho_subconjunto_oov_le_mediana": spearman(Ha[ib], va[ib]), "n_subconjunto": int(len(ib)),
                  "posicoes_com_oov_xl_zero": int((oa == 0).sum()),
                  "rho_oov_zero": spearman(Ha[oa == 0], va[oa == 0]) if (oa == 0).sum() >= 20 else None}
    placebo = {"status": "pendente: o JSON da R4 só guarda a mediana por posição (sem log p por amostra da Pythia)"}
    if nativo:
        N = json.load(open(nativo))
        amo = {(int(r["doc"]), int(r["j"])): r for r in N.get("por_posicao", [])
               if r.get("lp_pythia1b_por_amostra", {}).get("pythia410m")}
        pa, pb, hh, dd = [], [], [], []
        rng = np.random.default_rng(0)
        for i in ia:
            k = chave(por[i])
            if k not in amo:
                continue
            lp = np.asarray(amo[k]["lp_pythia1b_por_amostra"]["pythia410m"], dtype=float)
            if len(lp) < 16:
                continue
            perm = rng.permutation(len(lp))
            a, b = lp[perm[: len(lp) // 2]], lp[perm[len(lp) // 2:]]
            pa.append(np.median(a)); pb.append(np.median(b)); hh.append(H[i]); dd.append(docs[i])
        if len(hh) >= 30:
            pa, pb, hh = np.array(pa), np.array(pb), np.array(hh)
            bp = Boot(np.array(dd), B)
            placebo = {"status": "calculado (metades aleatórias das amostras Pythia-410m regeradas no r5_G-pontuador-nativo)",
                       "n": int(len(hh)), "rho_H_x_medA_menos_medB": bp.ic(lambda ii: spearman(hh[ii], (pa - pb)[ii])),
                       "nota": "as amostras Pythia do r5_G são regeradas na Spark (não as da R4); H continua o da R4"}
            placebo["guarda_abs_rho_lt_0_1"] = bool(abs(placebo["rho_H_x_medA_menos_medB"]["ponto"]) < 0.1)
        else:
            placebo = {"status": f"JSON nativo sem amostras por posição suficientes ({len(hh)})"}
    r, qb = rho["ponto"], q_baixo["ponto"]
    if r >= 0.30 and rho["ic95"][0] > 0 and qb <= 5:
        cls = "PONTE"
    elif abs(r) < 0.15 and qb >= 15:
        cls = "PISO"
    elif r <= -0.15:
        cls = "MODO_ERRADO"
    else:
        cls = "intermediario"
    out["i_entropia_x_vazamento"] = {
        "n_posicoes": int(len(ia)), "n_documentos": int(len(np.unique(docs[ia]))),
        "H_def": "−mediana log p Pythia-1b das 64 amostras do GPT-2-medium (R4)",
        "vaz_def": "med_pythia410m − med_xl (nats/bloco; positivo = XL pior)",
        "vaz_xl_media": float(va.mean()), "vaz_m_media": float(vma.mean()),
        "spearman_H_vaz_xl": rho, "spearman_H_vaz_m_replica": rho_m,
        "vaz_xl_quintil_menor_H": q_baixo, "por_quintil": por_quintil,
        "guarda_oov": guarda_oov, "placebo": placebo, "classe": cls,
        "pode_promover": bool(cls == "PONTE" and placebo.get("guarda_abs_rho_lt_0_1", False))}
    # ---------------- (ii)
    res_ii = {}
    for nome, m in (("todas_500", np.isfinite(vaz)), ("abertas", np.isfinite(vaz) & (est == "aberta"))):
        ii0 = np.where(m)[0]
        b2 = Boot(docs[ii0], B)
        v2, c2, a2 = vaz[ii0], c4x[ii0], accx[ii0]
        br = 2 * a2 - c2
        z = c2 == 0
        res_ii[nome] = {"n": int(len(ii0)), "n_c4_zero": int(z.sum()),
                        "spearman_c4xl_vaz": b2.ic(lambda ii: spearman(c2[ii], v2[ii])),
                        "spearman_brier4xl_vaz": b2.ic(lambda ii: spearman(br[ii], v2[ii])),
                        "spearman_accxl_vaz": b2.ic(lambda ii: spearman(a2[ii], v2[ii])),
                        "dp_global": float(v2.std(ddof=1)), "dp_c4_zero": float(v2[z].std(ddof=1)) if z.sum() > 2 else None,
                        "razao_dp_c4zero_sobre_global": b2.ic(lambda ii: float(v2[ii][z[ii]].std(ddof=1) / v2[ii].std(ddof=1))
                                                              if z[ii].sum() > 2 else np.nan)}
        if np.isfinite(c4m[ii0]).all():
            vm2 = vazm[ii0]
            okm = np.isfinite(vm2)
            res_ii[nome]["replica_m_spearman_c4m_vazm"] = spearman(c4m[ii0][okm], vm2[okm])
    p = res_ii["todas_500"]
    res_ii["previsao"] = {"abs_rho_c4_lt_0_3": bool(abs(p["spearman_c4xl_vaz"]["ponto"]) < 0.3),
                          "dp_condicional_ge_0_8_global": bool(p["razao_dp_c4zero_sobre_global"]["ponto"] >= 0.8)}
    res_ii["registra_brier_acc_nao_julgam_N3"] = bool(abs(p["spearman_c4xl_vaz"]["ponto"]) < 0.3)
    out["ii_c4_brier_x_vazamento"] = res_ii
    return out


def parte_iii(C, L, B, semente=0):
    mods = [m for m in ("m", "l", "xl") if m in C["resultado"]["modelos"]]
    por = {m: {(int(l["doc"]), int(l["j"])): l for l in C["resultado"]["modelos"][m]["por_posicao"]} for m in mods}
    lmp = {(int(l["doc"]), int(l["j"])): l for l in L["por_posicao"]}

    def lm(k, nome):
        x = lmp[k][nome]
        return x if isinstance(x, dict) else json.loads(x.replace("'", '"'))
    chaves = sorted(k for k in set.intersection(*[set(por[m]) for m in mods]) & set(lmp)
                    if lm(k, "pythia410m")["n_validas"] >= 2 and lm(k, "gpt2medium")["n_validas"] >= 2)
    docs = np.array([k[0] for k in chaves])
    A = {}
    for m in mods:
        A[m] = {"acc": np.array([por[m][k]["acc_bloco"] for k in chaves]), "c4": np.array([por[m][k]["c4"] for k in chaves]),
                "accmarg": np.array([np.prod(por[m][k]["acc_tok_k"]) for k in chaves]),
                "c4e": np.array([por[m][k]["c4_embaralhado"] for k in chaves])}
        A[m]["K"] = np.rint(A[m]["acc"] * N_CALM).astype(int)
    for nome, pre in (("pythia410m", "py"), ("gpt2medium", "g2")):
        o = [lm(k, nome) for k in chaves]
        A[pre] = {"acc": np.array([x["p_hat_bloco_verdadeiro"] for x in o], float), "c4": np.array([x["c4"] for x in o], float),
                  "accmarg": np.array([np.prod(x["p_hat_tok_k"]) for x in o], float),
                  "c4e": np.array([x["c4_embaralhado"] for x in o], float), "n": np.array([x["n_validas"] for x in o], float)}
    # estratos: tercis de posto do c4 do GPT-2-medium, empates por sorteio fixo
    rng0 = np.random.default_rng(semente)
    ordem = np.lexsort((rng0.random(len(chaves)), A["g2"]["c4"]))
    terc = np.empty(len(chaves), int)
    terc[ordem] = np.minimum((np.arange(len(chaves)) * 3) // len(chaves), 2)
    nsub = int(np.median(A["py"]["n"]))
    rng = np.random.default_rng(semente + 1)
    ud = np.unique(docs)
    idx = {d: np.where(docs == d)[0] for d in ud}

    def Rs(ii, accsub):
        r = {}
        for m in mods + ["py", "g2"]:
            acc = accsub[m] if m in accsub else A[m]["acc"]
            r[m] = acc[ii].sum() / A[m]["c4"][ii].sum() if A[m]["c4"][ii].sum() > 0 else np.nan
            r[m + "_marg"] = A[m]["accmarg"][ii].sum() / A[m]["c4e"][ii].sum() if A[m]["c4e"][ii].sum() > 0 else np.nan
        return r

    def subamostra():
        return {m: rng.hypergeometric(A[m]["K"], N_CALM - A[m]["K"], nsub) / nsub for m in mods}
    todos = np.arange(len(chaves))
    pt_full = Rs(todos, {})
    pt_sub = Rs(todos, subamostra())
    reps = []
    for _ in range(B):
        ii = np.concatenate([idx[d] for d in rng.choice(ud, len(ud))])
        reps.append(Rs(ii, subamostra()))

    def ic(f):
        v = np.array([f(r) for r in reps], float)
        v = v[np.isfinite(v)]
        return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else [None, None]
    res = {"n_posicoes": len(chaves), "n_documentos": int(len(ud)), "n_subamostra_calm": nsub,
           "nota_estimador": "R = Σacc/Σc4 (razão de somas). CALM: acertos subamostrados ~ Hipergeom(K,2000,n_sub) em cada réplica; "
                             "c4 do CALM = estimador U com N=2000 (não viesado sob subamostragem; só a variância muda). "
                             "LMs: p̂ e c4 U com n_validas (~128).",
           "R_pontual_sem_subamostra": {k: float(v) for k, v in pt_full.items()},
           "R_pontual_com_subamostra": {k: float(v) for k, v in pt_sub.items()},
           "R_ic95": {k: ic(lambda r, k=k: r[k]) for k in pt_full},
           "R_xl_sobre_R_py": {"ponto": float(pt_full["xl"] / pt_full["py"]), "ic95": ic(lambda r: r["xl"] / r["py"])},
           "R_xl_sobre_R_m": {"ponto": float(pt_full["xl"] / pt_full["m"]), "ic95": ic(lambda r: r["xl"] / r["m"])},
           "R_marg_xl_sobre_R_marg_py": {"ponto": float(pt_full["xl_marg"] / pt_full["py_marg"]),
                                         "ic95": ic(lambda r: r["xl_marg"] / r["py_marg"])}}
    res["por_tercil_c4_gpt2m"] = {}
    for t in range(3):
        ii = np.where(terc == t)[0]
        r = Rs(ii, {})
        res["por_tercil_c4_gpt2m"][f"T{t + 1}"] = {"n": int(len(ii)), "c4_g2m_faixa": [float(A["g2"]["c4"][ii].min()), float(A["g2"]["c4"][ii].max())],
                                                   **{k: (None if not np.isfinite(v) else float(v)) for k, v in r.items()}}
    x = res["R_xl_sobre_R_py"]
    res["previsao"] = {"R_xl_le_0_5": bool(pt_full["xl"] <= 0.5), "R_py_em_0_7_1_4": bool(0.7 <= pt_full["py"] <= 1.4),
                       "R_xl_sobre_R_py_le_0_6_ic_exclui_1": bool(x["ponto"] <= 0.6 and x["ic95"][1] < 1),
                       "R_xl_sobre_R_m_gt_1": bool(res["R_xl_sobre_R_m"]["ponto"] > 1)}
    res["promove_frase_slide"] = bool(x["ic95"][1] < 1 or x["ic95"][0] > 1)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--saida", default=str(AQUI / "resultado_n0.json"))
    ap.add_argument("--B", type=int, default=5000)
    ap.add_argument("--nativo", default=None)
    a = ap.parse_args()
    t0 = time.time()
    V = json.load(open(F_VAZ))
    xl = {(int(l["doc"]), int(l["j"])): l for l in json.load(open(F_XL))["por_posicao"]}
    mm = {(int(l["doc"]), int(l["j"])): l for l in json.load(open(F_M))["por_posicao"]}
    out = parte_i_ii(V, xl, mm, a.B, a.nativo)
    out["iii_identidade_colisao"] = parte_iii(json.load(open(F_COB)), json.load(open(F_COB_LM)), a.B)
    import hashlib
    fontes = {str(f.relative_to(EXP)): hashlib.sha256(open(f, "rb").read()).hexdigest()[:16]
              for f in (F_VAZ, F_XL, F_M, F_COB, F_COB_LM)}
    res = {"meta": {"experimento": "r5_C-perfil-vazamento-N0", "data_hora": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                    "segundos": time.time() - t0, "maquina": "CPU do Linux", "fontes_sha256_16": fontes,
                    "nativo": a.nativo},
           "config": {"B": a.B, "semente_bootstrap": 0, "bootstrap": "por documento"}, **out}
    Path(a.saida).write_text(json.dumps(res, ensure_ascii=False, indent=1))
    i, ii, iii = out["i_entropia_x_vazamento"], out["ii_c4_brier_x_vazamento"], out["iii_identidade_colisao"]
    print(json.dumps({"i": {k: i[k] for k in ("n_posicoes", "spearman_H_vaz_xl", "spearman_H_vaz_m_replica", "vaz_xl_quintil_menor_H", "classe", "placebo")},
                      "ii": {k: ii["todas_500"][k] for k in ("spearman_c4xl_vaz", "razao_dp_c4zero_sobre_global")} | {"prev": ii["previsao"]},
                      "iii": {k: iii[k] for k in ("R_pontual_sem_subamostra", "R_xl_sobre_R_py", "R_xl_sobre_R_m", "previsao")}},
                     ensure_ascii=False, indent=1))
    print("salvo em", a.saida, f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
