"""r3_E-escala-cabeca-XL — análise (CPU), depois da fila: XL contra M nas mesmas posições, sonda XL contra M e J.

Entradas: --cabeca-m / --cabeca-xl (saídas do rodada3/C-calibracao-orcamento-M/rodar.py com --modelo m / xl) ·
--rotulos (rotulos_n0.json do r3_C) · --lm (lm_ref.py, opcional) · --sonda-xl (sonda.py --modelo xl) ·
--sonda-m (r2_H-sonda-cabeca.json) · --j (resultado_n0_J.json).
Bootstrap pareado por documento (10.000) e, para a razão de inflação, também por posição.
Uso: python3 analisar.py --cabeca-m M.json --cabeca-xl XL.json --sonda-xl S.json --saida resultado.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
EXP = AQUI.parents[2]


class Boot:
    def __init__(self, grupos, n=10000, semente=0):
        self.u, self.inv = np.unique(grupos, return_inverse=True)
        rng = np.random.default_rng(semente)
        self.W = np.zeros((n, len(self.u)))
        for r in range(n):
            np.add.at(self.W[r], rng.integers(0, len(self.u), len(self.u)), 1)

    def s(self, v):
        return self.W @ np.bincount(self.inv, weights=np.asarray(v, dtype=np.float64), minlength=len(self.u))

    def rr(self, a1, b1, a2, b2):
        e = (self.s(a1) / self.s(b1)) / (self.s(a2) / self.s(b2))
        v = (np.sum(a1) / np.sum(b1)) / (np.sum(a2) / np.sum(b2))
        return {"valor": float(v), "ic95": [float(np.nanpercentile(e, 2.5)), float(np.nanpercentile(e, 97.5))]}

    def razao(self, a, b):
        e = self.s(a) / self.s(b)
        return {"valor": float(np.sum(a) / np.sum(b)), "ic95": [float(np.nanpercentile(e, 2.5)), float(np.nanpercentile(e, 97.5))]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cabeca-m", required=True)
    ap.add_argument("--cabeca-xl", required=True)
    ap.add_argument("--rotulos", default=str(AQUI.parent / "C-calibracao-orcamento-M/rotulos_n0.json"))
    ap.add_argument("--lm", default=None)
    ap.add_argument("--sonda-xl", default=None)
    ap.add_argument("--sonda-m", default=str(EXP / "_spark/calm-fila/r2_H-sonda-cabeca.json"))
    ap.add_argument("--j", default=str(AQUI / "resultado_n0_J.json"))
    ap.add_argument("--saida", required=True)
    ap.add_argument("--n-bootstrap", type=int, default=10000)
    args = ap.parse_args()
    nb = args.n_bootstrap
    cm = {(l["doc"], l["j"]): l for l in json.load(open(args.cabeca_m))["por_posicao"]}
    cx = {(l["doc"], l["j"]): l for l in json.load(open(args.cabeca_xl))["por_posicao"]}
    rot = {(r["doc"], r["j"]): r for r in json.load(open(args.rotulos))["por_posicao"]}
    chaves = sorted(set(cm) & set(cx) & set(rot))
    # revisor r3: determinística prospectiva (= r3_C corrigido); a antiga (cópia do alvo ou GPT-2 ≥ 0,9) vira regime descritivo
    pmax = lambda k: max(rot[k]["pythia410m"]["p_bloco"], rot[k]["gpt2"]["p_bloco"] if rot[k]["gpt2"]["alinhado"] else 0.0)
    det = lambda k: pmax(k) >= 0.5
    det_antiga = lambda k: (rot[k]["gpt2"]["p_bloco"] >= 0.9 and rot[k]["gpt2"]["alinhado"]) or rot[k]["copia"]
    D = [k for k in chaves if det(k)]
    A = [k for k in chaves if not det(k)]
    res = {"posicoes_pareadas": len(chaves), "n_deterministicas": len(D), "n_abertas": len(A),
           "guarda_det_ge_100": bool(len(D) >= 100)}
    v = lambda dic, ks, c: np.asarray([dic[k][c] for k in ks], dtype=np.float64)

    # ---------- inflação nas determinísticas: (Σ trCov/Σ trΣ)_XL / (…)_M ; o trΣ é o mesmo (mesmo AE e bloco)
    if len(D) >= 2:
        for nome, grupos in (("por_documento", [k[0] for k in D]), ("por_posicao", list(range(len(D))))):
            b = Boot(np.asarray(grupos), nb)
            res[f"inflacao_xl_sobre_m_{nome}"] = b.rr(v(cx, D, "tr_cov"), v(cx, D, "tr_sigma_post"), v(cm, D, "tr_cov"), v(cm, D, "tr_sigma_post"))
        bd = Boot(np.asarray([k[0] for k in D]), nb)
        res["inflacao_m_det"] = bd.razao(v(cm, D, "tr_cov"), v(cm, D, "tr_sigma_post"))
        res["inflacao_xl_det"] = bd.razao(v(cx, D, "tr_cov"), v(cx, D, "tr_sigma_post"))
    Dc = [k for k in chaves if det_antiga(k)]
    if len(Dc) >= 2:                                  # revisor r3: regime da definição antiga (cópia), só descritivo
        res["regime_def_antiga_inflacao_xl_sobre_m_por_documento"] = Boot(np.asarray([k[0] for k in Dc]), nb).rr(
            v(cx, Dc, "tr_cov"), v(cx, Dc, "tr_sigma_post"), v(cm, Dc, "tr_cov"), v(cm, Dc, "tr_sigma_post"))
        res["regime_def_antiga_n"] = len(Dc)
    ri = res.get("inflacao_xl_sobre_m_por_documento")
    # ---------- erro da média (corrigido de MC) nas abertas
    ba = Boot(np.asarray([k[0] for k in A]), nb)
    em = np.clip(v(cm, A, "erro_media_sq_corrigido_mc"), 0, None)
    ex = np.clip(v(cx, A, "erro_media_sq_corrigido_mc"), 0, None)
    res["erro_media_abertas_xl_sobre_m"] = ba.razao(ex, em)
    res["inflacao_abertas_xl_sobre_m"] = ba.rr(v(cx, A, "tr_cov"), v(cx, A, "tr_sigma_post"), v(cm, A, "tr_cov"), v(cm, A, "tr_sigma_post"))
    # ---------- lift XL/M (todas as posições pareadas)
    bt = Boot(np.asarray([k[0] for k in chaves]), nb)
    prm = np.asarray([np.prod(cm[k]["ck"]) for k in chaves]); prx = np.asarray([np.prod(cx[k]["ck"]) for k in chaves])
    res["lift_m"] = bt.razao(v(cm, chaves, "c4"), prm)
    res["lift_xl"] = bt.razao(v(cx, chaves, "c4"), prx)
    res["lift_xl_sobre_m"] = bt.rr(v(cx, chaves, "c4"), prx, v(cm, chaves, "c4"), prm)
    ok = (v(cm, chaves, "c4") > 0) & (prm > 0) & (v(cx, chaves, "c4") > 0) & (prx > 0)
    if ok.sum() >= 2:
        g = np.asarray([k[0] for k in chaves])[ok]
        dl = np.log(v(cx, chaves, "c4")[ok] / prx[ok]) - np.log(v(cm, chaves, "c4")[ok] / prm[ok])
        bo = Boot(g, nb)
        e = bo.s(dl) / bo.s(np.ones(len(dl)))
        res["lift_xl_sobre_m_geometrico"] = {"valor": float(np.exp(dl.mean())), "ic95": [float(np.exp(np.percentile(e, 2.5))), float(np.exp(np.percentile(e, 97.5)))], "n_posicoes": int(ok.sum())}
    res["acc_bloco_m"], res["acc_bloco_xl"] = float(v(cm, chaves, "acc_bloco").mean()), float(v(cx, chaves, "acc_bloco").mean())
    # ---------- previsões
    prev = {}
    prev["inflacao_guarda_det_ge_100"] = res["guarda_det_ge_100"]   # revisor r3: sem a guarda, as duas abaixo são exploratórias
    if ri:
        prev["inflacao_xl_m_em_0_9_1_1"] = bool(0.9 <= ri["valor"] <= 1.1)
        prev["cai_piso_cai_15pc_ou_mais"] = bool(ri["valor"] <= 0.85)
    e_ = res["erro_media_abertas_xl_sobre_m"]
    prev["erro_media_xl_m_le_0_85_ic_exclui_1"] = bool(e_["valor"] <= 0.85 and e_["ic95"][1] < 1)
    l_ = res["lift_xl_sobre_m"]
    prev["lift_xl_m_ge_1_2_ic_exclui_1"] = bool(l_["valor"] >= 1.2 and l_["ic95"][0] > 1)
    # ---------- sonda XL × M (pareado por documento; SST igual nas duas escalas)
    if args.sonda_xl:
        sx, sm = json.load(open(args.sonda_xl)), json.load(open(args.sonda_m))
        sst = {int(d): x for d, x in sx["sst_por_documento"].items()}
        docs = sorted(sst)
        bs = Boot(np.asarray(docs), nb)
        sst_v = np.asarray([sst[d] for d in docs])
        son = {}
        for braco in ("ridge", "mlp", "oficial"):
            px, pm = sx["por_documento"][braco], sm["por_documento"][braco]
            ssex = np.asarray([px[str(d)]["sse_media"] * px[str(d)]["n"] for d in docs])
            ssem = np.asarray([pm[str(d)]["sse_media"] * pm[str(d)]["n"] for d in docs])
            r2x = 1 - bs.s(ssex) / bs.s(sst_v); r2m = 1 - bs.s(ssem) / bs.s(sst_v)
            R2x, R2m = 1 - ssex.sum() / sst_v.sum(), 1 - ssem.sum() / sst_v.sum()
            son[braco] = {"r2_xl": float(R2x), "r2_m": float(R2m), "r2_m_publicado": sm["resumo"]["por_braco"][braco]["r2_media"]["r2"],
                          "razao_r2_xl_m": {"valor": float(R2x / R2m), "ic95": [float(np.percentile(r2x / r2m, 2.5)), float(np.percentile(r2x / r2m, 97.5))]},
                          "dif_r2_xl_m": {"valor": float(R2x - R2m), "ic95": [float(np.percentile(r2x - r2m, 2.5)), float(np.percentile(r2x - r2m, 97.5))]}}
        r = son["ridge"]["razao_r2_xl_m"]
        son["leitura"] = ("dependencia_no_h (R² ridge sobe ≥30% relativo)" if r["valor"] >= 1.3 and r["ic95"][0] > 1 else
                          "R²_estavel (dependência viria da cabeça treinada)" if r["ic95"][1] < 1.3 else "inconclusivo (IC largo)")
        # revisor r3: "estável" exige IC que exclua a subida de 30% (antes: limite inferior ≤ 1,1, que rotulava como estável um IC largo)
        son["guardas_xl"] = sx["resumo"]["guardas"]
        res["sonda"] = son
        prev["sonda_r2_ridge_sobe_30pc"] = bool(r["valor"] >= 1.3 and r["ic95"][0] > 1)
    if Path(args.j).exists():
        j = json.load(open(args.j))["resultado"]
        res["J"] = {"xl_sobre_m": j["xl_sobre_m"], "l_sobre_m": j["l_sobre_m"]}
        prev["J_xl_m_ajustado_ge_1_15_ic_exclui_1"] = j["previsao_J_xl_m_ajustado_ge_1_15_ic_exclui_1"]
    res["previsoes"] = prev
    print(json.dumps(res, indent=1, ensure_ascii=False))
    json.dump({"meta": {"experimento": "r3 E-escala-cabeca-XL: análise XL × M", "entradas": vars(args)}, "resultado": res},
              open(args.saida, "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
