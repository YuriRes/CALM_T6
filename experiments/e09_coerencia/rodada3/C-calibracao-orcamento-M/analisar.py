"""r3_C-calibracao-orcamento-M — análise (CPU), depois da fila: junta a saída da Spark, os rótulos N0 e a referência LM.

Entradas: --cabeca r3_C-calibracao-orcamento-M.json (rodar.py, M) · --rotulos rotulos_n0.json (rotulos.py) ·
--lm r3_E-escala-cabeca-XL_lm.json (lm_ref.py, opcional: lift L_LM).
Lift: principal L = Σ C4 / Σ Π c_k (razão de somas; pesa posições concentradas); secundário: média geométrica por
posição de C4/Π c_k onde ambos > 0 (pareada entre braços). Determinística (CORREÇÃO DO REVISOR, ver PLANO): prospectiva,
p_max = max(p_bloco Pythia-410m, p_bloco GPT-2 se alinhado) ≥ 0,5. A definição antiga "(GPT-2 ≥ 0,9 e alinhado) ou cópia do
4-grama" usa o bloco verdadeiro (cópia ≠ previsível: mediana p_Pythia 0,08 nas cópias) e fica só como "regime_copia". Abertas = as demais,
estratificadas em tercis da entropia do GPT-2 no 1º token do bloco. Bootstrap por documento (10.000), estatísticas
como razão de somas. Uso: python3 analisar.py --cabeca X.json [--rotulos R] [--lm L] --saida resultado.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent


class Boot:
    def __init__(self, docs, n=10000, semente=0):
        self.u, self.inv = np.unique(docs, return_inverse=True)
        rng = np.random.default_rng(semente)
        self.W = np.zeros((n, len(self.u)))
        for r in range(n):
            np.add.at(self.W[r], rng.integers(0, len(self.u), len(self.u)), 1)

    def s(self, v):
        return self.W @ np.bincount(self.inv, weights=np.asarray(v, dtype=np.float64), minlength=len(self.u))

    def razao(self, a, b):
        e = self.s(a) / self.s(b)
        return {"valor": float(np.sum(a) / np.sum(b)), "ic95": [float(np.nanpercentile(e, 2.5)), float(np.nanpercentile(e, 97.5))]}

    def media(self, v):
        return self.razao(v, np.ones(len(v)))

    def razao_de_razoes(self, a1, b1, a2, b2):
        """(Σa1/Σb1) / (Σa2/Σb2), pareado (mesmos índices)."""
        e = (self.s(a1) / self.s(b1)) / (self.s(a2) / self.s(b2))
        v = (np.sum(a1) / np.sum(b1)) / (np.sum(a2) / np.sum(b2))
        return {"valor": float(v), "ic95": [float(np.nanpercentile(e, 2.5)), float(np.nanpercentile(e, 97.5))]}


def rotular(linhas, rot):
    mapa = {(r["doc"], r["j"]): r for r in rot["por_posicao"]}
    for l in linhas:
        r = mapa.get((l["doc"], l["j"]))
        l["_rot"] = r
        # revisor r3: determinística prospectiva (o contexto prevê o bloco), não "o bloco verdadeiro já apareceu"
        l["_pmax"] = max(r["pythia410m"]["p_bloco"], r["gpt2"]["p_bloco"] if r["gpt2"]["alinhado"] else 0.0) if r else np.nan
        l["_det"] = bool(r and l["_pmax"] >= 0.5)
        l["_det_antiga"] = bool(r and ((r["gpt2"]["p_bloco"] >= 0.9 and r["gpt2"]["alinhado"]) or r["copia"]))
        l["_det05"] = bool(r and ((r["gpt2"]["p_bloco"] >= 0.5 and r["gpt2"]["alinhado"]) or r["copia"]))
        l["_ent"] = r["gpt2"]["ent_1"] if r else np.nan
    return sum(l["_rot"] is None for l in linhas)


def bloco_orcamento(sub, nb):
    if len(sub) < 2:
        return {"n": len(sub)}
    docs = np.asarray([l["doc"] for l in sub])
    b = Boot(docs, nb)
    a = lambda k: np.asarray([l[k] for l in sub], dtype=np.float64)
    return {"n": len(sub), "documentos": int(len(np.unique(docs))),
            "razao_tr_cov_tr_sigma_post": b.razao(a("tr_cov"), a("tr_sigma_post")),
            "media_tr_sigmainv_cov_sobre_D": b.media(a("tr_sigmainv_cov_sobre_D")),
            "mediana_razao_por_posicao": float(np.median(a("tr_cov") / a("tr_sigma_post"))),
            "mediana_n_autoval_menor_0_1_sbar2": float(np.median(a("n_autoval_menor_0_1_sbar2"))),
            "mediana_rank_efetivo": float(np.median(a("rank_efetivo"))),
            "erro_media_corrigido_sobre_tr_sigma_post": b.razao(a("erro_media_sq_corrigido_mc"), a("tr_sigma_post")),
            "acc_bloco": b.media(a("acc_bloco")), "acc_tok": b.media(a("acc_tok"))}


def lift(sub, nb):
    docs = np.asarray([l["doc"] for l in sub])
    b = Boot(docs, nb)
    c4 = np.asarray([l["c4"] for l in sub])
    pr = np.asarray([np.prod(l["ck"]) for l in sub])
    emb = np.asarray([l["c4_embaralhado"] for l in sub])
    ok = (c4 > 0) & (pr > 0)
    geo = None
    if ok.sum() >= 2:
        bo = Boot(docs[ok], nb)
        lg = bo.media(np.log(c4[ok] / pr[ok]))
        geo = {"valor": float(np.exp(lg["valor"])), "ic95": [float(np.exp(x)) for x in lg["ic95"]], "n_posicoes": int(ok.sum())}
    return {"L": b.razao(c4, pr), "L_embaralhado": b.razao(emb, pr), "n": len(sub),
            "L_geometrico_posicoes_c4_pos": geo}, (docs, c4, pr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cabeca", required=True)
    ap.add_argument("--rotulos", default=str(AQUI / "rotulos_n0.json"))
    ap.add_argument("--lm", default=None)
    ap.add_argument("--saida", required=True)
    ap.add_argument("--n-bootstrap", type=int, default=10000)
    args = ap.parse_args()
    cab = json.load(open(args.cabeca))
    rot = json.load(open(args.rotulos))
    L = cab["por_posicao"]
    sem_rotulo = rotular(L, rot)
    nb = args.n_bootstrap
    det = [l for l in L if l["_det"]]
    abertas = [l for l in L if l["_rot"] is not None and not l["_det"]]
    ents = np.asarray([l["_ent"] for l in abertas])
    t1, t2 = np.nanpercentile(ents, [100 / 3, 200 / 3]) if len(abertas) else (np.nan, np.nan)
    estratos = {"aberta_ent_baixa": [l for l in abertas if l["_ent"] <= t1],
                "aberta_ent_media": [l for l in abertas if t1 < l["_ent"] <= t2],
                "aberta_ent_alta": [l for l in abertas if l["_ent"] > t2]}
    res = {"posicoes": len(L), "sem_rotulo": sem_rotulo, "n_amostras": cab["config"]["n"], "modelo": cab["config"]["modelo"],
           "n_deterministicas": len(det), "def_deterministica": "revisor r3: p_max (Pythia, GPT-2 alinhado) ≥ 0,5",
           "n_det_antiga_copia_ou_gpt2_0_9": sum(l["_det_antiga"] for l in L), "n_det_p05_ou_copia": sum(l["_det05"] for l in L),
           "guarda_det_ge_100": bool(len(det) >= 100), "tercis_entropia_gpt2": [float(t1), float(t2)]}
    # ---------- 1) orçamento de variância
    orc = {"deterministicas": bloco_orcamento(det, nb), "todas": bloco_orcamento(L, nb),
           "det_p05_ou_copia": bloco_orcamento([l for l in L if l["_det05"]], nb),
           "det_so_copia": bloco_orcamento([l for l in L if l["_rot"] and l["_rot"]["copia"]], nb),
           "det_so_gpt2": bloco_orcamento([l for l in det if not l["_rot"]["copia"]], nb),
           # revisor r3: definição antiga (usa o alvo) e cópia, só como regime descritivo; tendência por p_max
           "regime_def_antiga_copia_ou_gpt2_0_9": bloco_orcamento([l for l in L if l["_det_antiga"]], nb),
           "regime_copia_e_previsivel_pmax_0_5": bloco_orcamento([l for l in det if l["_rot"]["copia"]], nb),
           "regime_copia_nao_previsivel": bloco_orcamento([l for l in L if l["_rot"] and l["_rot"]["copia"] and not l["_det"]], nb)}
    for nome, lo, hi in (("pmax_lt_0_001", 0, 1e-3), ("pmax_0_001_0_01", 1e-3, 1e-2), ("pmax_0_01_0_1", 1e-2, 0.1),
                         ("pmax_0_1_0_5", 0.1, 0.5), ("pmax_ge_0_5", 0.5, 9.0)):
        orc[f"tendencia_{nome}"] = bloco_orcamento([l for l in L if l["_rot"] and lo <= l["_pmax"] < hi], nb)
    for k, sub in estratos.items():
        orc[k] = bloco_orcamento(sub, nb)
    r1f = [l for l in L if l["_rot"] is not None and l["_rot"]["rank_perm"] < 16]
    orc["subconjunto_r1F_todas"] = bloco_orcamento(r1f, nb)
    orc["subconjunto_r1F_det"] = bloco_orcamento([l for l in r1f if l["_det"]], nb)
    res["orcamento"] = orc
    rd = orc["deterministicas"].get("razao_tr_cov_tr_sigma_post")
    if rd is None or not res["guarda_det_ge_100"]:
        leitura_orc = "inconclusivo (guarda: <100 posições determinísticas)"
    elif rd["valor"] >= 1.5 and rd["ic95"][0] > 1:
        leitura_orc = "inflacao"
    elif 0.8 <= rd["valor"] <= 1.25:
        leitura_orc = "desenho_do_VAE"
    else:
        leitura_orc = "fora_dos_quadros"
    res["leitura_orcamento"] = leitura_orc
    # revisor r3: leitura exploratória (não promove) com a definição prospectiva quando a guarda de 100 falha (esperado: ~27 posições)
    if rd is not None and orc["deterministicas"]["n"] >= 20 and not res["guarda_det_ge_100"]:
        res["leitura_orcamento_exploratoria_n_lt_100"] = ("inflacao" if rd["valor"] >= 1.5 and rd["ic95"][0] > 1 else
                                                         "desenho_do_VAE" if 0.8 <= rd["valor"] <= 1.25 else "fora_dos_quadros")
    res["inflacao_com_autoval_pequenos_ge_48"] = bool(orc["deterministicas"].get("mediana_n_autoval_menor_0_1_sbar2", 0) >= 48)

    # ---------- 2) calibração energética e PIT
    docs = np.asarray([l["doc"] for l in L])
    b = Boot(docs, nb)
    dxx = np.asarray([l["e_dist_xx"] for l in L])
    cal = {}
    for k in ("ruidoso", "mu", "extra"):
        rr = np.asarray([l[f"r_{k}"] for l in L])
        cal[f"r_{k}"] = b.razao(rr * dxx, dxx)
        pit = np.asarray([l[f"pit_{k}"] for l in L])                 # (P, n_dir)
        # var do PIT ×12 por bootstrap de documentos: E[p²] − E[p]² com somas por documento
        s1 = b.s(pit.mean(1)); s2 = b.s((pit ** 2).mean(1)); n = b.s(np.ones(len(L)))
        v = (s2 / n - (s1 / n) ** 2) * 12
        cal[f"var_pit_x12_{k}"] = {"valor": float(pit.var() * 12), "ic95": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]}
        cal[f"hist_pit_{k}"] = np.histogram(pit.ravel(), bins=10, range=(0, 1))[0].tolist()
        for nome, sub in (("det", det), ("abertas", abertas)):
            if len(sub) >= 2:
                bs = Boot(np.asarray([l["doc"] for l in sub]), nb)
                d2 = np.asarray([l["e_dist_xx"] for l in sub])
                cal[f"r_{k}_{nome}"] = bs.razao(np.asarray([l[f"r_{k}"] for l in sub]) * d2, d2)
    res["calibracao"] = cal
    sanidade = (0.98 <= cal["r_extra"]["valor"] <= 1.02) and (0.9 <= cal["var_pit_x12_extra"]["valor"] <= 1.1)
    res["sanidade_amostra_extra_passa"] = bool(sanidade)
    rr, vp = cal["r_ruidoso"], cal["var_pit_x12_ruidoso"]
    res["leitura_calibracao_y_ruidoso"] = ("calibrada" if (0.97 <= rr["valor"] <= 1.05 and 0.9 <= vp["valor"] <= 1.1)
                                           else "nao_calibrada")

    # ---------- 3) lift decodificado
    lm_res, (d_m, c4_m, pr_m) = lift(L, nb)
    res["lift"] = {"cabeca": lm_res}
    if args.lm:
        lmj = json.load(open(args.lm))
        mapa = {(l["doc"], l["j"]): l for l in lmj["por_posicao"]}
        for nome in [k for k in lmj["por_posicao"][0] if k not in ("doc", "j")]:
            par = [(l, mapa[(l["doc"], l["j"])][nome]) for l in L if (l["doc"], l["j"]) in mapa
                   and mapa[(l["doc"], l["j"])][nome].get("n_validas", 0) >= 2]
            if not par:
                continue
            dd = np.asarray([l["doc"] for l, _ in par])
            bb = Boot(dd, nb)
            c4c = np.asarray([l["c4"] for l, _ in par]); prc = np.asarray([np.prod(l["ck"]) for l, _ in par])
            c4l = np.asarray([o["c4"] for _, o in par]); prl = np.asarray([np.prod(o["ck"]) for _, o in par])
            el = np.asarray([o["c4_embaralhado"] for _, o in par])
            rz = bb.razao_de_razoes(c4c, prc, c4l, prl)
            ok = (c4c > 0) & (prc > 0) & (c4l > 0) & (prl > 0)
            geo = None
            if ok.sum() >= 2:
                bo = Boot(dd[ok], nb)
                dl = bo.media(np.log(c4c[ok] / prc[ok]) - np.log(c4l[ok] / prl[ok]))
                geo = {"valor": float(np.exp(dl["valor"])), "ic95": [float(np.exp(x)) for x in dl["ic95"]], "n_posicoes": int(ok.sum())}
            res["lift"][nome] = {"n_posicoes": len(par), "L_LM": bb.razao(c4l, prl), "L_LM_embaralhado": bb.razao(el, prl),
                                 "L_cabeca_mesmas_posicoes": bb.razao(c4c, prc), "L_cabeca_sobre_L_LM": rz,
                                 "L_cabeca_sobre_L_LM_geometrico_pareado": geo,
                                 "previsao_L_M_le_0_5_L_LM_ic_exclui_1": bool(rz["valor"] <= 0.5 and rz["ic95"][1] < 1),
                                 "frac_validas_LM": float(np.mean([o["n_validas"] for _, o in par]) / lmj["config"]["n"])}
    res["libera_N3_alvo_limpo"] = bool(leitura_orc == "inflacao" and sanidade)
    res["nota_libera_N3"] = "depende ainda da validação adversarial (critério do PLANO)"
    print(json.dumps(res, indent=1, ensure_ascii=False))
    json.dump({"meta": {"experimento": "r3 C-calibracao-orcamento-M: análise", "entradas": vars(args)}, "resultado": res},
              open(args.saida, "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
