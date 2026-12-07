"""r4_F-convergencia-brinquedo — etapas 1 e 2 (N1, RTX 3050). Lança os jobs em paralelo (pula os que já têm JSON), depois analisa.

Etapa 1 (semente 0, 2k passos, encolhe s ∈ {1; 0,8; 0,6; 0,4}): es, es_b0.25, es_vs, ar.
Etapa 2 (semente 0, 16k passos, s = 1): ar16k, es_b0.25_16k, es_rep8. ES a 16k = passos16k da R3 (não retreinado).
Análise: reprodução contra a R3, previsões E1-1..3 e resíduo a 16k sobre a reta trivial da semente 0 (eixo nll_gerador,
registrado; mais dist_sigma_mediana e distintos), guardas pareadas contra passos16k s0. Ver PLANO.md.
Uso: $PY rodada4/F-convergencia-brinquedo/rodar.py --saida X.json [--dir DIR] [--paralelo 4] [--rapido] [--sementes 0]
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
LACO = AQUI.parents[1]
PY = sys.executable
AE = AQUI / "_ae" / "ae.pt"
D_OBJ = LACO / "fila3050/saidas/r3_F-objetivo-conjunta_bracos"
D_REC = LACO / "fila3050/saidas/r3_F-receita-posto-brinquedo_bracos"
ETAPA1 = ["es", "es_b0.25", "es_vs", "ar"]
ETAPA2 = ["ar16k", "es_b0.25_16k", "es_rep8"]
ORDEM = ["ar16k", "es_rep8", "es_b0.25_16k", "ar", "es_b0.25", "es_vs", "es"]       # mais longo primeiro
TRIVIAIS = [("es", D_OBJ), ("es", D_REC), ("es_b0.5", D_OBJ), ("alvo_mu", D_REC), ("nx32", D_REC),
            ("ruido4", D_REC), ("ruido8", D_REC), ("ruido16", D_REC)]
EIXOS = ["nll_gerador", "dist_sigma_mediana", "distintos"]


def ctxv(j, m, chave="por_contexto"):
    return np.array([l[m] for l in j[chave]], dtype=float)


def ic(v):
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def analisar(dir_, sem, B=5000, rapido=False):
    J = {b: json.loads((dir_ / f"{b}_s{sem}.json").read_text()) for b in ORDEM if (dir_ / f"{b}_s{sem}.json").exists()}
    C = len(next(iter(J.values()))["por_contexto"])
    rng = np.random.default_rng(12345)
    boots = [rng.integers(0, C, C) for _ in range(B)]
    res = {"bracos_presentes": sorted(J), "n_contextos": C}
    # reprodução 2k contra a R3 (mesmo código, semente, dispositivo)
    rep = {}
    for b, d in [("es", D_OBJ), ("es_b0.25", D_OBJ), ("es_vs", D_OBJ), ("ar", D_OBJ)]:
        f = d / f"{b}_s{sem}.json"
        if b in J and f.exists() and not rapido:
            r3 = json.loads(f.read_text())["resumo"]["frac_moldes"]
            rep[b] = {"r4": J[b]["resumo"]["frac_moldes"], "r3": r3, "dif": J[b]["resumo"]["frac_moldes"] - r3,
                      "ok_lt_0_02": abs(J[b]["resumo"]["frac_moldes"] - r3) < 0.02}
    res["reproducao_r3"] = rep
    # etapa 1
    e1 = {"resumo_encolhe": {b: J[b]["resumo_encolhe"] for b in ETAPA1 if b in J}}
    if all(b in J for b in ETAPA1):
        enc = {b: J[b]["encolhe_por_contexto"] for b in ETAPA1}
        s1 = "1.0"
        e1["E1_1_encolher_nao_aumenta_moldes"] = {b: bool(J[b]["resumo_encolhe"]["0.8"]["frac_moldes"] <= J[b]["resumo_encolhe"]["1.0"]["frac_moldes"])
                                                  for b in ETAPA1 if "0.8" in J[b]["resumo_encolhe"]}
        def dif(b1, b2, m):
            a = ctxv(enc[b1], m, s1); c = ctxv(enc[b2], m, s1)
            return float((a - c).mean()), ic([(a[ix] - c[ix]).mean() for ix in boots])
        e1["ar_menos_es_tv_cobertura"] = dif("ar", "es", "tv_cobertura_moldes")
        e1["ar_menos_es_n_efetivo"] = dif("ar", "es", "n_efetivo_moldes")
        e1["ar_menos_es_moldes"] = dif("ar", "es", "frac_moldes")
        e1["b025_menos_es_tv_cobertura"] = dif("es_b0.25", "es", "tv_cobertura_moldes")
        e1["vs_menos_es_tv_cobertura"] = dif("es_vs", "es", "tv_cobertura_moldes")
        e1["E1_2_ar_precisao_sem_perder_cobertura"] = bool(e1["ar_menos_es_tv_cobertura"][0] <= 0 and e1["ar_menos_es_n_efetivo"][0] >= 0)
        e1["E1_3_b025_perde_cobertura_ic_exclui_0"] = bool(e1["b025_menos_es_tv_cobertura"][1][0] > 0)
        # ponto do ES encolhido com moldes mais próximo do braço (s=1): comparação de cobertura no mesmo nível de precisão
        cmp = {}
        for b in ("ar", "es_b0.25", "es_vs"):
            mb = J[b]["resumo_encolhe"]["1.0"]["frac_moldes"]
            cmp[b] = {"moldes_braco": mb, "tv_cob_braco": J[b]["resumo_encolhe"]["1.0"]["tv_cobertura_moldes"],
                      "es_curva": {s: (v["frac_moldes"], v["tv_cobertura_moldes"]) for s, v in J["es"]["resumo_encolhe"].items()}}
        e1["comparacao_com_curva_es"] = cmp
    res["etapa1"] = e1
    # etapa 2: reta trivial da semente (R3) e resíduos
    if rapido:
        res["etapa2"] = "rapido: sem reta (contextos reduzidos)"
        return res
    triv = [json.loads((d / f"{b}_s{sem}.json").read_text()) for b, d in TRIVIAIS]
    p16 = json.loads((D_REC / f"passos16k_s{sem}.json").read_text())
    alvos = {"passos16k_r3": p16, **{b: J[b] for b in ETAPA2 + ["ar", "es_b0.25"] if b in J}}
    e2 = {}
    for eixo in EIXOS:
        X = [ctxv(t, eixo) for t in triv]; Y = [ctxv(t, "frac_moldes") for t in triv]

        def resid(ix, j):
            bb, aa = np.polyfit([x[ix].mean() for x in X], [y[ix].mean() for y in Y], 1)
            return ctxv(j, "frac_moldes")[ix].mean() - (aa + bb * ctxv(j, eixo)[ix].mean())
        tudo = np.arange(C)
        e2[eixo] = {b: {"residuo": float(resid(tudo, j)), "ic95_ctx": ic([resid(ix, j) for ix in boots])} for b, j in alvos.items()}
        # resíduo pareado ar16k − passos16k (mesmos passos)
        if "ar16k" in J:
            e2[eixo]["ar16k_menos_passos16k"] = {"dif": float(resid(tudo, J["ar16k"]) - resid(tudo, p16)),
                                                 "ic95_ctx": ic([resid(ix, J["ar16k"]) - resid(ix, p16) for ix in boots])}
    res["etapa2_residuos"] = e2

    def par(j1, j2, m):
        a, c = ctxv(j1, m), ctxv(j2, m)
        return {"dif": float((a - c).mean()), "ic95_ctx": ic([(a[ix] - c[ix]).mean() for ix in boots]), "braco": float(a.mean()), "controle": float(c.mean())}
    guard = {}
    for b in ETAPA2:
        if b in J:
            guard[b + "_vs_passos16k"] = {m: par(J[b], p16, m) for m in ("frac_moldes", "tv_conjunta", "distintos", "es_val", "nll_gerador", "tv_marginal")}
            esc, esb = ctxv(p16, "es_val").mean(), ctxv(J[b], "es_val").mean()
            guard[b + "_vs_passos16k"]["piora_rel_es"] = float((esc - esb) / abs(esc))
    if "es_rep8" in J and "es" in J:
        guard["es_rep8_vs_es2k"] = {m: par(J["es_rep8"], J["es"], m) for m in ("frac_moldes", "tv_conjunta", "distintos", "es_val")}
    if "ar16k" in J and "ar" in J:
        guard["ar16k_vs_ar2k"] = {m: par(J["ar16k"], J["ar"], m) for m in ("frac_moldes", "tv_conjunta", "distintos", "es_val")}
    # cobertura a 16k (s = 1) contra ES-16k não disponível (passos16k da R3 não tem amostras): contra o es-2k
    for b in ETAPA2:
        if b in J and "es" in J:
            a = ctxv(J[b]["encolhe_por_contexto"], "tv_cobertura_moldes", "1.0")
            c = ctxv(J["es"]["encolhe_por_contexto"], "tv_cobertura_moldes", "1.0")
            guard[b + "_tv_cobertura_menos_es2k"] = {"dif": float((a - c).mean()), "ic95_ctx": ic([(a[ix] - c[ix]).mean() for ix in boots])}
    res["etapa2_guardas"] = guard
    if "ar16k" in J:
        rP = e2["nll_gerador"]["ar16k"]
        g = guard["ar16k_vs_passos16k"]
        res["previsoes_etapa2"] = {
            "residuo_ar16k_ge_0_10_ic_gt_0": bool(rP["residuo"] >= 0.10 and rP["ic95_ctx"][0] > 0),
            "tv_ar16k_lt_passos16k_ic": bool(g["tv_conjunta"]["ic95_ctx"][1] < 0),
            "es_ar16k_no_max_10pc_pior": bool(g["piora_rel_es"] <= 0.10),
            "residuo_ar16k_ge_0_10_ic_gt_0_eixo_dist_sigma": bool(e2["dist_sigma_mediana"]["ar16k"]["residuo"] >= 0.10
                                                                  and e2["dist_sigma_mediana"]["ar16k"]["ic95_ctx"][0] > 0)}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--saida", required=True)
    ap.add_argument("--dir", default=None)
    ap.add_argument("--paralelo", type=int, default=4)
    ap.add_argument("--sementes", type=int, nargs="+", default=[0])
    ap.add_argument("--bracos", nargs="+", default=None)
    ap.add_argument("--dispositivo", default="cuda")
    ap.add_argument("--rapido", action="store_true")
    ap.add_argument("--so-analise", action="store_true")
    a = ap.parse_args()
    dir_ = Path(a.dir) if a.dir else AQUI / ("_teste_rapido" if a.rapido else "_bracos")
    dir_.mkdir(parents=True, exist_ok=True)
    bracos = a.bracos or ORDEM
    jobs = [(b, s) for s in a.sementes for b in ORDEM if b in bracos]
    t0 = time.time()
    falhas, ativos = [], []
    while (jobs or ativos) and not a.so_analise:
        for p, j in ativos:
            if p.poll() is not None and p.returncode != 0:
                falhas.append(j)
        ativos = [(p, j) for p, j in ativos if p.poll() is None]
        while jobs and len(ativos) < a.paralelo:
            b, s = jobs.pop(0)
            out = dir_ / f"{b}_s{s}.json"
            if out.exists():
                continue
            enc = ["1", "0.8", "0.6", "0.4"] if b in ETAPA1 else ["1"]
            cmd = [PY, str(AQUI / "brinquedo_r4.py"), "--braco", b, "--semente", str(s), "--ae", str(AE), "--saida", str(out),
                   "--dispositivo", a.dispositivo, "--encolhe", *enc] + (["--rapido"] if a.rapido else [])
            ativos.append((subprocess.Popen(cmd, stdout=open(dir_ / f"log_{b}_s{s}.txt", "w"), stderr=subprocess.STDOUT), (b, s)))
            print(f"[{time.time() - t0:6.0f}s] iniciou {b} s{s}", flush=True)
        time.sleep(3)
    print(f"[{time.time() - t0:6.0f}s] jobs terminaram; falhas: {falhas}", flush=True)
    sys.path.insert(0, str(LACO.parent / "CALM_T6/src"))
    from calm_t6.registro import metadados, salvar_json
    res = {f"s{s}": analisar(dir_, s, B=500 if a.rapido else 5000, rapido=a.rapido) for s in a.sementes}
    print(json.dumps(res, indent=1, default=float)[:6000], flush=True)
    salvar_json(Path(a.saida), {"meta": metadados("r4 F-convergencia-brinquedo etapas 1-2 (3050)", dispositivo=a.dispositivo,
                                                  segundos_total=time.time() - t0, falhas=falhas),
                                "config": {**vars(a), "dir_bracos": str(dir_), "etapa1": ETAPA1, "etapa2": ETAPA2,
                                           "es16k": "passos16k da R3 (fila3050/saidas/r3_F-receita-posto-brinquedo_bracos)",
                                           "triviais": [f"{b}@{d.name}" for b, d in TRIVIAIS], "ae": str(AE)},
                                "resultados": res})
    print("salvo em", a.saida)
    sys.exit(1 if falhas else 0)


if __name__ == "__main__":
    main()
