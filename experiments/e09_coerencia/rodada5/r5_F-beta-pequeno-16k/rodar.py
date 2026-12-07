"""r5_F-beta-pequeno-16k — treinos do brinquedo (N1, RTX 3050) + análise. Ver PLANO.md.

Lança jobs (braço, semente) de brinquedo_r5.py em paralelo (pula os que já têm JSON) e depois analisa TUDO o que existir
no diretório de braços (as duas linhas de fila gravam no mesmo --dir; a análise final é a da 2ª linha).
  parte 1: es_b0.25_16k s0 (reprodução da R4), s1, s2 + es_b0.25_16k_r8 s0
  parte 2: es_b0.25_16k_r8 s1, s2 + passos16k_r8 s0, s1, s2
Controle β=1 com ruído 32 a 16k = passos16k da R3 (mesmo código/AE/dispositivo, sementes 0–2; não retreinado).
Todos os braços novos com encolhimento s ∈ {1; 0,8; 0,6; 0,4}.
Uso: $PY rodada5/r5_F-beta-pequeno-16k/rodar.py --parte 1|2|0 --saida X.json [--dir DIR] [--paralelo 5] [--rapido] [--so-analise]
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
D_REC = LACO / "fila3050/saidas/r3_F-receita-posto-brinquedo_bracos"        # passos16k (β=1, ruído 32) s0–2
D_R4 = LACO / "fila3050/saidas/r4_F-convergencia-brinquedo_bracos"           # es_b0.25_16k s0 (R4)
PARTES = {1: [("es_b0.25_16k", 0), ("es_b0.25_16k", 1), ("es_b0.25_16k", 2), ("es_b0.25_16k_r8", 0)],
          2: [("es_b0.25_16k_r8", 1), ("es_b0.25_16k_r8", 2), ("passos16k_r8", 0), ("passos16k_r8", 1), ("passos16k_r8", 2)]}
PARTES[0] = PARTES[1] + PARTES[2]
SEMENTES = (0, 1, 2)
ENC = ["1", "0.8", "0.6", "0.4"]
METR = ("frac_moldes", "tv_conjunta", "nll_gerador", "distintos", "es_val", "tv_marginal", "dist_sigma_mediana")


def ctxv(j, m, chave="por_contexto"):
    return np.array([l[m] for l in j[chave]], dtype=float)


def ic(v):
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def carregar(dir_, braco, s):
    f = dir_ / f"{braco}_s{s}.json"
    return json.loads(f.read_text()) if f.exists() else None


def analisar(dir_, B=5000, rapido=False):
    rng = np.random.default_rng(12345)
    J = {}
    for s in SEMENTES:
        J[("b025_r32", s)] = carregar(dir_, "es_b0.25_16k", s)
        J[("b025_r8", s)] = carregar(dir_, "es_b0.25_16k_r8", s)
        J[("b1_r8", s)] = carregar(dir_, "passos16k_r8", s)
        J[("b1_r32", s)] = None if rapido else carregar(D_REC, "passos16k", s)
    pres = {f"{k[0]}_s{k[1]}": v is not None for k, v in J.items()}
    some = next(v for v in J.values() if v is not None)
    C = len(some["por_contexto"])
    boots = [rng.integers(0, C, C) for _ in range(B)]
    res = {"presentes": pres, "n_contextos": C}
    # reprodução da R4 (semente 0, mesmo código/AE/dispositivo)
    r4 = None if rapido else carregar(D_R4, "es_b0.25_16k", 0)
    if r4 is not None and J[("b025_r32", 0)] is not None:
        a, b = J[("b025_r32", 0)]["resumo"]["frac_moldes"], r4["resumo"]["frac_moldes"]
        res["reproducao_r4_s0"] = {"r5": a, "r4": b, "dif": a - b, "ok_pm_0_01": bool(abs(a - b) <= 0.01)}

    def par(k1, k2, s, m="frac_moldes"):
        a, c = J[(k1, s)], J[(k2, s)]
        if a is None or c is None:
            return None
        x, y = ctxv(a, m), ctxv(c, m)
        return {"dif": float((x - y).mean()), "ic95_ctx": ic([(x[ix] - y[ix]).mean() for ix in boots]),
                "braco": float(x.mean()), "controle": float(y.mean())}

    # (1) β=0,25 − β=1, ruído 32, por semente
    p1 = {f"s{s}": {m: par("b025_r32", "b1_r32", s, m) for m in METR} for s in SEMENTES}
    res["delta_ruido32_por_semente"] = p1
    ok_s = [p1[f"s{s}"]["frac_moldes"] is not None and p1[f"s{s}"]["frac_moldes"]["ic95_ctx"][0] > 0 for s in SEMENTES]
    # encolhimento: moldes não sobem ao encolher (s = 0,8; 0,6; 0,4 ≤ s = 1), por semente e por braço novo
    enc = {}
    for (k, s), j in J.items():
        if j is not None and "resumo_encolhe" in j:
            r = j["resumo_encolhe"]
            m1 = r["1.0"]["frac_moldes"]
            enc[f"{k}_s{s}"] = {"moldes_por_s": {x: r[x]["frac_moldes"] for x in r},
                                "tv_cobertura_por_s": {x: r[x]["tv_cobertura_moldes"] for x in r},
                                "nao_sobe": bool(all(r[x]["frac_moldes"] <= m1 + 1e-12 for x in r if x != "1.0")),
                                "dif_0.8_menos_1": (float((ctxv(j["encolhe_por_contexto"], "frac_moldes", "0.8")
                                                           - ctxv(j["encolhe_por_contexto"], "frac_moldes", "1.0")).mean())
                                                    if "0.8" in r else None)}
    res["encolhimento"] = enc
    enc_ok = [enc.get(f"b025_r32_s{s}", {}).get("nao_sobe", False) for s in SEMENTES]
    # (2) ruído 8 contra ruído 32: média nas sementes, bootstrap de contextos conjunto (mesmos índices em todos os braços)
    tem32 = all(J[(k, s)] is not None for k in ("b025_r32", "b1_r32") for s in SEMENTES)
    tem8 = all(J[(k, s)] is not None for k in ("b025_r8", "b1_r8") for s in SEMENTES)
    p2 = {f"s{s}": {m: par("b025_r8", "b1_r8", s, m) for m in METR} for s in SEMENTES}
    res["delta_ruido8_por_semente"] = p2
    if tem32 and tem8:
        def dmat(k1, k2):
            return np.stack([ctxv(J[(k1, s)], "frac_moldes") - ctxv(J[(k2, s)], "frac_moldes") for s in SEMENTES])  # (3, C)
        d32, d8 = dmat("b025_r32", "b1_r32"), dmat("b025_r8", "b1_r8")
        b32 = np.array([d32[:, ix].mean() for ix in boots])
        b8 = np.array([d8[:, ix].mean() for ix in boots])
        razao = d8.mean() / d32.mean()
        br = b8 / b32
        res["ruido8_vs_ruido32"] = {
            "delta32_media_sementes": float(d32.mean()), "ic95_delta32": ic(b32),
            "delta8_media_sementes": float(d8.mean()), "ic95_delta8": ic(b8),
            "razao_delta8_sobre_delta32": float(razao), "ic95_razao": ic(br),
            "perda_relativa": float(1 - razao), "ic95_perda": ic(1 - br),
            "delta8_ic_gt_0_por_semente": [bool(p2[f"s{s}"]["frac_moldes"]["ic95_ctx"][0] > 0) for s in SEMENTES]}
        # guardas β=0,25 × β=1 a ruído 8 e 32: nll (precisão) e TV conjunta, média nas sementes
        g = {}
        for rot, k1, k2 in (("ruido32", "b025_r32", "b1_r32"), ("ruido8", "b025_r8", "b1_r8")):
            for m in ("nll_gerador", "tv_conjunta", "tv_marginal", "distintos", "es_val"):
                d = np.stack([ctxv(J[(k1, s)], m) - ctxv(J[(k2, s)], m) for s in SEMENTES])
                g[f"{rot}_{m}"] = {"dif": float(d.mean()), "ic95_ctx": ic([d[:, ix].mean() for ix in boots])}
        res["guardas_media_sementes"] = g
        # cobertura dos moldes a ruído 8 (os dois braços têm amostras)
        cob = {}
        for s in SEMENTES:
            a = ctxv(J[("b025_r8", s)]["encolhe_por_contexto"], "tv_cobertura_moldes", "1.0")
            c = ctxv(J[("b1_r8", s)]["encolhe_por_contexto"], "tv_cobertura_moldes", "1.0")
            cob[f"s{s}"] = {"dif_tv_cobertura_b025_menos_b1_r8": float((a - c).mean()), "ic95_ctx": ic([(a[ix] - c[ix]).mean() for ix in boots])}
        res["cobertura_ruido8"] = cob
        # (revisor G4, robustez NÃO registrada como critério) controle de contração a ruído 8: β=0,25 (s=1) contra o
        # MELHOR encolhimento do β=1 (max_s moldes); só a ruído 8, porque o passos16k da R3 não tem encolhimento.
        ctr = {}
        for s in SEMENTES:
            jb, jc = J[("b025_r8", s)], J[("b1_r8", s)]
            ss = [x for x in jc["encolhe_por_contexto"]]
            mx = max(ss, key=lambda x: ctxv(jc["encolhe_por_contexto"], "frac_moldes", x).mean())
            a = ctxv(jb["encolhe_por_contexto"], "frac_moldes", "1.0")
            c = ctxv(jc["encolhe_por_contexto"], "frac_moldes", mx)
            ctr[f"s{s}"] = {"s_otimo_b1": mx, "dif_b025_s1_menos_b1_melhor_s": float((a - c).mean()),
                            "ic95_ctx": ic([(a[ix] - c[ix]).mean() for ix in boots])}
        res["robustez_contracao_ruido8"] = ctr
        p1ok = all(ok_s) and all(enc_ok)
        r8 = res["ruido8_vs_ruido32"]
        p2ok = bool(razao > 0.5 and r8["ic95_delta8"][0] > 0)
        nll_ok = bool(g["ruido32_nll_gerador"]["dif"] <= 0)
        res["previsoes"] = {
            "P1_b025_gt_b1_ic_gt_0_nas_3_sementes": [bool(x) for x in ok_s],
            "P1_encolher_nao_sobe_moldes_b025_r32": [bool(x) for x in enc_ok],
            "P1_passa": bool(p1ok),
            "P2_vantagem_ruido8_perde_menos_de_50pc_e_delta8_ic_gt_0": p2ok,
            "P2_versao_estrita_ic_inferior_razao_gt_0_5": bool(r8["ic95_razao"][0] > 0.5),
            "guarda_nll_b025_nao_pior_ruido32": nll_ok,
            "guarda_reproducao_r4": res.get("reproducao_r4_s0", {}).get("ok_pm_0_01"),
        }
        res["veredito"] = ("PASSA (condição do r5_F-beta-real-pile cumprida)" if (p1ok and p2ok and nll_ok and
                           res.get("reproducao_r4_s0", {}).get("ok_pm_0_01", False))
                           else "NAO_PASSA (r5_F-beta-real-pile não roda)")
    else:
        res["veredito"] = "incompleto (faltam braços: rode a outra parte)"
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--saida", required=True)
    ap.add_argument("--parte", type=int, choices=[0, 1, 2], default=0)
    ap.add_argument("--dir", default=None)
    ap.add_argument("--paralelo", type=int, default=5)
    ap.add_argument("--dispositivo", default="cuda")
    ap.add_argument("--rapido", action="store_true")
    ap.add_argument("--so-analise", action="store_true")
    a = ap.parse_args()
    dir_ = Path(a.dir) if a.dir else AQUI / ("_teste_rapido" if a.rapido else "_bracos")
    dir_.mkdir(parents=True, exist_ok=True)
    jobs = list(PARTES[a.parte])
    t0 = time.time()
    falhas, ativos, seg_jobs = [], [], {}
    while (jobs or ativos) and not a.so_analise:
        for p, j, ti in ativos:
            if p.poll() is not None:
                seg_jobs[f"{j[0]}_s{j[1]}"] = time.time() - ti
                if p.returncode != 0:
                    falhas.append(j)
        ativos = [(p, j, ti) for p, j, ti in ativos if p.poll() is None]
        while jobs and len(ativos) < a.paralelo:
            b, s = jobs.pop(0)
            out = dir_ / f"{b}_s{s}.json"
            if out.exists():
                continue
            cmd = [PY, str(AQUI / "brinquedo_r5.py"), "--braco", b, "--semente", str(s), "--ae", str(AE), "--saida", str(out),
                   "--dispositivo", a.dispositivo, "--encolhe", *ENC] + (["--rapido"] if a.rapido else [])
            ativos.append((subprocess.Popen(cmd, stdout=open(dir_ / f"log_{b}_s{s}.txt", "w"), stderr=subprocess.STDOUT), (b, s), time.time()))
            print(f"[{time.time() - t0:6.0f}s] iniciou {b} s{s}", flush=True)
        time.sleep(3)
    print(f"[{time.time() - t0:6.0f}s] jobs terminaram; falhas: {falhas}", flush=True)
    sys.path.insert(0, str(LACO.parent / "CALM_T6/src"))
    from calm_t6.registro import metadados, salvar_json
    res = analisar(dir_, B=500 if a.rapido else 5000, rapido=a.rapido)
    print(json.dumps(res, indent=1, default=float)[:5000], flush=True)
    salvar_json(Path(a.saida), {"meta": metadados(f"r5 F-beta-pequeno-16k (parte {a.parte}, 3050)", dispositivo=a.dispositivo,
                                                  segundos_total=time.time() - t0, segundos_por_job=seg_jobs, falhas=falhas),
                                "config": {**vars(a), "dir_bracos": str(dir_), "jobs": PARTES[a.parte], "ae": str(AE),
                                           "controle_b1_r32": f"passos16k da R3 ({D_REC})", "r4_b025_s0": str(D_R4),
                                           "encolhe": ENC},
                                "resultados": res})
    print("salvo em", a.saida)
    sys.exit(1 if falhas else 0)


if __name__ == "__main__":
    main()
