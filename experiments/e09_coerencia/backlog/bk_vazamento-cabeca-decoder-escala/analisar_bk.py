"""bk_vazamento-cabeca-decoder-escala — análise N0 (CPU): junta a etapa CALM (Spark) e as 4 partes da 3050.

Por modelo (M, L, XL), nas posições abertas pontuadas: diferenças pareadas de medianas por posição entre braços (as do r5_B
+ b_r), bootstrap por documento (comum.boot_docs, B=5000); raio (tr Σ_cab/tr Σ_post, viés, PR, Spearman, raios), fronteira,
razão raio/fronteira por posição (raio_med_x_mu / fronteira_mu_cabeca), exatidão por braço, reprojeção (Spearman intra-posição),
cobertura n=128 (oficial, f, f_iso) e os vereditos do r5_B com os MESMOS limiares. Escala: c − verdadeiro, c_M − c_XL,
c_L − c_XL, c_M − c_L, c − Pythia-410m, c − GPT-2-medium e a razão raio/fronteira entre modelos (pareado por posição).
Uso: python3 analisar_bk.py --calm SPARK.json --ref REF.json --partes M.json L.json XL.json --saida X.json [--B 5000]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
from comum import boot_docs  # noqa: E402

PARES = (("e", "c"), ("d", "verdadeiro"), ("b", "c"), ("b_r", "c"), ("b2", "c"), ("a", "c"), ("c", "verdadeiro"),
         ("e", "verdadeiro"), ("e", "b2"), ("b", "b2"), ("b_r", "b2"), ("f", "c"), ("f", "f_iso"), ("f_iso", "c"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calm", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--partes", nargs="+", required=True)
    ap.add_argument("--saida", required=True)
    ap.add_argument("--B", type=int, default=5000)
    a = ap.parse_args()
    t0 = time.time()
    C = json.load(open(a.calm))
    R = json.load(open(a.ref))
    h = C["config"]["sha256_posicoes"]
    assert R["config"]["sha256_posicoes"] == h
    ref = {(l["doc"], l["j"]): l for l in R["por_posicao"]}
    P = {}
    for f in a.partes:
        x = json.load(open(f))
        assert x["config"]["sha256_posicoes"] == h
        P[x["config"]["parte"]] = {(l["doc"], l["j"]): l for l in x["por_posicao"]}
    mods = [m for m in ("m", "l", "xl") if m in P]
    S = {m: {(l["doc"], l["j"]): l for l in C["resultado"][m]["por_posicao"]} for m in mods}
    comuns = sorted(set.intersection(*[set(P[m]) for m in mods]) & set(ref))
    docs = [k[0] for k in comuns]
    media, razao, mediana = boot_docs(docs, B=a.B)
    nan = lambda v: np.nan if v is None else v
    out = {"n_posicoes_comuns": len(comuns), "n_docs": len(set(docs)), "por_modelo": {}, "escala": {},
           "selecao": {m: json.load(open(f))["config"]["selecao"] for m, f in zip(mods, a.partes)}}
    med = {}
    for m in mods:
        M = {b: np.array([nan(P[m][k]["med"][b]) for k in comuns]) for b in P[m][comuns[0]]["med"]}
        med[m] = M
        an = {"mediana_por_braco": {b: float(np.nanmedian(v)) for b, v in M.items()}}
        for x, y in PARES:
            if x in M and y in M:
                an[f"{x}-{y}"] = media(M[x] - M[y])
        st = [S[m][k] for k in comuns]
        arr = lambda c: np.array([s[c] for s in st], float)
        rf = arr("raio_med_x_mu") / arr("fronteira_mu_cabeca")
        rad = {"razao_tr_mediana": mediana(arr("razao_tr")), "razao_tr_somas": razao(arr("trS_cab"), arr("trS_post")),
               "vies_frac_mediana": mediana(arr("vies_frac")), "vies_frac_somas": razao(arr("vies2"), arr("e_dist2")),
               "spearman_var_sigma2_media": media(arr("spearman_var_sigma2")), "pr_mediana": float(np.median(arr("pr"))),
               "raio_med_x_m": mediana(arr("raio_med_x_m")), "raio_med_x_mu": mediana(arr("raio_med_x_mu")),
               "fronteira_mu_cabeca": mediana(arr("fronteira_mu_cabeca")), "fronteira_mu_aleat": float(np.median(arr("fronteira_mu_aleat"))),
               "fronteira_m_cabeca": float(np.median(arr("fronteira_m_cabeca"))), "censura_mu": float(arr("censura_mu").mean()),
               "razao_raio_fronteira_mediana": mediana(rf),
               "frac_dec_mu_true_correto": float(np.mean([s["dec_mu_correto"] for s in st])),
               "exato_por_braco": {b: float(np.mean([s["exato"][b] for s in st])) for b in st[0]["exato"]},
               "controle_razao_tr_mediana": float(np.median([s["controle"]["razao_tr"] for s in st]))}
        rho = [P[m][k].get("rho_reproj") for k in comuns]
        reproj = {"spearman_intra_posicao_media": media([nan(r) for r in rho])}
        pool = list(S[m].values())
        cob = {"abertas_pontuadas": {c: float(np.mean([s["cobertura_128"][c] for s in st])) for c in ("oficial", "f", "f_iso")},
               "pool_todo": {c: float(np.mean([s["cobertura_128"][c] for s in pool])) for c in ("oficial", "f", "f_iso")},
               "n_pool": len(pool)}
        ec, bc, dv = an["e-c"], an["b-c"], an["d-verdadeiro"]
        if ec["ponto"] >= 10 and ec["ic95"][0] > 0:
            v_ab = "localizacao"
        elif ec["ponto"] <= 3 and abs(bc["ponto"]) <= 5:
            v_ab = "dispersao_decoder"
        elif ec["ponto"] <= 3 and bc["ponto"] > 5 and bc["ic95"][0] > 0:
            v_ab = "forma"
        else:
            v_ab = "intermediario"
        brc = an["b_r-c"]
        vered = {"a_e": v_ab, "pontuador_confirmado_d_exato_ge_0_95": bool(rad["exato_por_braco"]["d"] >= 0.95),
                 "d_a_1_nat_do_verdadeiro": bool(abs(dv["ponto"]) <= 1), "localizacao_falsificada_e_c_le_3": bool(ec["ponto"] <= 3),
                 "b_a_5_nats_de_c": bool(abs(bc["ponto"]) <= 5), "b_r_a_5_nats_de_c": bool(abs(brc["ponto"]) <= 5),
                 "raio_razao_em_0_7_1_4": bool(0.7 <= rad["razao_tr_mediana"]["ponto"] <= 1.4),
                 "dispersao_excessiva_razao_ge_2_ic_gt_1_4": bool(rad["razao_tr_mediana"]["ponto"] >= 2 and rad["razao_tr_mediana"]["ic95"][0] > 1.4),
                 "spearman_var_ge_0_5": bool(rad["spearman_var_sigma2_media"]["ponto"] >= 0.5),
                 "vies_ge_50pc": bool(rad["vies_frac_mediana"]["ponto"] >= 0.5), "pr_le_64": bool(rad["pr_mediana"] <= 64),
                 "reprojecao_rho_lt_0_ic": bool(reproj["spearman_intra_posicao_media"]["ic95"][1] < 0),
                 "raio_maior_que_fronteira_ic": bool(rad["razao_raio_fronteira_mediana"]["ic95"][0] > 1)}
        out["por_modelo"][m] = {"analise": an, "raio": rad, "reprojecao": reproj, "cobertura_128": cob, "veredito": vered}
    Rm = {g: np.array([nan(ref[k]["med"][g]) for k in comuns]) for g in ("pythia410m", "gpt2medium", "verdadeiro")}
    esc = {}
    for m in mods:
        esc[f"c_{m}-pythia410m"] = media(med[m]["c"] - Rm["pythia410m"])
        esc[f"c_{m}-gpt2medium"] = media(med[m]["c"] - Rm["gpt2medium"])
    for x, y in (("m", "xl"), ("l", "xl"), ("m", "l")):
        if x in mods and y in mods:
            esc[f"c_{x}-c_{y}"] = media(med[x]["c"] - med[y]["c"])
            esc[f"e_{x}-e_{y}"] = media(med[x]["e"] - med[y]["e"])
            rx = np.array([S[x][k]["raio_med_x_mu"] / S[x][k]["fronteira_mu_cabeca"] for k in comuns])
            ry = np.array([S[y][k]["raio_med_x_mu"] / S[y][k]["fronteira_mu_cabeca"] for k in comuns])
            esc[f"razao_raio_fronteira_{x}-{y}"] = media(rx - ry)
            tx = np.array([S[x][k]["razao_tr"] for k in comuns]); ty = np.array([S[y][k]["razao_tr"] for k in comuns])
            esc[f"log_razao_tr_{x}-{y}"] = media(np.log(tx) - np.log(ty))
    esc["verdadeiro_ref_mediana"] = float(np.nanmedian(Rm["verdadeiro"]))
    out["escala"] = esc
    rec = {"meta": {"descricao": "bk_vazamento-cabeca-decoder-escala: análise N0", "segundos": time.time() - t0,
                    "fontes": {"calm": a.calm, "ref": a.ref, "partes": a.partes}, "data": time.strftime("%Y-%m-%d %H:%M")},
           "config": {"B": a.B, "sha256_posicoes": h, "pares": PARES}, "resultado": out}
    Path(a.saida).write_text(json.dumps(rec, indent=1, ensure_ascii=False, default=float))
    print(json.dumps({m: out["por_modelo"][m]["veredito"] for m in mods}, indent=1))
    print(json.dumps({k: (v["ponto"], v["ic95"]) if isinstance(v, dict) else v for k, v in esc.items()}, indent=1))


if __name__ == "__main__":
    main()
