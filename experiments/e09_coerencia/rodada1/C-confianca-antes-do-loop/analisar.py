"""C-confianca-antes-do-loop (N0): estudo de evento da concentração dos votos no passo de entrada do loop.
Ver PLANO.md. Uso (Linux): CALM_T6/.venv/bin/python experimentos/_laco/rodada1/C-confianca-antes-do-loop/analisar.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

AQUI = Path(__file__).resolve().parent
EXP = AQUI.parents[2]
sys.path.insert(0, str(AQUI))
sys.path.insert(0, str(EXP / "CALM_T6" / "src"))
from lacos import analisar_sequencia  # noqa: E402
from calm_t6.registro import metadados, salvar_json  # noqa: E402
from calm_t6.upstream import carregar_tokenizer  # noqa: E402

K, PASSOS, CONT = 4, 16, 4
B = 5000
rng = np.random.default_rng(0)
FONTES = {
    "E03": {"base": EXP / "E03-geracao-n-escala/resultados/e03_geracao_20261205-231345",
            "chave": ["modelo", "T", "N"], "medida": "max_rep"},
    "E05": {"base": EXP / "E05-amostragem-geracao/resultados/e05_geracao_20261206-013739",
            "chave": ["modelo", "config"], "medida": "repetidas"},
}


def boot(x, n=B):
    x = np.asarray(x, float)
    if len(x) < 2:
        return [None, None]
    m = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def d_evento(serie, e):
    """log(medida no passo e) − log(mediana dos passos < e). Exige e >= 2."""
    if e < 2 or e >= len(serie):
        return None
    return float(np.log(serie[e]) - np.log(np.median(serie[:e])))


def resumir_d(ds, razao_alvo=3.0):
    ds = [x for x in ds if x is not None]
    if not ds:
        return {"n": 0}
    ds = np.array(ds)
    ic = boot(ds)
    return {"n": int(len(ds)), "media_d": float(ds.mean()), "ic95_media_d": ic,
            "razao_geom": float(np.exp(ds.mean())), "ic95_razao_geom": [float(np.exp(v)) if v is not None else None for v in ic],
            "frac_razao_ge_3": float(np.mean(ds >= np.log(razao_alvo))),
            "frac_razao_ge_2": float(np.mean(ds >= np.log(2))),
            "frac_razao_le_1": float(np.mean(ds <= 0)),
            "mediana_razao": float(np.exp(np.median(ds)))}


def main():
    tok = carregar_tokenizer("m")
    res, todas = {}, []
    for fonte, cfg in FONTES.items():
        txt = pd.read_csv(str(cfg["base"]) + ".csv")
        pas = pd.read_csv(str(cfg["base"]) + "_passos.csv")
        if fonte == "E05":
            txt = txt[txt.config.str.startswith("oficial")]
            pas = pas[pas.config.str.startswith("oficial")].copy()
            pas["N"] = pas.config.str.extract(r"N=(\d+)").astype(int)
            pas["repetidas"] = pas["N"] - pas["distintos"] + 1
        chave = cfg["chave"] + ["prompt_id", "semente"]
        grupos_p = {k: g for k, g in pas.groupby(chave, sort=False)}
        for k, g in txt.groupby(chave, sort=False):
            if k not in grupos_p:      # T = 1 (uma amostra) não tem log por passo
                continue
            gp = grupos_p[k]
            assert len(gp) == PASSOS * CONT, (k, len(gp))
            med = gp[cfg["medida"]].to_numpy(float).reshape(PASSOS, CONT)   # ordem do log: (passo, continuação)
            pids = tok(g.prompt_txt.iloc[0], add_special_tokens=False)["input_ids"]
            for _, r in g.iterrows():
                c = tok(str(r.texto) if isinstance(r.texto, str) else "", add_special_tokens=False)["input_ids"]
                a = analisar_sequencia(pids, c)
                serie = med[:, int(r.continuacao)]
                todas.append({"fonte": fonte, "cond": " ".join(str(x) for x in k[:len(cfg["chave"])]),
                              "prompt_id": k[-2], "semente": int(k[-1]), "continuacao": int(r.continuacao),
                              "n_tokens_retok": len(c), "loop": a["loop"], "estrita": a["estrita"],
                              "inicio": a["inicio"], "frouxa_inicio": a["frouxa_inicio"], "serie": serie.tolist()})
    conds = sorted({(t["fonte"], t["cond"]) for t in todas})
    for fonte, cond in conds:
        gs = [t for t in todas if t["fonte"] == fonte and t["cond"] == cond]
        sai = {}
        for defin in ("principal", "estrita", "frouxa"):
            def ent(t):
                if defin == "frouxa":
                    return None if t["frouxa_inicio"] is None else t["frouxa_inicio"] // K
                if not t["loop"] or (defin == "estrita" and not t["estrita"]):
                    return None
                return t["inicio"] // K
            com = [t for t in gs if ent(t) is not None]
            sem = [t for t in gs if ent(t) is None]
            entradas = [ent(t) for t in com]
            d0 = [d_evento(t["serie"], ent(t)) for t in com]
            d1 = [d_evento(t["serie"], ent(t) + 1) if ent(t) + 1 < PASSOS else None for t in com]
            # janela [e, e+1] (máximo) contra mediana dos anteriores a e
            dj = []
            for t in com:
                e = ent(t)
                if 2 <= e < PASSOS - 1:
                    s = t["serie"]; dj.append(float(np.log(max(s[e], s[e + 1])) - np.log(np.median(s[:e]))))
            # controle: passos fictícios em gerações sem loop, sorteados da distribuição empírica das entradas
            ent_validas = [e for e in entradas if e >= 2]
            dc = []
            if ent_validas and sem:
                for rep in range(20):
                    for t in sem:
                        dc.append(d_evento(t["serie"], int(rng.choice(ent_validas))))
            # controle por geração (média das 20 réplicas) para o bootstrap não inflar n
            dc_g = []
            if ent_validas and sem:
                for t in sem:
                    v = [d_evento(t["serie"], int(e)) for e in rng.choice(ent_validas, 20)]
                    dc_g.append(float(np.mean(v)))
            # diferença entre loop e controle
            r0, rc = resumir_d(d0), resumir_d(dc_g)
            sai[defin] = {"geracoes": len(gs), "com_loop": len(com), "sem_loop": len(sem),
                          "entrada_mediana_passo": float(np.median(entradas)) if entradas else None,
                          "loops_entrada_antes_do_passo_2": int(sum(e < 2 for e in entradas)),
                          "entrada": r0, "passo_seguinte": resumir_d(d1), "janela_entrada_mais_1": resumir_d(dj),
                          "controle_sem_loop": rc,
                          "medida_mediana_geral": float(np.median([x for t in gs for x in t["serie"]])),
                          "frac_passos_medida_1": float(np.mean([x == 1 for t in gs for x in t["serie"]])),
                          "d_loop": [x for x in d0 if x is not None], "d_controle": dc_g}
        res[f"{fonte} | {cond}"] = sai
        p = sai["principal"]
        print(f"{fonte} {cond:22s} loops {p['com_loop']:2d}/{p['geracoes']} entrada {p['entrada'].get('razao_geom')} "
              f"IC {p['entrada'].get('ic95_razao_geom')} ≥3: {p['entrada'].get('frac_razao_ge_3')} | ctrl "
              f"{p['controle_sem_loop'].get('razao_geom')} {p['controle_sem_loop'].get('ic95_razao_geom')} | "
              f"frac max_rep=1: {p['frac_passos_medida_1']:.2f}")
    # agregado E03 (todas as condições), definição principal
    agreg = {}
    for fonte in FONTES:
        for defin in ("principal", "estrita", "frouxa"):
            dl = np.array([x for k, v in res.items() if k.startswith(fonte) for x in v[defin]["d_loop"]])
            dcn = np.array([x for k, v in res.items() if k.startswith(fonte) for x in v[defin]["d_controle"]])
            bl = dl[rng.integers(0, len(dl), (B, len(dl)))].mean(1)
            bc = dcn[rng.integers(0, len(dcn), (B, len(dcn)))].mean(1)
            dif = bl - bc
            agreg[f"{fonte} | {defin}"] = {
                "loop": resumir_d(dl), "controle_sem_loop": resumir_d(dcn),
                "dif_media_d_loop_menos_controle": float(dl.mean() - dcn.mean()),
                "ic95_dif": [float(np.percentile(dif, 2.5)), float(np.percentile(dif, 97.5))],
                "razao_loop_sobre_controle": float(np.exp(dl.mean() - dcn.mean())),
                "razoes_por_condicao": {k: v[defin]["entrada"].get("razao_geom") for k, v in res.items() if k.startswith(fonte)}}
            a = agreg[f"{fonte} | {defin}"]
            print(f"AGREGADO {fonte} {defin:9s} loop n={a['loop']['n']} razão {a['loop']['razao_geom']:.2f} "
                  f"IC {a['loop']['ic95_razao_geom']} ≥3 {a['loop']['frac_razao_ge_3']:.2f} | ctrl "
                  f"{a['controle_sem_loop']['razao_geom']:.2f} {a['controle_sem_loop']['ic95_razao_geom']} | "
                  f"loop/ctrl {a['razao_loop_sobre_controle']:.2f} IC dif d {a['ic95_dif']}")
    saida = {"meta": metadados("r1 C-confianca-antes-do-loop (N0): concentração dos votos no passo de entrada do loop",
                               entradas={k: str(v["base"].relative_to(EXP)) for k, v in FONTES.items()},
                               tokenizador="CALM-M (re-tokenização; o E03/E05 não gravaram ids)"),
             "config": {"K": K, "passos": PASSOS, "bootstrap": B, "semente": 0,
                        "medida_E03": "max_rep (maior contagem de um bloco entre as N amostras)",
                        "medida_E05": "repetidas = N − distintos + 1 (configs oficiais; o E05 não gravou max_rep)",
                        "d": "log medida(passo de entrada) − log mediana(medida nos passos anteriores), entrada ≥ 2"},
             "resultado": res, "agregado": agreg, "por_geracao": todas}
    salvar_json(AQUI / "resultado_n0.json", saida)


if __name__ == "__main__":
    main()
