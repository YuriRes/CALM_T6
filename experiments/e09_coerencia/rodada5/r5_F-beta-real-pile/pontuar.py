"""r5_F-beta-real-pile — etapa 3050: pontuação reversa Pythia-1b das amostras das 3 cabeças (oficial, β=1, β=0,25) e veredito.

Lê o JSON da etapa Spark (rodar.py). Mesmo pontuador e mesma retokenização do r4_C-vazamento-reverso (pontuar_blocos, cópia
em pontuar_r4.py): contexto = texto Llama do prefixo → tokens Pythia com BOS, últimos 256; bloco = texto Llama dos 4 ids,
tokenizado SEPARADAMENTE; log p_rev = Σ log p_Pythia-1b (nats/bloco). Blocos com id ≥ 128000 ou só espaço ficam de fora
(contados). Por posição: mediana de log p_rev nas amostras válidas (≥ 8). Métrica principal: média nas 60 posições da
diferença pareada mediana(β=0,25) − mediana(β=1), IC95% bootstrap por documento (5000, semente 0). Secundárias: β − oficial.
Veredito (critério registrado): N3-β proposto se Δ ≥ +3 nats/bloco com IC>0, razão de cobertura n=128 (β=0,25/β=1) com IC
superior ≥ 1, BrierLM aproximado sem piora > 2% e ES sem piora > 1% (WikiText e Pile, β=0,25 contra β=1). Δ < 1 → sem base.
Uso: $PY rodada5/r5_F-beta-real-pile/pontuar.py --spark ../_spark/calm-fila/r5_F-beta-real-pile.json --saida X.json [--rapido]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

AQUI = Path(__file__).resolve().parent
os.environ.setdefault("HF_HOME", str(AQUI.parents[3] / "_dados" / "hf"))
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
sys.path.insert(0, str(AQUI))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from amostrador_lm import AmostradorLM  # noqa: E402
from pontuar_r4 import pontuar_blocos, PONTUADOR, MIN_VALIDAS  # noqa: E402

from calm_t6.registro import metadados, salvar_json  # noqa: E402
from calm_t6.upstream import carregar_tokenizer  # noqa: E402

CABS = ("oficial", "b1", "b025")


def boot_docs(v, docs, B=5000, semente=0):
    v = np.asarray(v, float)
    ok = np.isfinite(v)
    v, d = v[ok], np.asarray(docs)[ok]
    ud = np.unique(d)
    grupos = [v[d == u] for u in ud]
    rng = np.random.default_rng(semente)
    reps = []
    for _ in range(B):
        s = rng.integers(0, len(ud), len(ud))
        reps.append(np.concatenate([grupos[i] for i in s]).mean())
    return {"media": float(v.mean()), "mediana": float(np.median(v)), "ic95": [float(x) for x in np.percentile(reps, [2.5, 97.5])],
            "n": int(len(v))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spark", required=True)
    ap.add_argument("--saida", required=True)
    ap.add_argument("--rapido", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    S = json.load(open(a.spark))
    if S.get("veredito") == "nao_aplicavel":
        salvar_json(Path(a.saida), {"meta": metadados("r5 F-beta-real-pile (3050): não aplicável"), "veredito": "nao_aplicavel",
                                    "condicao": S.get("condicao")})
        print("nao_aplicavel")
        return
    dev = "cuda"
    tl = carregar_tokenizer("m")
    pos = S["vazamento_amostras"]["posicoes"]
    blocos = S["vazamento_amostras"]["blocos"]
    if a.rapido:
        pos = pos[:2]
    sc = AmostradorLM(PONTUADOR, dev)
    linhas, especiais = [], {c: 0 for c in CABS}
    for i, p in enumerate(pos):
        r = {"doc": p["doc"], "j": p["j"]}
        for c in CABS:
            txt = []
            for b in blocos[c][i]:
                t = tl.decode(b, clean_up_tokenization_spaces=False)
                if any(x >= 128000 for x in b) or not t.strip():
                    especiais[c] += 1
                    continue
                txt.append(t)
            lps, _ = pontuar_blocos(sc, p["ctx"], txt) if txt else ([], [])
            r[c] = float(np.median(lps)) if len(lps) >= MIN_VALIDAS else float("nan")
            r[f"n_{c}"] = len(lps)
            r[f"distintos_{c}"] = len(set(txt)) / max(1, len(txt))
        vt = tl.decode(p["verdadeiro"], clean_up_tokenization_spaces=False)
        r["verdadeiro"] = float(pontuar_blocos(sc, p["ctx"], [vt])[0][0])
        linhas.append(r)
    docs = [l["doc"] for l in linhas]
    dif = {f"{x}_menos_{y}": boot_docs([l[x] - l[y] for l in linhas], docs) for x, y in
           (("b025", "b1"), ("b025", "oficial"), ("b1", "oficial"))}
    nivel = {c: float(np.nanmedian([l[c] for l in linhas])) for c in (*CABS, "verdadeiro")}
    d = dif["b025_menos_b1"]
    cob = S["cobertura"]["razao_b025_sobre_b1"]
    rg = S["resumo_guardas"]
    g_brier = all(rg[n]["brierlm_rel_b025_b1"]["valor"] >= 0.98 for n in rg)
    g_es = all(rg[n]["es_rel_b025_b1"]["valor"] <= 1.01 for n in rg)
    par = S["paridade"]
    par_ok = bool(par["hash_passo0_identico"] and par["forward_oficial"]["passa"])
    crit = {"delta_ge_3_ic_gt_0": bool(d["media"] >= 3 and d["ic95"][0] > 0), "cobertura_ic_sup_ge_1": bool(cob["ic95"][1] >= 1),
            "brierlm_sem_piora_2pc": bool(g_brier), "es_sem_piora_1pc": bool(g_es), "paridade_passo0": par_ok}
    if not par_ok:
        vered = "INVALIDO (paridade no passo 0 falhou)"
    elif all(crit.values()):
        vered = "PROPOR N3-beta (1–2 h, juiz com 2 juízes) ao Gustavo"
    elif d["media"] < 1:
        vered = "N3-beta SEM BASE (ganho < 1 nat/bloco)"
    else:
        vered = "intermediario (não propõe N3-beta)"
    print(json.dumps({"dif": dif, "nivel": nivel, "criterios": crit, "veredito": vered}, indent=1))
    salvar_json(Path(a.saida), {
        "meta": metadados("r5 F-beta-real-pile (3050): vazamento reverso Pythia-1b das 3 cabeças + veredito", dispositivo=dev,
                          segundos_total=time.time() - t0,
                          pico_memoria_gpu_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2)),
        "config": {**vars(a), "pontuador": PONTUADOR, "min_validas": MIN_VALIDAS, "bootstrap": "5000 por documento, semente 0"},
        "diferencas_pareadas_nats_bloco": dif, "medianas_por_cabeca": nivel, "blocos_especiais_ou_vazios": especiais,
        "cobertura_spark": S["cobertura"], "resumo_guardas_spark": rg, "paridade_spark": par, "criterios": crit, "veredito": vered,
        "por_posicao": linhas})
    print("salvo em", a.saida)


if __name__ == "__main__":
    main()
