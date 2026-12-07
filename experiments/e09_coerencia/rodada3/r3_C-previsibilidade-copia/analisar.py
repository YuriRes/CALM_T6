"""r3_C-previsibilidade-copia (N0, CPU): ρ parcial entre a previsibilidade GPT-2 do contexto (blocos t−3..t) e o
log(colisão) da cabeça do CALM-M no passo t (r2_E-cascata-controle), controlando tipo de contexto e cópia de 4-gramas.
Ver PLANO.md.  Uso: CALM_T6/.venv/bin/python analisar.py [--rapido] [--saida resultado_n0.json]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

AQUI = Path(__file__).resolve().parent
EXP = AQUI.parents[2]
os.environ.setdefault("HF_HOME", str(EXP.parent / "_dados" / "hf"))
sys.path.insert(0, str(AQUI))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.stats import rankdata, spearmanr  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from alinhar import surpresa_por_token_calm  # noqa: E402
from calm_t6.paths import WIKITEXT_TESTE  # noqa: E402
from calm_t6.registro import metadados, salvar_json  # noqa: E402
from calm_t6.upstream import carregar_tokenizer  # noqa: E402

FONTE = EXP / "_spark/calm-fila/r2_E-cascata-controle.json"
K, NB, NPERM = 4, 5000, 5000


def rep4_em(seq, alvo_ini, alvo_fim):
    """fração dos 4-gramas que TERMINAM em [alvo_ini, alvo_fim) e já apareceram antes em seq."""
    vistos, rep, tot = set(), 0, 0
    for i in range(len(seq) - 3):
        g = tuple(seq[i:i + 4])
        fim = i + 3
        if alvo_ini <= fim < alvo_fim:
            tot += 1
            rep += g in vistos
        vistos.add(g)
    return rep / max(tot, 1)


def rho_parcial(x, y, tipos, covs):
    rx, ry = rankdata(x), rankdata(y)
    cols = [np.ones(len(x))]
    ut = sorted(set(tipos))
    for u in ut[1:]:
        cols.append(np.array([t == u for t in tipos], float))
    for c in covs:
        cols.append(rankdata(c))
    Z = np.column_stack(cols)
    res = lambda v: v - Z @ np.linalg.lstsq(Z, v, rcond=None)[0]
    ex, ey = res(rx), res(ry)
    den = math.sqrt((ex ** 2).sum() * (ey ** 2).sum())
    return float((ex * ey).sum() / den) if den > 0 else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rapido", action="store_true")
    ap.add_argument("--saida", default=str(AQUI / "resultado_n0.json"))
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    t0 = time.time()
    d = json.loads(FONTE.read_text())
    cfg = d["config"]
    Lp, L = cfg["comprimento_prompt"], cfg["novos"]
    N = cfg["n_medida"]
    piso = 1 / (N * (N - 1))
    tc = carregar_tokenizer(cfg["modelo"])
    docs = [json.loads(l)["text"] for l in WIKITEXT_TESTE.read_text(encoding="utf-8").splitlines()]
    escolhidos = []
    for di in range(0, len(docs), 3):           # idêntico ao r2 E-cascata
        ids = tc(docs[di])["input_ids"]
        if len(ids) >= Lp + L:
            escolhidos.append((di, ids[:Lp], ids[Lp:Lp + L]))
        if len(escolhidos) == cfg["prompts"]:
            break
    textos = d["textos"]
    # conferências: documento e contexto humano
    conf = {"documento_confere": all(escolhidos[t["prompt_id"]][0] == t["documento"] for t in textos),
            "humano_confere": all(t["tokens"] == escolhidos[t["prompt_id"]][2] for t in textos if t["contexto"] == "humano")}
    if args.rapido:
        textos = [t for t in textos if t["prompt_id"] < 2]
    col = {(l["contexto"], l["semente"], l["prompt_id"], l["passo"]): l for l in d["por_passo"]}
    tl = AutoTokenizer.from_pretrained("gpt2")
    lm = AutoModelForCausalLM.from_pretrained("gpt2", torch_dtype=torch.float32).eval()
    linhas = []
    for t in textos:
        if not t["valida"] or len(t["tokens"]) != L:
            continue
        pids = escolhidos[t["prompt_id"]][1]
        r = surpresa_por_token_calm(lm, tl, tc, pids, t["tokens"])
        lp = -r["surpresa"]
        seq = list(pids) + list(t["tokens"])
        for passo in (2, 8, 16):
            a = max(0, (passo - 4) * K)
            b = passo * K
            a2, b2 = max(0, (passo - 5) * K), (passo - 1) * K          # sensibilidade: blocos t−4..t−1
            l = col.get((t["contexto"], t["semente"], t["prompt_id"], passo))
            if l is None:
                continue
            linhas.append({"contexto": t["contexto"], "semente": t["semente"], "prompt_id": t["prompt_id"], "passo": passo,
                           "prev": float(lp[a:b].mean()), "prev_antes": float(lp[a2:b2].mean()) if b2 > a2 else float("nan"),
                           "log_colisao": math.log(max(l["colisao"], piso)), "no_piso": l["colisao"] == 0,
                           "rep4_contexto": t["repeticao_4gramas"],
                           "rep4_blocos_medidos": rep4_em(seq, Lp + a, Lp + b),
                           "loop": bool(t.get("loop"))})
        print(f"[gpt2] {t['contexto']} s{t['semente']} p{t['prompt_id']} ({time.time() - t0:.0f}s)", flush=True)

    def analisar(sub, x_nome="prev", semente=0):
        x = np.array([l[x_nome] for l in sub]); y = np.array([l["log_colisao"] for l in sub])
        ok = ~np.isnan(x)
        sub = [l for l, o in zip(sub, ok) if o]; x, y = x[ok], y[ok]
        tipos = [l["contexto"] for l in sub]
        covs = [np.array([l["rep4_contexto"] for l in sub]), np.array([l["rep4_blocos_medidos"] for l in sub])]
        rp = rho_parcial(x, y, tipos, covs)
        # bootstrap por prompt
        pr = np.array([l["prompt_id"] for l in sub])
        up = np.unique(pr)
        rng = np.random.default_rng(semente)
        bs = []
        for _ in range(NB):
            idx = np.concatenate([np.where(pr == p)[0] for p in rng.choice(up, len(up))])
            if len(set(tipos[i] for i in idx)) < 2:
                continue
            bs.append(rho_parcial(x[idx], y[idx], [tipos[i] for i in idx], [c[idx] for c in covs]))
        # permutação dentro do tipo
        perm = []
        tarr = np.array(tipos)
        for _ in range(NPERM):
            xp = x.copy()
            for u in np.unique(tarr):
                m = np.where(tarr == u)[0]
                xp[m] = x[rng.permutation(m)]
            perm.append(rho_parcial(xp, y, tipos, covs))
        perm = np.array(perm)
        por_tipo = {}
        for u in sorted(set(tipos)):
            m = tarr == u
            s = spearmanr(x[m], y[m]).statistic if m.sum() >= 4 and np.std(y[m]) > 0 else float("nan")
            por_tipo[u] = {"n": int(m.sum()), "rho_spearman": float(s), "prev_media": float(x[m].mean()),
                           "log_colisao_media": float(y[m].mean()), "fracao_no_piso": float(np.mean([l["no_piso"] for l, mm in zip(sub, m) if mm]))}
        return {"n": len(sub), "rho_parcial": rp, "ic95_boot_prompt": [float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))],
                "rho_simples_agregado": float(spearmanr(x, y).statistic),
                "nulo_permutacao_dentro_tipo": {"media": float(perm.mean()), "p95": float(np.percentile(perm, 95)),
                                                "p_unilateral": float((np.sum(perm >= rp) + 1) / (len(perm) + 1))},
                "por_tipo": por_tipo}

    res = {}
    for passo in (16, 8, 2):
        sub = [l for l in linhas if l["passo"] == passo]
        res[f"passo_{passo}"] = {
            "principal_blocos_t-3..t": analisar(sub, "prev", passo),
            "sensibilidade_blocos_t-4..t-1": analisar(sub, "prev_antes", passo + 100),
            "sem_4grama_repetido": analisar([l for l in sub if l["rep4_blocos_medidos"] == 0 and l["rep4_contexto"] == 0], "prev", passo + 200),
            "sem_humano_loop": analisar([l for l in sub if l["contexto"] != "humano_loop"], "prev", passo + 300),
            "fora_do_piso": analisar([l for l in sub if not l["no_piso"]], "prev", passo + 400),
        }
        r = res[f"passo_{passo}"]["principal_blocos_t-3..t"]
        print(f"passo {passo}: rho_parcial {r['rho_parcial']:.3f} {np.round(r['ic95_boot_prompt'], 3)} "
              f"nulo p95 {r['nulo_permutacao_dentro_tipo']['p95']:.3f}; sem rep: {res[f'passo_{passo}']['sem_4grama_repetido']['rho_parcial']:.3f} "
              f"(n={res[f'passo_{passo}']['sem_4grama_repetido']['n']})", flush=True)
    p16 = res["passo_16"]
    pr, sr = p16["principal_blocos_t-3..t"], p16["sem_4grama_repetido"]
    prev = {"rho_parcial_ge_0_5_ic_exclui_0_3": {"valor": pr["rho_parcial"], "ic95": pr["ic95_boot_prompt"],
                                                  "cumpre": pr["rho_parcial"] >= 0.5 and pr["ic95_boot_prompt"][0] > 0.3},
            "rho_sem_repeticao_ge_0_4": {"valor": sr["rho_parcial"], "n": sr["n"], "cumpre": sr["rho_parcial"] >= 0.4},
            "falsifica_rho_parcial_lt_0_2": pr["rho_parcial"] < 0.2}
    leitura = ("corroborada (unifica E-cascata e C-excesso-loop)" if prev["rho_parcial_ge_0_5_ic_exclui_0_3"]["cumpre"] else
               "falsificada" if prev["falsifica_rho_parcial_lt_0_2"] else
               "intermediária: ρ em [0,2; 0,5) → candidata ao N1 E-cascata-T na R4" if pr["rho_parcial"] < 0.5 else
               "ρ ≥ 0,5 mas IC não exclui 0,3 (inconclusiva)")
    salvar_json(Path(args.saida), {
        "meta": metadados("r3 C-previsibilidade-copia N0: previsibilidade GPT-2 × concentração da cabeça (E-cascata)",
                          id="r3_C-previsibilidade-copia", segundos=time.time() - t0),
        "config": {"fonte": str(FONTE.relative_to(EXP)), "N_medida": N, "piso": piso, "lm": "gpt2 124M CPU",
                   "previsibilidade": "média do logp GPT-2 por token do CALM (surpresa distribuída por sobreposição de caracteres) nos blocos t−3..t, condicionado a prompt + contexto anterior",
                   "covariaveis": "dummies de tipo + rank(rep4 do contexto) + rank(rep4 dos 4-gramas que terminam nos blocos medidos, com prompt)",
                   "bootstrap": f"por prompt ({NB})", "permutacao": f"previsibilidade dentro do tipo ({NPERM})", "rapido": args.rapido},
        "conferencias": conf, "resultados": res, "previsoes": prev, "leitura": leitura, "linhas": linhas})
    print(json.dumps(prev, indent=1, ensure_ascii=False), leitura)


if __name__ == "__main__":
    main()
