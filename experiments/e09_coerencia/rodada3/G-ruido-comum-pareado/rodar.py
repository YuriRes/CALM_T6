"""r3_G-ruido-comum-pareado (N1, Spark, CALM-M): números aleatórios comuns (CRN) tornam as comparações de geração pareadas?

Braços: modo ∈ {global (set_seed + gerador global + random), crn (ger_comum.Fonte)} × T ∈ {1/2, 1/3} (N=2000) × sementes.
Laço sem cache KV (o mesmo nos 4 braços), pesos fp32 + autocast bf16 (padrão do laço). Sanidade (1): CRN T=1/2 semente 0
gerado DUAS vezes em fp32 puro (sem autocast), --blocos-sanidade passos, deve sair idêntico; idem em bf16.
Métricas: passo de divergência T=1/2 × T=1/3 (mesma semente/modo), dp entre prompts de Δ=métrica(T=1/3)−métrica(T=1/2)
(rep4, log-ppl GPT-2) e razão dp(crn)/dp(global) com IC por bootstrap de prompts; controle nulo = mesmo braço (T=1/2), sementes 0×1.
Uso: python3 rodar.py --modelo m --saida X.json [--rapido] [--sem-ppl]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import g3_comum as G  # noqa: E402
import ger_comum as C  # noqa: E402
from prompts_r3 import prompts_r3  # noqa: E402

from calm_t6.registro import metadados, salvar_json  # noqa: E402
from calm_t6.upstream import carregar_calm, carregar_tokenizer, revisao_checkpoint  # noqa: E402

K = 4
NB = 5000


def divergencia(a, b):
    n = min(len(a), len(b)) // K
    for i in range(n):
        if a[i * K:(i + 1) * K] != b[i * K:(i + 1) * K]:
            return i, False
    return n, True


def por_prompt(ger, modo, metrica, ca, cb, sa=None, sb=None):
    """Δ = métrica(ca) − métrica(cb) por prompt (média sobre sementes pareadas)."""
    idx = {(g["modo"], g["condicao"], g["prompt_id"], g["semente"]): g for g in ger}
    out = {}
    for (m, c, pid, s), g in idx.items():
        if m != modo or c != ca or (sa is not None and s != sa):
            continue
        o = idx.get((modo, cb, pid, s if sb is None else sb))
        if o is None or g.get(metrica) is None or o.get(metrica) is None:
            continue
        out.setdefault(pid, []).append(g[metrica] - o[metrica])
    return {k: float(np.mean(v)) for k, v in out.items()}


def razao_dp(d_crn, d_glob, semente=0):
    pids = sorted(set(d_crn) & set(d_glob))
    x, y = np.array([d_crn[p] for p in pids]), np.array([d_glob[p] for p in pids])
    if len(pids) < 3:
        return None
    rng = np.random.default_rng(semente)
    rs = []
    for _ in range(NB):
        i = rng.integers(0, len(pids), len(pids))
        if y[i].std(ddof=1) > 0:
            rs.append(x[i].std(ddof=1) / y[i].std(ddof=1))
    r = float(x.std(ddof=1) / y.std(ddof=1)) if y.std(ddof=1) > 0 else None
    return {"n_prompts": len(pids), "dp_crn": float(x.std(ddof=1)), "dp_global": float(y.std(ddof=1)), "razao": r,
            "ic95": [float(np.percentile(rs, 2.5)), float(np.percentile(rs, 97.5))] if rs else None, "reducao": None if r is None else 1 - r,
            "media_crn": float(x.mean()), "media_global": float(y.mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", default="m")
    ap.add_argument("--saida", required=True)
    ap.add_argument("--sementes", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--prompts", type=int, default=20)
    ap.add_argument("--novos-tokens", type=int, default=128)
    ap.add_argument("--n-amostras", type=int, default=2000)
    ap.add_argument("--blocos-sanidade", type=int, default=8)
    ap.add_argument("--rapido", action="store_true", help="3 prompts, 16 tokens, N=200, sanidade 2 blocos")
    ap.add_argument("--sem-ppl", action="store_true")
    a = ap.parse_args()
    if a.rapido:
        a.prompts, a.novos_tokens, a.n_amostras, a.blocos_sanidade = 3, 16, 200, 2
    t0 = time.time()
    dev = G.dispositivo()
    tok = carregar_tokenizer(a.modelo)
    modelo = carregar_calm(a.modelo, dtype=torch.float32, device=dev)
    prompts = prompts_r3(tok, a.prompts)
    nb = a.novos_tokens // K

    def rodar(modo, inv, s, n_blocos, autocast):
        f = C.Fonte(modo == "crn", s)
        f.iniciar()
        conts, regs, _, seg = C.gerar(modelo, prompts, n_blocos, C.fazer_passo(modelo, inv, a.n_amostras, f), dev, autocast)
        return conts, regs, seg

    ger, passos, tempos = [], [], {}
    for modo in ("global", "crn"):
        for inv in (2, 3):
            for s in a.sementes:
                conts, regs, seg = rodar(modo, inv, s, nb, True)
                cond = f"T=1/{inv}"
                tempos[f"{modo}|{cond}|s{s}"] = seg
                for i, (p, toks) in enumerate(zip(prompts, conts)):
                    txt = G.texto_de(tok, toks)
                    ger.append({"modo": modo, "condicao": cond, "prompt_id": p["prompt_id"], "semente": s, "continuacao": 0,
                                "prompt_texto": p["prompt_texto"], "tokens": toks, "texto": txt,
                                "repeticao_4gramas": G.repeticao_4gramas(toks), "the_the_por_100_palavras": G.the_the_por_100(txt)})
                    for pi in range(len(regs)):
                        passos.append({"modo": modo, "condicao": cond, "prompt_id": p["prompt_id"], "semente": s, "passo": pi, **regs[pi][i]})
                print(f"{modo:6s} {cond} s{s}: {seg:6.1f}s | {ger[-1]['texto'][:60]!r}", flush=True)
    # sanidade (1): CRN duas vezes, fp32 puro e bf16
    san = {}
    for nome, ac in (("fp32", False), ("autocast_bf16", True)):
        x1, _, _ = rodar("crn", 2, a.sementes[0], a.blocos_sanidade, ac)
        x2, _, _ = rodar("crn", 2, a.sementes[0], a.blocos_sanidade, ac)
        san[nome] = {"n_prompts": len(x1), "identicos": int(sum(u == v for u, v in zip(x1, x2))), "blocos": a.blocos_sanidade}
    # e o modo global repetido (mesma semente) em bf16, para comparação
    g1, _, _ = rodar("global", 2, a.sementes[0], a.blocos_sanidade, True)
    g2, _, _ = rodar("global", 2, a.sementes[0], a.blocos_sanidade, True)
    san["global_mesma_semente_bf16"] = {"n_prompts": len(g1), "identicos": int(sum(u == v for u, v in zip(g1, g2))), "blocos": a.blocos_sanidade}
    san["crn_principal_vs_repeticao_bf16_prefixo"] = None
    t_calm = time.time() - t0
    pico = round(torch.cuda.max_memory_allocated() / 1e9, 2) if dev == "cuda" else None
    del modelo
    if dev == "cuda":
        torch.cuda.empty_cache()
    juiz = None if a.sem_ppl else G.preencher_ppl(ger, dev)
    for g in ger:
        if g.get("ppl_gpt2") and g["ppl_gpt2"] == g["ppl_gpt2"]:
            g["log_ppl_gpt2"] = float(np.log(g["ppl_gpt2"]))
    idx = {(g["modo"], g["condicao"], g["prompt_id"], g["semente"]): g for g in ger}
    res = {"sanidade": san, "divergencia": {}, "dp_pareado": {}, "controle_nulo": {}, "por_braco": {}}
    for modo in ("global", "crn"):
        dv, cens = [], 0
        dvn, censn = [], 0
        for p in prompts:
            for s in a.sementes:
                d, c = divergencia(idx[(modo, "T=1/2", p["prompt_id"], s)]["tokens"], idx[(modo, "T=1/3", p["prompt_id"], s)]["tokens"])
                dv.append(d); cens += c
            if len(a.sementes) > 1:
                d, c = divergencia(idx[(modo, "T=1/2", p["prompt_id"], a.sementes[0])]["tokens"], idx[(modo, "T=1/2", p["prompt_id"], a.sementes[1])]["tokens"])
                dvn.append(d); censn += c
        res["divergencia"][modo] = {"mediana": float(np.median(dv)), "media": float(np.mean(dv)), "censuradas": cens, "n": len(dv), "valores": dv}
        if dvn:
            res["controle_nulo"][f"divergencia_sementes_{modo}"] = {"mediana": float(np.median(dvn)), "censuradas": censn, "valores": dvn}
        for c in ("T=1/2", "T=1/3"):
            gs = [g for g in ger if g["modo"] == modo and g["condicao"] == c]
            ps = [q for q in passos if q["modo"] == modo and q["condicao"] == c]
            res["por_braco"][f"{modo}|{c}"] = {"rep4": float(np.mean([g["repeticao_4gramas"] for g in gs])),
                                              "ppl_geo": float(np.exp(np.nanmean([g["log_ppl_gpt2"] for g in gs]))) if not a.sem_ppl else None,
                                              "fallback": float(np.mean([q["fallback_total"] for q in ps]))}
    # razão das medianas com bootstrap por prompt
    rng = np.random.default_rng(3)
    ns = len(a.sementes)
    dg = np.array(res["divergencia"]["global"]["valores"]).reshape(len(prompts), ns)
    dc = np.array(res["divergencia"]["crn"]["valores"]).reshape(len(prompts), ns)
    bs = []
    for _ in range(NB):
        i = rng.integers(0, len(prompts), len(prompts))
        mg = np.median(dg[i])
        if mg > 0:
            bs.append(np.median(dc[i]) / mg)
    mg = np.median(dg)
    res["divergencia"]["razao_medianas_crn_sobre_global"] = {"pontual": float(np.median(dc) / mg) if mg > 0 else None,
                                                             "ic95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))] if bs else None,
                                                             "nota": "mediana global 0 → razão indefinida" if mg == 0 else None}
    metricas = ["repeticao_4gramas"] + ([] if a.sem_ppl else ["log_ppl_gpt2"])
    for m in metricas:
        dcrn = por_prompt(ger, "crn", m, "T=1/3", "T=1/2")
        dglo = por_prompt(ger, "global", m, "T=1/3", "T=1/2")
        res["dp_pareado"][m] = razao_dp(dcrn, dglo)
        if len(a.sementes) > 1:
            ncrn = por_prompt(ger, "crn", m, "T=1/2", "T=1/2", a.sementes[1], a.sementes[0])
            nglo = por_prompt(ger, "global", m, "T=1/2", "T=1/2", a.sementes[1], a.sementes[0])
            res["controle_nulo"][m] = razao_dp(ncrn, nglo)
    rd = res["divergencia"]["razao_medianas_crn_sobre_global"]["pontual"]
    reds = {m: (res["dp_pareado"][m] or {}) for m in metricas}
    res["previsoes"] = {
        "sanidade_fp32_identica": san["fp32"]["identicos"] == san["fp32"]["n_prompts"],
        "divergencia_sobe_ge_2x": rd is not None and rd >= 2,
        "dp_cai_ge_30pc_ic_exclui_1": {m: bool(r and r["razao"] is not None and r["razao"] <= 0.7 and r["ic95"] is not None and r["ic95"][1] < 1) for m, r in reds.items()},
        "falsifica_divergencia_lt_1_5x": rd is not None and rd < 1.5,
        "falsifica_reducao_dp_lt_15pc": {m: bool(r and r["razao"] is not None and r["razao"] > 0.85) for m, r in reds.items()}}
    cfg = {**vars(a), "n_blocos": nb, "prompts": [{k: p[k] for k in ("prompt_id", "documento")} for p in prompts],
           "calculo": "pesos fp32 + autocast bf16 nos braços; sanidade em fp32 puro e em bf16",
           "laco": "sem cache KV (ger_comum.gerar), igual em todos os braços"}
    meta = metadados("r3_G-ruido-comum-pareado (N1): CRN por passo", id="r3_G-ruido-comum-pareado",
                     revisao_hf={"modelo": revisao_checkpoint(a.modelo), "autoencoder": revisao_checkpoint("autoencoder")},
                     juiz_ppl=juiz, dispositivo=dev, segundos_calm=t_calm, segundos_por_braco=tempos,
                     segundos_total=time.time() - t0, pico_memoria_gpu_gb=pico)
    salvar_json(Path(a.saida), {"meta": meta, "config": cfg, "resultado": res, "geracoes": ger, "passos": passos})
    print("sanidade:", san)
    print("divergência:", {k: (v.get("mediana") if isinstance(v, dict) and "mediana" in v else v) for k, v in res["divergencia"].items()})
    print("dp pareado:", res["dp_pareado"])
    print("previsões:", res["previsoes"])
    print("salvo em", a.saida, f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
