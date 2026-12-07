"""C-excesso-loop (rodada 2, N0): excesso de concentração da cabeça no passo de entrada do loop, em dados novos.

Dados: gerações da rodada 1 que guardam a fração do bloco mais votado por passo (r1_A, r1_B-reprojecao,
r1_B-thethe, r1_D-densidade, r1_D-filtro, r1_E-contexto), só condições com a regra de escolha OFICIAL
(bloco mais votado), gerações idênticas deduplicadas. E03/E05 (usados na rodada 1) não entram; o E8 não gravou
passos por geração. Loop: `lacos.analisar_sequencia` (cópia idêntica da rodada 1, RUN = 8), sobre os ids
gravados da continuação e o prompt re-tokenizado; passo de entrada e = início // 4.
d = log f(loop, e) − média log f(controles, e), controles = gerações da mesma (fonte, condição, prompt) sem
loop até o passo e+3. Ver PLANO.md. Uso (Linux): CALM_T6/.venv/bin/python analisar.py
"""
from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
EXP = AQUI.parents[2]
sys.path.insert(0, str(AQUI))
sys.path.insert(0, str(EXP / "CALM_T6" / "src"))
from lacos import analisar_sequencia  # noqa: E402
from calm_t6.registro import metadados, salvar_json  # noqa: E402
from calm_t6.upstream import carregar_tokenizer  # noqa: E402

K, B = 4, 10000
FILA = EXP / "_spark/calm-fila"
FONTES = {
    "r1_A-prompt-limpo.json": ["cru", "limpo", "limpo_bos"],
    "r1_B-reprojecao-ciclo.json": ["oficial200", "oficial2000"],
    "r1_B-thethe-fase-decoder.json": ["oficial"],
    "r1_D-densidade-sigma.json": ["oficial2000", "oficial20000"],
    "r1_D-filtro-candidatos.json": ["oficial"],
    "r1_E-contexto-longo.json": ["c0", "c256", "c1024", "c1024_bos", "c0_n200", "c1024_n200"],
}
PISO = 1e-6


def lista(v):
    return v if isinstance(v, list) else ast.literal_eval(v)


def boot(x, n=B, semente=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(semente)
    m = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def boot_cluster(x, grupos, n=B, semente=1):
    x, g = np.asarray(x, float), np.asarray(grupos)
    ug = np.unique(g)
    mem = [np.where(g == u)[0] for u in ug]
    rng = np.random.default_rng(semente)
    m = [x[np.concatenate([mem[i] for i in rng.integers(0, len(ug), len(ug))])].mean() for _ in range(n)]
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def resumo_d(ds, grupos):
    ds = np.asarray(ds, float)
    if len(ds) < 2:
        return {"n": int(len(ds))}
    return {"n": int(len(ds)), "media_d": float(ds.mean()), "ic95": boot(ds), "ic95_cluster_prompt": boot_cluster(ds, grupos),
            "razao_geom": float(np.exp(ds.mean())), "mediana_d": float(np.median(ds)), "frac_d_pos": float((ds > 0).mean())}


def main():
    tok = carregar_tokenizer("m")
    geracoes, vistos, duplicadas = [], set(), 0
    for arq, conds in FONTES.items():
        d = json.loads((FILA / arq).read_text())
        passos = {}
        for p in d["passos"]:
            passos.setdefault((p["condicao"], str(p["prompt_id"]), int(p["semente"]), int(p["continuacao"])), {})[int(p["passo"])] = p
        cache_prompt = {}
        for g in d["geracoes"]:
            if g["condicao"] not in conds:
                continue
            chave = (g["condicao"], str(g["prompt_id"]), int(g["semente"]), int(g["continuacao"]))
            ps = passos.get(chave)
            if not ps:
                continue
            cont = [int(t) for t in lista(g["tokens"])]
            assinatura = (g["prompt_texto"], tuple(cont))
            if assinatura in vistos:
                duplicadas += 1
                continue
            vistos.add(assinatura)
            if g["prompt_texto"] not in cache_prompt:
                cache_prompt[g["prompt_texto"]] = tok(g["prompt_texto"], add_special_tokens=False)["input_ids"]
            a = analisar_sequencia(cache_prompt[g["prompt_texto"]], cont)
            npas = max(ps) + 1
            frac = [float(ps[i]["fracao_bloco_mais_votado"]) if i in ps else np.nan for i in range(npas)]
            col = [float(ps[i]["maior_contagem"]) for i in range(npas)] if all("maior_contagem" in ps.get(i, {}) for i in range(npas)) else None
            geracoes.append({"fonte": arq.replace(".json", ""), "cond": g["condicao"], "prompt": str(g["prompt_id"]),
                             "semente": int(g["semente"]), "continuacao": int(g["continuacao"]),
                             "loop": a["loop"], "entrada": (a["inicio"] // K) if a["loop"] else None,
                             "frac": frac, "maior_contagem": col, "n_passos": npas})
    print(f"{len(geracoes)} gerações únicas ({duplicadas} duplicadas descartadas); "
          f"{sum(g['loop'] for g in geracoes)} com loop", flush=True)

    # estudo de evento com controle pareado entre gerações irmãs
    grupos = {}
    for g in geracoes:
        grupos.setdefault((g["fonte"], g["cond"], g["prompt"]), []).append(g)
    eventos = []
    sem_controle = 0
    for (fonte, cond, prompt), gs in grupos.items():
        for g in gs:
            if not g["loop"]:
                continue
            e = g["entrada"]
            if e >= g["n_passos"] or np.isnan(g["frac"][e]):
                continue
            ctrls = [c for c in gs if c is not g and (not c["loop"] or c["entrada"] > e + 3)
                     and e < c["n_passos"] and not np.isnan(c["frac"][e])]
            if not ctrls:
                sem_controle += 1
                continue
            lf = np.log(max(g["frac"][e], PISO))
            lc = float(np.mean([np.log(max(c["frac"][e], PISO)) for c in ctrls]))
            ev = {"fonte": fonte, "cond": cond, "prompt": f"{fonte}|{prompt}", "entrada": int(e),
                  "frac_entrada": g["frac"][e], "log_frac_ctrl_medio": lc, "n_controles": len(ctrls), "d": float(lf - lc)}
            # secundário: diferença-em-diferenças com a história da própria geração (exige e >= 2)
            if e >= 2:
                hist_l = np.log(np.maximum(np.median(g["frac"][:e]), PISO))
                hist_c = np.mean([np.log(max(np.median(c["frac"][:e]), PISO)) for c in ctrls])
                ev["d_did"] = float((lf - hist_l) - (lc - hist_c))
            # secundário: maior contagem (mesma informação em escala absoluta) quando gravada
            if g["maior_contagem"] is not None and all(c["maior_contagem"] is not None for c in ctrls):
                ev["d_maior_contagem"] = float(np.log(g["maior_contagem"][e]) - np.mean([np.log(c["maior_contagem"][e]) for c in ctrls]))
            # placebo: o mesmo d dois passos antes da entrada (deve ficar perto de 0 se o pico é da entrada)
            if e >= 2:
                ctrl_p = [c for c in ctrls]
                ev["d_placebo_e_menos_2"] = float(np.log(max(g["frac"][e - 2], PISO))
                                                  - np.mean([np.log(max(c["frac"][e - 2], PISO)) for c in ctrl_p]))
            eventos.append(ev)
    ds = [e["d"] for e in eventos]
    gr = [e["prompt"] for e in eventos]
    res = {"geracoes_unicas": len(geracoes), "duplicadas_descartadas": duplicadas,
           "geracoes_com_loop": int(sum(g["loop"] for g in geracoes)), "loops_sem_controle": sem_controle,
           "principal": resumo_d(ds, gr)}
    sub = [e for e in eventos if "d_did" in e]
    res["secundario_did_entrada_ge_2"] = resumo_d([e["d_did"] for e in sub], [e["prompt"] for e in sub])
    sub = [e for e in eventos if "d_placebo_e_menos_2" in e]
    res["placebo_e_menos_2"] = resumo_d([e["d_placebo_e_menos_2"] for e in sub], [e["prompt"] for e in sub])
    res["principal_so_entrada_ge_2"] = resumo_d([e["d"] for e in sub], [e["prompt"] for e in sub])
    sub = [e for e in eventos if "d_maior_contagem" in e]
    res["secundario_maior_contagem"] = resumo_d([e["d_maior_contagem"] for e in sub], [e["prompt"] for e in sub])
    res["por_fonte"] = {f: resumo_d([e["d"] for e in eventos if e["fonte"] == f], [e["prompt"] for e in eventos if e["fonte"] == f])
                        for f in sorted({e["fonte"] for e in eventos})}
    res["entrada_distribuicao"] = {int(k): int(v) for k, v in zip(*np.unique([e["entrada"] for e in eventos], return_counts=True))}
    p = res["principal"]
    res["veredito"] = {"n_ge_30": bool(p["n"] >= 30),
                       "d_ge_0_4": bool(p.get("media_d", -9) >= 0.4),
                       "ic_exclui_0": bool(p.get("ic95", [0, 0])[0] > 0),
                       "promove": bool(p["n"] >= 30 and p.get("media_d", -9) >= 0.4 and p.get("ic95", [0, 0])[0] > 0),
                       "nula_ic_contem_0": bool(p.get("ic95", [0, 0])[0] <= 0 <= p.get("ic95", [0, 0])[1])}
    print(json.dumps(res, indent=1, ensure_ascii=False))
    salvar_json(AQUI / "resultado_n0.json", {
        "meta": metadados("r2 C-excesso-loop (N0): excesso de concentração na entrada do loop vs controle pareado",
                          entradas=list(FONTES), tokenizador="CALM-M (só o prompt é re-tokenizado; a continuação usa os ids gravados)"),
        "config": {"fontes_condicoes": FONTES, "loop": "lacos.analisar_sequencia principal (RUN = 8), igual à rodada 1",
                   "medida": "log fracao_bloco_mais_votado no passo e (piso 1e-6)",
                   "controle": "gerações da mesma (fonte, condição, prompt), sem loop até o passo e+3, no mesmo passo e",
                   "bootstrap": B, "excluidos": "E03/E05 (usados na rodada 1); E8 (sem passos por geração); condições com regra de escolha não oficial"},
        "resumo": res, "eventos": eventos,
        "geracoes": [{k: v for k, v in g.items() if k not in ("frac", "maior_contagem")} for g in geracoes]})


if __name__ == "__main__":
    main()
