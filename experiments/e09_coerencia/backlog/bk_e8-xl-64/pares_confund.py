"""bk_e8-xl-64 — etapa 3050: pares cegos XL-voto × Pythia-T1 e XL-voto × XL-T1 + confundidores (rep4, ppl GPT-2/Pythia-1b).

Base: rodada5/r5_D-busca-vs-pythia/montar_lote.py (normalizar_par do r4 em montar_lote_r4.py, sal novo, A/B por hash)
e confund_lm.py (cópia do bk_T1-juiz-320). Unidade = (prompt_id, continuação c): o CALM-XL da regra R na continuação c
é pareado com a Pythia-410m T=1 puro de semente c (bk_T1-juiz-320_py.json, mesmos prompts, 4 sementes) e com o XL T=1
da mesma continuação c (mesma execução). Guarda de repetição: |Δrep4| <= 0,05 (rep4 do texto normalizado) gravada por item
(`guarda_rep_ok`); a análise principal usa só os itens com a guarda, e o total é relatado. Controles: humano × loop e par
idêntico (6 prompts cada). Confundidores medidos em todos os textos normalizados mostrados (lado A e B).
Saída: <lote>/textos.jsonl, INSTRUCOES_JUIZ.md, _chave/gabarito.json, resumo.json e --saida (JSON com confundidores).
Uso: $PY pares_confund.py --e8 P1.json P2.json --pythia bk_T1-juiz-320_py.json --lote DIR --saida X.json [--rapido]
"""
import argparse
import hashlib
import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

AQUI = Path(__file__).resolve().parent
EXP = AQUI.parents[2]
os.environ.setdefault("HF_HOME", str(EXP.parent / "_dados" / "hf"))
sys.path.insert(0, str(AQUI))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from montar_lote_r4 import normalizar_par, normalizar_um, limpar_artefatos, PROMPT_PAL  # noqa: E402
from confund import feats, rep4  # noqa: E402
from confund_lm import nll_lote, dedup_mask, PONTUADORES  # noqa: E402
from calm_t6.registro import metadados, salvar_json  # noqa: E402

SAL = "calm-bk-e8-xl-64-20261207"
LIM_REP = 0.05
CONJ = {"D-voto20k-PyT1": ("T=1/2 N=20000", "pythia"), "D-voto2k-PyT1": ("T=1/2 N=2000", "pythia"),
        "D-voto4-20k-PyT1": ("T=1/4 N=20000", "pythia"), "D-voto20k-XLT1": ("T=1/2 N=20000", "T=1"),
        "D-XLT1-PyT1": ("T=1", "pythia")}
INSTR = (Path(__file__).resolve().parent / "INSTRUCOES_JUIZ.md")


def h(*a):
    return hashlib.sha256((SAL + "|" + "|".join(map(str, a))).encode()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--e8", nargs="+", required=True)
    ap.add_argument("--pythia", required=True)
    ap.add_argument("--prompts-arquivo", default=str(AQUI / "prompts_320.json"))
    ap.add_argument("--lote", required=True)
    ap.add_argument("--saida", required=True)
    ap.add_argument("--dispositivo", default="cuda")
    ap.add_argument("--rapido", action="store_true", help="aceita textos curtos (teste) e pula LMs se --sem-lm")
    ap.add_argument("--sem-lm", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    lista = {x["prompt_id"]: x for x in json.load(open(args.prompts_arquivo))["itens"]}
    X, fb = {}, defaultdict(list)
    for arq in args.e8:
        if not Path(arq).exists():
            print("AVISO: ausente", arq, flush=True); continue
        d = json.load(open(arq))
        for g in d["geracoes"]:
            X[(g["regra"], g["prompt_id"], g["continuacao"])] = g["texto"]
        for p in d.get("passos", []):
            fb[(p["regra"], p["prompt_id"])].append(p)
    P = {}
    for g in json.load(open(args.pythia))["geracoes"]:
        if g["condicao"] == "pythia_T1_puro":
            P[(g["prompt_id"], g["semente"])] = g["texto"]
    pids = sorted({k[1] for k in X})
    itens, descartes, regras_norm = [], [], Counter()
    for nome, (ra, rb) in CONJ.items():
        for pid in pids:
            for c in range(4):
                ta = X.get((ra, pid, c))
                tb = P.get((pid, c)) if rb == "pythia" else X.get((rb, pid, c))
                if ta is None or tb is None:
                    continue
                par, info = normalizar_par(ta, tb)
                if par is None:
                    descartes.append({"conjunto": nome, "unidade": [pid, c], **info}); continue
                regras_norm[(nome, info["regra_norm"])] += 1
                cb = "pythia410m_T1" if rb == "pythia" else "calm_xl_" + rb
                dr = rep4(par[0]) - rep4(par[1])
                trocar = int(h("ab", nome, pid, c), 16) % 2 == 1
                (ca_, xa), (cb_, xb) = ((cb, par[1]), ("calm_xl_" + ra, par[0])) if trocar else (("calm_xl_" + ra, par[0]), (cb, par[1]))
                itens.append({"id": "bke8" + h("id", nome, pid, c)[:10], "conjunto": nome, "tipo": "experimental",
                              "A": ca_, "B": cb_, "prompt": " ".join(limpar_artefatos(lista[pid]["prompt"]).split(" ")[-PROMPT_PAL:]),
                              "texto_A": xa, "texto_B": xb, "prompt_id": pid, "documento": lista[pid]["documento"],
                              "continuacao": c, "trocado_AB": trocar, "delta_rep4_calm_menos_outro": dr,
                              "guarda_rep_ok": abs(dr) <= LIM_REP, **info})
    for k, pid in enumerate(pids[:6]):
        th, _ = normalizar_um(lista[pid]["humano"])
        w = th.split(" ")
        loop = " ".join((w[:8] * 20)[:len(w)])
        pr = " ".join(limpar_artefatos(lista[pid]["prompt"]).split(" ")[-PROMPT_PAL:])
        trocar = int(h("ab", "loop", pid), 16) % 2 == 1
        (ca_, xa), (cb_, xb) = (("loop", loop), ("humano", th)) if trocar else (("humano", th), ("loop", loop))
        itens.append({"id": "bke8" + h("id", "loop", pid)[:10], "conjunto": "CTRL-humano-loop", "tipo": "controle",
                      "esperado": "humano", "A": ca_, "B": cb_, "prompt": pr, "texto_A": xa, "texto_B": xb, "prompt_id": pid})
        if (pid, 3) in P:
            tp, _ = normalizar_um(P[(pid, 3)])
            itens.append({"id": "bke8" + h("id", "ident", pid)[:10], "conjunto": "CTRL-identico", "tipo": "controle",
                          "esperado": "empate", "A": "pythia410m_T1", "B": "pythia410m_T1", "prompt": pr,
                          "texto_A": tp, "texto_B": tp, "prompt_id": pid})
    # ---- confundidores de cada texto mostrado
    conf = []
    for x in itens:
        for lado in ("A", "B"):
            conf.append({"id": x["id"], "lado": lado, "condicao": x[lado], "conjunto": x["conjunto"],
                         "prompt_id": x["prompt_id"], "prompt": x["prompt"], "texto": x["texto_" + lado], **feats(x["texto_" + lado])})
    tempos = {}
    if not args.sem_lm:
        for chave, nome in PONTUADORES.items():
            t1 = time.time()
            tp = AutoTokenizer.from_pretrained(nome)
            dt = torch.float16 if args.dispositivo == "cuda" else torch.float32
            m = AutoModelForCausalLM.from_pretrained(nome, torch_dtype=dt).eval().to(args.dispositivo)
            grupos = defaultdict(list)
            for i, r in enumerate(conf):
                grupos[r["prompt"]].append(i)
            for pr, idx in grupos.items():
                for i, (nll, ic) in zip(idx, nll_lote(m, tp, pr, [conf[i]["texto"] for i in idx], args.dispositivo)):
                    conf[i][f"nll_{chave}"] = float(nll.mean())
                    conf[i][f"nll_{chave}_dedup"] = float(nll[dedup_mask(ic)].mean())
            del m
            if args.dispositivo == "cuda":
                torch.cuda.empty_cache()
            tempos[chave] = time.time() - t1
    # ---- diagnóstico da busca por regra (fallback, distintos) a partir dos passos da Spark
    diag = {}
    for regra in sorted({k[0] for k in fb}):
        ps = [p for (r, _), v in fb.items() if r == regra for p in v]
        diag[regra] = {"passos": len(ps), "fallback_total": float(np.mean([p["fallback_total"] for p in ps])),
                       "blocos_distintos_media": float(np.mean([p["blocos_distintos"] for p in ps])),
                       "fracao_bloco_mais_votado_mediana": float(np.median([p["fracao_bloco_mais_votado"] for p in ps]))}
    resumo_conf = {}
    for cond in sorted({r["condicao"] for r in conf}):
        xs = [r for r in conf if r["condicao"] == cond]
        resumo_conf[cond] = {"n": len(xs), **{k: float(np.mean([r[k] for r in xs])) for k in
                                             ("rep4", "n_palavras", "the_the_100p", "nll_gpt2", "nll_pythia1b", "nll_pythia1b_dedup")
                                             if all(k in r for r in xs)}}
    # ---- lote
    out = Path(args.lote)
    (out / "_chave").mkdir(parents=True, exist_ok=True)
    itens.sort(key=lambda x: h("ordem", x["id"]))
    with open(out / "textos.jsonl", "w", encoding="utf-8") as f:
        for x in itens:
            f.write(json.dumps({k: x[k] for k in ("id", "prompt", "texto_A", "texto_B")}, ensure_ascii=False) + "\n")
    gab = {x["id"]: {k: v for k, v in x.items() if k not in ("prompt", "texto_A", "texto_B")} for x in itens}
    resumo = {"itens": len(itens), "por_conjunto": dict(Counter(g["conjunto"] for g in gab.values())),
              "guarda_rep_ok_por_conjunto": dict(Counter(g["conjunto"] for g in gab.values() if g.get("guarda_rep_ok"))),
              "descartes_norm": descartes, "regra_norm": {f"{a}|{b}": n for (a, b), n in regras_norm.items()},
              "prompts": len(pids)}
    json.dump({"descricao": "Lote bk_e8-xl-64. NÃO mostrar aos juízes.", "sal": SAL, "gabarito": gab, "resumo": resumo},
              open(out / "_chave" / "gabarito.json", "w"), indent=1, ensure_ascii=False)
    json.dump(resumo, open(out / "resumo.json", "w"), indent=1, ensure_ascii=False)
    (out / "INSTRUCOES_JUIZ.md").write_text(INSTR.read_text(encoding="utf-8"), encoding="utf-8")
    print(json.dumps({"lote": resumo["por_conjunto"], "guarda": resumo["guarda_rep_ok_por_conjunto"], "diag": diag,
                      "conf": resumo_conf}, indent=1, ensure_ascii=False))
    salvar_json(Path(args.saida), {
        "meta": metadados("bk_e8-xl-64: pares voto × Pythia-T1 / XL-T1 e confundidores", id="bk_e8-xl-64_pares",
                          segundos=time.time() - t0, tempos_s=tempos),
        "config": {"e8": args.e8, "pythia": args.pythia, "lote": str(out), "sal": SAL, "conjuntos": CONJ, "lim_rep4": LIM_REP},
        "diagnostico_busca": diag, "resumo_confundidores": resumo_conf, "resumo_lote": resumo, "confundidores": conf})
    print("salvo em", args.saida, f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
