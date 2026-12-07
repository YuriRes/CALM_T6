"""bk_e8-{m,l}-64 — etapa da 3050: confundidores e pares CEGOS da escada de escala (modelo × modelo, mesma regra).

Entradas: as saídas da Spark do bk_e8-m-64, bk_e8-l-64 e bk_e8-xl-64 (padrões glob; arquivos ausentes viram conjuntos
pendentes, listados no resumo). Formato do gerar.py do bk_e8-xl-64: config.modelo e geracoes[{regra, prompt_id, documento, prompt_efetivo, semente,
continuacao, texto}]; partes (--inicio) são juntadas pela chave.
1. Confundidores de TODAS as gerações do modelo-base (--base): confund.feats (rep4, rep_car10, the_the, ...) no texto
   normalizado (montar_lote.limpar_artefatos do r4 + 96 palavras) e NLL média por token sob GPT-2 e Pythia-1b (fp16),
   bruta e dedup (cálculo de bk_T1-juiz-320/confund_lm.py).
2. Pares base × outro, para cada regra e cada outro modelo, nos mesmos prompt_id/semente/continuação. Por padrão 1
   continuação por prompt (índice escolhido por hash de (prompt_id, regra), IGUAL para todos os itens bk_e8-*: o par
   M×L sai idêntico, com o mesmo id, no bk_e8-m-64 e no bk_e8-l-64). Normalização = montar_lote.normalizar_par (r4).
   Controles: humano × loop sintético e par idêntico (3 cada).
Saídas: --saida (JSON com confundidores e resumo) e, ao lado, <saida sem .json>_lote/{textos.jsonl, INSTRUCOES_JUIZ.md,
_chave/gabarito.json (NÃO mostrar aos juízes), resumo.json}.
Uso: $PY pares_escada.py --base l --gen "../_spark/calm-fila/bk_e8-*-64*.json" --saida X.json [--rapido]
"""
from __future__ import annotations

import argparse
import glob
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

from confund import feats  # noqa: E402                     (cópia de rodada3/r3_D-juizes-confundidores)
from montar_lote_r4 import limpar_artefatos, normalizar_par, normalizar_um  # noqa: E402  (cópia de rodada4/r4_G-juiz2-normalizado)

SAL = "calm-bk-e8-escada-20261207"
PONTUADORES = {"gpt2": "gpt2", "pythia1b": "EleutherAI/pythia-1b"}
PROMPT_PAL = 40
ORDEM = {"calm_m": 0, "calm_l": 1, "calm_xl": 2}
INSTR = """# Instruções ao juiz (lote bk_e8 escada)

Para cada item: um trecho inicial (prompt) e duas continuações, A e B. Escolha a continuação mais COERENTE como continuação do prompt (sentido, consistência de fatos e de tema, gramática).

- Responda `A`, `B` ou `empate`. Se as duas forem incoerentes (nenhuma faz sentido), responda `empate`: NÃO desempate por "repete menos", comprimento, números ou pontuação.
- Dê a coerência de CADA texto, de 1 a 5 (1 = sem sentido, 3 = frases com sentido local mas sem fio, 5 = fluente e coerente como texto humano): `coerencia_A` e `coerencia_B`.
- Marque `loop: true` se algum dos textos repetir trechos literalmente.
- Formato por item: {"id": ..., "escolha": "A"|"B"|"empate", "coerencia_A": 1-5, "coerencia_B": 1-5, "loop": bool, "motivo": "<= 12 palavras"}
- Julgue cada item de forma independente. Não há informação sobre a origem dos textos.
"""


def h(*a):
    return hashlib.sha256((SAL + "|" + "|".join(map(str, a))).encode()).hexdigest()


def dedup_mask(ic):
    vistos, mk = set(), []
    for i in range(len(ic)):
        if i < 3:
            mk.append(True); continue
        g = tuple(ic[i - 3:i + 1]); mk.append(g not in vistos); vistos.add(g)
    return np.array(mk)


@torch.no_grad()
def nll_lote(m, tp, prompt, conts, dev, lote=4):   # = bk_T1-juiz-320/confund_lm.py (r5_D pontuar_g.nll_lote); [revisor] lote 16→4: Pythia-1b fp16 com 16×~260×50k logits em fp32 passa de 4 GB na 3050 (regra ≤3 GB); NLL por linha não muda (padding à direita + máscara)
    ip = [tp.eos_token_id] + tp(prompt)["input_ids"]
    out = []
    for i in range(0, len(conts), lote):
        ics = [tp(" " + c)["input_ids"] or [tp.eos_token_id] for c in conts[i:i + lote]]
        L = len(ip) + max(len(x) for x in ics)
        ids = torch.full((len(ics), L), tp.eos_token_id, dtype=torch.long)
        am = torch.zeros((len(ics), L), dtype=torch.long)
        for r, ic in enumerate(ics):
            ids[r, :len(ip) + len(ic)] = torch.tensor(ip + ic); am[r, :len(ip) + len(ic)] = 1
        lp = torch.log_softmax(m(input_ids=ids.to(dev), attention_mask=am.to(dev)).logits[:, :-1].float(), -1).cpu()
        for r, ic in enumerate(ics):
            alvo = ids[r, 1:len(ip) + len(ic)]
            nll = -lp[r, :len(alvo)].gather(1, alvo[:, None])[:, 0].numpy()[len(ip) - 1:]
            out.append((nll, ic))
    return out


def prompt_mostrado(p):
    w = limpar_artefatos(p).split(" ")
    return " ".join(w[-PROMPT_PAL:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, choices=["m", "l", "xl"])
    ap.add_argument("--gen", nargs="+", required=True, help="arquivos ou padrões glob das saídas da Spark")
    ap.add_argument("--saida", required=True)
    ap.add_argument("--cont-por-prompt", type=int, default=1)
    ap.add_argument("--palavras", type=int, default=96)
    ap.add_argument("--dispositivo", default="cuda")
    ap.add_argument("--sem-lm", action="store_true", help="pula GPT-2/Pythia-1b (só feats e pares)")
    ap.add_argument("--rapido", action="store_true", help="3 prompts e sem Pythia-1b")
    args = ap.parse_args()
    t0 = time.time()
    arquivos = sorted({f for p in args.gen for f in glob.glob(p)})
    G, humanos, fontes = {}, {}, {}
    prompts = {}
    for f in arquivos:
        d = json.load(open(f))
        if "geracoes" not in d or not d["geracoes"] or "prompt_id" not in d["geracoes"][0]:
            print("ignorado (formato):", f, flush=True)
            continue
        if d.get("meta", {}).get("parcial"):
            print("AVISO: arquivo parcial:", f, flush=True)
        mod = "calm_" + d["config"]["modelo"]          # gerar.py do bk_e8-xl-64: modelo no config, prompt em prompt_efetivo
        for g in d["geracoes"]:
            G[(mod, g["regra"], g["prompt_id"], g["semente"], g["continuacao"])] = g["texto"]
            prompts[g["prompt_id"]] = g.get("prompt") or g["prompt_efetivo"]
            fontes.setdefault(mod, set()).add(Path(f).name)
        for r in d.get("config", {}).get("referencia_humana", []):
            humanos.setdefault(r["prompt_id"], None)
    lista = json.load(open(AQUI / "prompts_320.json"))["itens"]
    for x in lista:
        if x["prompt_id"] in prompts:
            humanos[x["prompt_id"]] = x["humano"]
    base = f"calm_{args.base}"
    modelos = sorted({k[0] for k in G}, key=lambda m: ORDEM.get(m, 9))
    pids = sorted(prompts)[:3] if args.rapido else sorted(prompts)
    print("modelos:", {m: sorted(v) for m, v in fontes.items()}, "| prompts:", len(pids), flush=True)
    # ---------------- 1. confundidores do modelo-base
    regs = [(k, " ".join([w for w in limpar_artefatos(t).split(" ") if w][:args.palavras]))
            for k, t in G.items() if k[0] == base and k[2] in pids]
    conf = [{"modelo": k[0], "regra": k[1], "prompt_id": k[2], "semente": k[3], "continuacao": k[4], "texto_norm": tn,
             **feats(tn)} for k, tn in regs]
    pontuadores = {} if args.sem_lm else ({"gpt2": "gpt2"} if args.rapido else PONTUADORES)
    for chave, nome in pontuadores.items():
        tp = AutoTokenizer.from_pretrained(nome)
        dt = torch.float16 if args.dispositivo == "cuda" else torch.float32
        m = AutoModelForCausalLM.from_pretrained(nome, torch_dtype=dt).eval().to(args.dispositivo)
        grupos = defaultdict(list)
        for i, (k, _) in enumerate(regs):
            grupos[k[2]].append(i)
        for pid, idx in grupos.items():
            res = nll_lote(m, tp, limpar_artefatos(prompts[pid]), [regs[i][1] for i in idx], args.dispositivo)
            for i, (nll, ic) in zip(idx, res):
                conf[i][f"nll_{chave}"] = float(nll.mean())
                conf[i][f"nll_{chave}_dedup"] = float(nll[dedup_mask(ic)].mean())
        del m
        if args.dispositivo == "cuda":
            torch.cuda.empty_cache()
        print(f"{chave}: {len(regs)} textos ({time.time() - t0:.0f}s)", flush=True)
    resumo_conf = {}
    for regra in sorted({c["regra"] for c in conf}):
        xs = [c for c in conf if c["regra"] == regra]
        resumo_conf[regra] = {"n": len(xs), **{k: float(np.mean([c[k] for c in xs])) for k in xs[0]
                                                if k.startswith(("rep", "the_the", "n_palavras", "nll_"))}}
    # ---------------- 2. pares base × outro, mesma regra, mesmo prompt/semente/continuação
    itens, descartes, pend, regras_norm = [], [], [], Counter()
    regras = sorted({k[1] for k in G if k[0] == base})
    for outro in [m for m in modelos if m != base]:
        a_, b_ = sorted([base, outro], key=lambda m: ORDEM.get(m, 9))       # ordem canônica (id igual nos dois itens)
        nome = f"E8-{a_[5:].upper()}x{b_[5:].upper()}"
        for regra in regras:
            n = 0
            for pid in pids:
                ks = sorted({k[4] for k in G if k[0] == a_ and k[1] == regra and k[2] == pid})
                if not ks:
                    continue
                ini = int(h("cont", pid, regra), 16) % len(ks)
                for c in [ks[(ini + i) % len(ks)] for i in range(min(args.cont_por_prompt, len(ks)))]:
                    s = 0
                    ka, kb = (a_, regra, pid, s, c), (b_, regra, pid, s, c)
                    if ka not in G or kb not in G:
                        continue
                    par, info = normalizar_par(G[ka], G[kb])
                    if par is None:
                        descartes.append({"conjunto": nome, "regra": regra, "prompt_id": pid, "continuacao": c, **info})
                        continue
                    regras_norm[(nome, info["regra_norm"])] += 1
                    trocar = int(h("ab", nome, regra, pid, c), 16) % 2 == 1
                    (ca, ta), (cb, tb) = ((b_, par[1]), (a_, par[0])) if trocar else ((a_, par[0]), (b_, par[1]))
                    itens.append({"id": "bke8" + h("id", nome, regra, pid, c)[:10], "conjunto": f"{nome}|{regra}",
                                  "tipo": "experimental", "A": ca, "B": cb, "regra": regra, "prompt_id": pid,
                                  "continuacao": c, "semente": s, "trocado_AB": trocar,
                                  "rep4_A": feats(ta)["rep4"], "rep4_B": feats(tb)["rep4"],
                                  "prompt": prompt_mostrado(prompts[pid]), "texto_A": ta, "texto_B": tb, **info})
                    n += 1
            if n == 0:
                pend.append(f"{nome}|{regra}")
    for m in ("calm_m", "calm_l", "calm_xl"):
        if m != base and m not in modelos:
            pend.append(f"modelo ausente: {m}")
    for pid in pids[:3]:
        hu = humanos.get(pid)
        if not hu:
            continue
        th, _ = normalizar_um(hu)
        w = th.split(" ")
        loop = " ".join((w[:8] * 20)[:len(w)])
        trocar = int(h("ab", "loop", pid), 16) % 2 == 1
        (ca, ta), (cb, tb) = (("loop", loop), ("humano", th)) if trocar else (("humano", th), ("loop", loop))
        itens.append({"id": "bke8" + h("id", "loop", pid)[:10], "conjunto": "CTRL-humano-loop", "tipo": "controle",
                      "esperado": "humano", "A": ca, "B": cb, "prompt_id": pid, "prompt": prompt_mostrado(prompts[pid]),
                      "texto_A": ta, "texto_B": tb})
        kb = (base, regras[0], pid, 0, 0)
        if kb in G:
            tn, _ = normalizar_um(G[kb])
            itens.append({"id": "bke8" + h("id", "ident", base, pid)[:10], "conjunto": "CTRL-identico", "tipo": "controle",
                          "esperado": "empate", "A": base, "B": base, "prompt_id": pid,
                          "prompt": prompt_mostrado(prompts[pid]), "texto_A": tn, "texto_B": tn})
    lote = Path(str(Path(args.saida).with_suffix("")) + "_lote")
    (lote / "_chave").mkdir(parents=True, exist_ok=True)
    itens.sort(key=lambda x: h("ordem", x["id"]))
    with open(lote / "textos.jsonl", "w", encoding="utf-8") as f:
        for x in itens:
            f.write(json.dumps({k: x[k] for k in ("id", "prompt", "texto_A", "texto_B")}, ensure_ascii=False) + "\n")
    gab = {x["id"]: {k: v for k, v in x.items() if k not in ("prompt", "texto_A", "texto_B")} for x in itens}
    resumo_lote = {"itens": len(itens), "por_conjunto": dict(Counter(g["conjunto"] for g in gab.values())),
                   "pendentes": pend, "descartes_norm": len(descartes),
                   "regra_norm": {f"{a}|{b}": n for (a, b), n in regras_norm.items()},
                   "nota": "ids canônicos: o mesmo par (ex.: M×L) tem o mesmo id no lote do bk_e8-m-64 e do bk_e8-l-64"}
    json.dump({"descricao": f"Lote bk_e8 escada (base {base}). NÃO mostrar aos juízes.", "sal": SAL, "gabarito": gab,
               "descartes": descartes, "resumo": resumo_lote},
              open(lote / "_chave" / "gabarito.json", "w"), indent=1, ensure_ascii=False)
    json.dump(resumo_lote, open(lote / "resumo.json", "w"), indent=1, ensure_ascii=False)
    (lote / "INSTRUCOES_JUIZ.md").write_text(INSTR)
    out = {"meta": {"experimento": f"bk_e8-{args.base}-64: confundidores e pares da escada", "segundos": time.time() - t0,
                    "data_hora": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "arquivos": arquivos},
           "config": {**vars(args), "pontuadores": pontuadores, "lote": str(lote),
                      "normalizacao": "montar_lote.limpar_artefatos/normalizar_par (r4)"},
           "resumo_confundidores_por_regra": resumo_conf, "resumo_lote": resumo_lote, "confundidores": conf}
    Path(args.saida).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(args.saida, "w"), indent=1, ensure_ascii=False)
    print(json.dumps({"confund": resumo_conf, "lote": resumo_lote}, ensure_ascii=False)[:1500])
    print("salvo em", args.saida, "e", lote, f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
