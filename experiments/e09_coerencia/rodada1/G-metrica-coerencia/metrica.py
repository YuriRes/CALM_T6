"""G-metrica-coerencia (N0): ppl GPT-2 só nos tokens novos + fração copiada, validada em controles sintéticos
e nos textos do E8 (M/L/XL); gera os insumos cegos para os juízes. Ver PLANO.md.

Uso (Linux, CPU): CALM_T6/.venv/bin/python experimentos/_laco/rodada1/G-metrica-coerencia/metrica.py [--rapido]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

AQUI = Path(__file__).resolve().parent
EXP = AQUI.parents[2]
os.environ.setdefault("HF_HOME", str(EXP.parent / "_dados" / "hf"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, str(EXP / "CALM_T6" / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from calm_t6.paths import WIKITEXT_TESTE  # noqa: E402
from calm_t6.registro import metadados, salvar_json  # noqa: E402

LAMBDA = 4.0
B = 5000
ARQ = {"M": EXP / "CALM_T6/results/e08_n_extremo/geracao_m.json",
       "L": EXP / "_spark/calm-fila/e8_l_fp32.json",
       "XL": EXP / "_spark/calm-fila/e8_xl_fp32.json"}
rng = np.random.default_rng(0)


class Juiz:
    def __init__(self):
        self.tok = AutoTokenizer.from_pretrained("gpt2")
        self.mod = AutoModelForCausalLM.from_pretrained("gpt2").eval()
        self.commit = getattr(self.mod.config, "_commit_hash", None)

    @torch.no_grad()
    def pontuar(self, prompt: str, cont: str) -> dict:
        if not cont.strip():
            return {"n_tok": 0}
        n_p = len(self.tok(prompt).input_ids)          # igual a gerar.py do E8
        ids = self.tok(prompt + cont, return_tensors="pt").input_ids[:, :1024]
        logits = self.mod(ids).logits[0, :-1].float()
        alvo = ids[0, 1:]
        nll = torch.nn.functional.cross_entropy(logits, alvo, reduction="none").numpy()
        seq = ids[0].tolist()
        vistos, novo = set(), []
        for j in range(len(seq)):
            g = tuple(seq[j - 3:j + 1]) if j >= 3 else None
            if j >= n_p:
                novo.append(g is None or g not in vistos)
            if g is not None:
                vistos.add(g)
        cont_nll = nll[n_p - 1:]                      # NLL dos tokens j = n_p .. fim
        novo = np.array(novo[:len(cont_nll)])
        n = len(cont_nll)
        ppl_crua = float(np.exp(cont_nll.mean()))
        ppl_novos = float(np.exp(cont_nll[novo].mean())) if novo.any() else ppl_crua
        frac = 1 - novo.mean()
        ct = seq[n_p:]
        bg = [tuple(ct[i:i + 2]) for i in range(len(ct) - 1)]
        return {"n_tok": n, "ppl_crua": ppl_crua, "ppl_novos": ppl_novos, "frac_copiada": float(frac),
                "distinct2": len(set(bg)) / max(len(bg), 1),
                "S": float(math.log(ppl_novos) + LAMBDA * frac)}


def humanos(palavras=60, extra=48):
    docs = [json.loads(l)["text"] for l in WIKITEXT_TESTE.read_text(encoding="utf-8").splitlines()]
    out = []
    for i, d in enumerate(docs):
        w = d.split()
        if len(w) >= palavras + extra:
            out.append({"doc": i, "prompt": " ".join(w[:palavras]), "palavras": w[palavras:palavras + extra]})
    return out


def frases(w):
    fs, cur = [], []
    for x in w:
        cur.append(x)
        if x == ".":
            fs.append(cur); cur = []
    if cur:
        fs.append(cur)
    if len(fs) < 2:
        fs = [w[i:i + 8] for i in range(0, len(w), 8)]
    return fs


def sinteticos(w, r: random.Random):
    n = len(w)
    meia = w[:n // 2]
    trecho = meia[-8:]
    loop = list(meia)
    while len(loop) < n:
        loop += trecho
    loop = loop[:n]
    fs = frases(w)
    emb = list(fs)
    for _ in range(10):
        r.shuffle(emb)
        if emb != fs:
            break
    salada = list(w)
    r.shuffle(salada)
    j = lambda x: " " + " ".join(x)  # noqa: E731
    return {"humano": j(w), "loop": j(loop), "embaralhado": j([x for f in emb for x in f]), "salada": j(salada)}


def acerto(a, b):
    """1 se a (humano) melhor (menor) que b, 0,5 empate."""
    return 1.0 if a < b else (0.5 if a == b else 0.0)


def boot(x):
    x = np.asarray(x, float)
    m = x[rng.integers(0, len(x), (B, len(x)))].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rapido", action="store_true", help="5 documentos e 10 textos por modelo")
    args = ap.parse_args()
    t0 = time.time()
    torch.set_num_threads(8)
    juiz = Juiz()
    r = random.Random(0)
    hs = humanos()
    if args.rapido:
        hs = hs[:5]
    # 1) sintéticos
    sint = []
    for h in hs:
        v = sinteticos(h["palavras"], r)
        sc = {k: juiz.pontuar(h["prompt"], t) for k, t in v.items()}
        sint.append({"doc": h["doc"], "textos": v, "escores": sc})
    metricas = {"S": lambda s: s["S"], "ppl_crua": lambda s: s["ppl_crua"], "ppl_novos": lambda s: s["ppl_novos"],
                "frac_copiada": lambda s: s["frac_copiada"], "menos_distinct2": lambda s: -s["distinct2"]}
    acc = {}
    for alt in ("loop", "embaralhado", "salada"):
        acc[alt] = {}
        for nm, f in metricas.items():
            a = [acerto(f(x["escores"]["humano"]), f(x["escores"][alt])) for x in sint]
            acc[alt][nm] = {"acuracia": float(np.mean(a)), "ic95": boot(a), "n": len(a)}
    # 2) E8
    e8, por_cfg = [], {}
    hum_S = [x["escores"]["humano"]["S"] for x in sint]
    for mod, arq in ARQ.items():
        d = json.load(open(arq))
        gs = d["geracoes"][:10] if args.rapido else d["geracoes"]
        for k, g in enumerate(gs):
            s = juiz.pontuar(g["prompt_efetivo"], g["texto"])
            e8.append({"modelo": mod, "idx": k, "regra": g["regra"], "semente": g["semente"],
                       "continuacao": g["continuacao"], "prompt_efetivo": g["prompt_efetivo"], "texto": g["texto"],
                       "ppl_gpt2_e8": g.get("ppl_gpt2"), **s})
        ref = d["config"].get("referencia_humana", [])
    ref3 = [juiz.pontuar(x["prompt"], x["continuacao_real"]) for x in ref]
    for x in ref3:
        pass
    validos = [x for x in e8 if x.get("n_tok")]
    dif_rel = [abs(x["ppl_crua"] - x["ppl_gpt2_e8"]) / x["ppl_gpt2_e8"] for x in validos if x["ppl_gpt2_e8"]]
    for mod in ARQ:
        por_cfg[mod] = {}
        for rg in dict.fromkeys(x["regra"] for x in validos):
            xs = [x for x in validos if x["modelo"] == mod and x["regra"] == rg]
            if not xs:
                continue
            Sv = [x["S"] for x in xs]
            por_cfg[mod][rg] = {"n": len(xs), "S_media": float(np.mean(Sv)), "S_ic95": boot(Sv),
                                "ppl_crua_geom": float(np.exp(np.mean([math.log(x["ppl_crua"]) for x in xs]))),
                                "ppl_novos_geom": float(np.exp(np.mean([math.log(x["ppl_novos"]) for x in xs]))),
                                "frac_copiada_media": float(np.mean([x["frac_copiada"] for x in xs])),
                                "distinct2_media": float(np.mean([x["distinct2"] for x in xs]))}
    hum = {"n": len(sint), "S_media": float(np.mean(hum_S)), "S_ic95": boot(hum_S),
           "ppl_crua_geom": float(np.exp(np.mean([math.log(x["escores"]["humano"]["ppl_crua"]) for x in sint]))),
           "ppl_novos_geom": float(np.exp(np.mean([math.log(x["escores"]["humano"]["ppl_novos"]) for x in sint]))),
           "frac_copiada_media": float(np.mean([x["escores"]["humano"]["frac_copiada"] for x in sint])),
           "ref_E8_3_textos": {"S_media": float(np.mean([x["S"] for x in ref3])),
                               "ppl_crua_geom": float(np.exp(np.mean([math.log(x["ppl_crua"]) for x in ref3]))),
                               "ppl_novos_geom": float(np.exp(np.mean([math.log(x["ppl_novos"]) for x in ref3])))}}
    acima = {"S": all(v["S_media"] > hum["S_media"] for m in por_cfg.values() for v in m.values()),
             "ppl_novos": all(v["ppl_novos_geom"] > hum["ppl_novos_geom"] for m in por_cfg.values() for v in m.values()),
             "ppl_crua": all(v["ppl_crua_geom"] > hum["ppl_crua_geom"] for m in por_cfg.values() for v in m.values())}
    abaixo_do_humano = {met: [f"{m} {rg}" for m, vv in por_cfg.items() for rg, v in vv.items()
                              if v[k] <= hum[k]] for met, k in (("S", "S_media"), ("ppl_novos", "ppl_novos_geom"),
                                                                ("ppl_crua", "ppl_crua_geom"))}
    # 3) insumos do juiz: 40 textos estratificados (1 por célula modelo × regra = 24, + 16 sorteados)
    rj = random.Random(20261206)
    celulas = {}
    for x in validos:
        celulas.setdefault((x["modelo"], x["regra"]), []).append(x)
    escolhidos = []
    for c, xs in celulas.items():
        escolhidos.append(rj.choice(xs))
    extras = rj.sample(sorted(celulas), k=min(16, len(celulas)))
    for c in extras:
        resto = [x for x in celulas[c] if x not in escolhidos]
        if resto:
            escolhidos.append(rj.choice(resto))
    rj.shuffle(escolhidos)
    insumos, chave = [], {}
    for i, x in enumerate(escolhidos):
        tid = f"t{i + 1:02d}"
        insumos.append({"id": tid, "prompt": x["prompt_efetivo"], "continuacao": x["texto"]})
        chave[tid] = {k: x[k] for k in ("modelo", "idx", "regra", "semente", "continuacao", "ppl_crua", "ppl_novos",
                                        "frac_copiada", "distinct2", "S", "ppl_gpt2_e8")}
    (AQUI / "_chave").mkdir(exist_ok=True)
    sufixo = "_rapido" if args.rapido else ""
    with open(AQUI / f"juiz_insumos{sufixo}.jsonl", "w", encoding="utf-8") as f:
        for it in insumos:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    salvar_json(AQUI / "_chave" / f"juiz_chave{sufixo}.json", {
        "instrucao_sugerida_ao_juiz": "Leia o prompt e a continuação. Dê uma nota de 1 a 10 à COERÊNCIA da continuação "
                                      "(faz sentido, mantém o assunto do prompt, não se repete em loop, frases "
                                      "gramaticais). Responda só JSON {\"id\": ..., \"nota\": ...}. Não há texto humano "
                                      "nesta amostra; julgue cada texto isoladamente.",
        "chave": chave})
    saida = {"meta": metadados("r1 G-metrica-coerencia (N0): ppl GPT-2 nos tokens novos + fração copiada",
                               juiz={"nome": "gpt2", "commit_hf": juiz.commit}, dispositivo="cpu",
                               segundos_total=time.time() - t0, rapido=args.rapido),
             "config": {"lambda": LAMBDA, "S": "log(ppl_novos) + lambda * frac_copiada (menor = melhor)",
                        "token_novo": "token GPT-2 cujo 4-grama terminando nele não apareceu antes em prompt+continuação",
                        "humanos": "WikiText-103 teste, docs com >=108 palavras: prompt = 60 palavras, continuação = 48",
                        "sinteticos": "loop = 1a metade + repetir as 8 últimas palavras dela; embaralhado = frases em "
                                      "ordem aleatória (ou blocos de 8 palavras); salada = palavras embaralhadas; semente 0",
                        "bootstrap": B},
             "validacao_ppl_crua_vs_E8": {"n": len(dif_rel), "dif_rel_mediana": float(np.median(dif_rel)) if dif_rel else None,
                                          "dif_rel_max": float(np.max(dif_rel)) if dif_rel else None},
             "previsao1_sinteticos": acc,
             "previsao2_humano": hum, "previsao2_por_config": por_cfg, "previsao2_todas_configs_piores_que_humano": acima,
             "previsao2_configs_nao_piores_que_humano": abaixo_do_humano,
             "previsao3": {"status": "pendente: insumos gerados, aguardando juízes Claude às cegas",
                           "insumos": f"juiz_insumos{sufixo}.jsonl", "chave": f"_chave/juiz_chave{sufixo}.json",
                           "n_textos": len(insumos),
                           "analise": "analisar_juizes.py <notas.json>"},
             "sinteticos": sint, "e8": [{k: v for k, v in x.items() if k not in ("prompt_efetivo",)} for x in e8]}
    salvar_json(AQUI / f"resultado_n0{sufixo}.json", saida)
    print(json.dumps({"acc": {a: {m: round(v["acuracia"], 3) for m, v in d.items()} for a, d in acc.items()},
                      "humano": {k: v for k, v in hum.items()}, "acima": acima, "abaixo": abaixo_do_humano,
                      "valid": saida["validacao_ppl_crua_vs_E8"], "seg": time.time() - t0}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
