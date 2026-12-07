"""G-ancora-pythia: monta os pares de escolha forçada (cegos) e o gabarito separado.

Fontes (as que existirem; conjunto sem fonte fica pendente e é listado no resumo):
  prompts16.json + pythia_16.json (Linux)                       -> humano, pythia_p09, pythia_T05
  --calm  r2_G-ancora-pythia.json (fila da Spark)               -> calm_m, calm_xl
  --d-arquivo r2_D-*.json com "geracoes" [{prompt_id, semente, condicao, texto, [continuacao], [prompt_texto]}]
           e --d-pares "nome:condA:condB" ...                    -> conjuntos D (pareados no próprio arquivo)
Pipeline ÚNICO de limpeza para todo texto mostrado: destokenização WikiText (@-@, '= T =', pontuação), todo
espaço em branco (inclusive \\n) vira um espaço, corte nas primeiras 96 palavras (fronteira de palavra); se um
lado tiver < 96 palavras, os dois são cortados no mesmo número de palavras.
Saídas: pares/pares.jsonl (o que os juízes leem: id opaco, prompt, texto_A, texto_B, em ordem embaralhada)
        _chave/gabarito.json (conjunto, qual condição é A/B, prompt_id, semente, metadados) e resumo.json.
Uso: CALM_T6/.venv/bin/python montar_pares.py [--calm X.json] [--d-arquivo Y.json --d-pares n:a:b ...]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

AQUI = Path(__file__).resolve().parent
PALAVRAS = 96
PROMPT_PALAVRAS = 60
SAL = "calm-r2-ancora-pares-20261206"


def detok(s: str) -> str:
    # títulos: linha que começa ou termina com '=' (Pythia/humano) e '= = T = =' embutido (WikiText cru, CALM),
    # em qualquer profundidade, viram só o texto do título (como detok_wikitext faz com o humano)
    linhas = []
    for l in s.split("\n"):
        if re.match(r"\s*=", l) or re.search(r"=\s*$", l):
            l = l.strip().strip("=").strip()
        linhas.append(l)
    s = "\n".join(linhas)
    s = re.sub(r"(^|\s)(=+) ([^=\n]+?) \2(?=\s|$)", r"\1\3", s)
    s = re.sub(r"(^|\s)=+(?=\s|$)", r"\1", s)          # '=' solto que sobrar
    s = s.replace(" @-@ ", "-").replace(" @,@ ", ",").replace(" @.@ ", ".").replace("@-@", "-")
    s = re.sub(r" ([.,;:!?%])", r"\1", s)
    s = re.sub(r" (['’](s|re|ve|d|ll|m)\b)", r"\1", s)
    s = s.replace(" n't", "n't")
    s = re.sub(r"\( ", "(", s)
    s = re.sub(r" \)", ")", s)
    s = re.sub(r'" ([^"]*?) "', r'"\1"', s)
    s = re.sub(r"\$ (\d)", r"$\1", s)
    s = s.replace("<|endoftext|>", " ").replace("<|begin_of_text|>", " ").replace("<|end_of_text|>", " ")
    return re.sub(r"\s+", " ", s).strip()


def limpar(s: str, n: int | None = PALAVRAS) -> str:
    w = detok(s).split(" ")
    return " ".join(w[:n] if n else w)


def ultimas(s: str, n: int) -> str:
    return " ".join(detok(s).split(" ")[-n:])


def marcas(t: str) -> dict:
    return {"@": t.count("@"), "=": t.count("="), "quebra": t.count("\n"), "<|": t.count("<|"),
            "nao_ascii": sum(ord(c) > 127 for c in t), "espaco_duplo": t.count("  "),
            "espaco_antes_pontuacao": len(re.findall(r" [.,;:!?]", t))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calm", default=None, help="r2_G-ancora-pythia.json da fila (calm_m, calm_xl)")
    ap.add_argument("--d-arquivo", nargs="*", default=[])
    ap.add_argument("--d-pares", nargs="*", default=[], help="nome:condA:condB (condições do arquivo D)")
    ap.add_argument("--saida", default=str(AQUI))
    args = ap.parse_args()
    out = Path(args.saida)
    prompts = {x["prompt_id"]: x for x in json.load(open(AQUI / "prompts16.json"))["itens"]}
    textos = {}   # (condicao, prompt_id, semente) -> registro
    for pid, x in prompts.items():
        for s in (0, 1):
            textos[("humano", pid, s)] = {"texto": x["humano_texto"], "fonte": "WikiText-103 teste", "documento": x["documento"]}
    for g in json.load(open(AQUI / "pythia_16.json"))["geracoes"]:
        textos[(g["condicao"], g["prompt_id"], g["semente"])] = {
            "texto": g["texto"], "fonte": g["modelo"], "temperatura": g["temperatura"], "top_p": g["top_p"]}
    if args.calm and Path(args.calm).exists():
        for g in json.load(open(args.calm))["geracoes"]:
            textos[(g["condicao"], g["prompt_id"], g["semente"])] = {"texto": g["texto"], "fonte": g["modelo"],
                                                                    "regra": g["regra"]}
    conjuntos = {"H-P": ("humano", "pythia_p09"), "P-XL": ("pythia_p09", "calm_xl"),
                 "P-M": ("pythia_p09", "calm_m"), "XL-M": ("calm_xl", "calm_m")}
    unidades = [(pid, s) for pid in sorted(prompts) for s in (0, 1)]
    pares_brutos, pendentes = [], []
    for nome, (a, b) in conjuntos.items():
        n = 0
        for pid, s in unidades:
            if (a, pid, s) in textos and (b, pid, s) in textos:
                pares_brutos.append((nome, a, b, pid, s, prompts[pid]["prompt_texto"], textos[(a, pid, s)], textos[(b, pid, s)]))
                n += 1
        if n == 0:
            pendentes.append(nome)
    # conjuntos D (pareados dentro do próprio arquivo do experimento D)
    dtex = {}
    for arq in args.d_arquivo:
        d = json.load(open(arq))
        for g in d.get("geracoes", []):
            chave = (g["condicao"], str(g["prompt_id"]), g.get("semente"), g.get("continuacao", 0))
            dtex[chave] = {"texto": g["texto"], "fonte": Path(arq).name,
                           "prompt": g.get("prompt_juiz") or g.get("prompt_texto") or ""}
    for spec in args.d_pares:
        nome, a, b = spec.split(":")
        n = 0
        for (c, pid, s, k), ta in sorted(dtex.items(), key=str):
            if c != a or (b, pid, s, k) not in dtex:
                continue
            pares_brutos.append((nome, a, b, pid, f"{s}/{k}", ta["prompt"], ta, dtex[(b, pid, s, k)]))
            n += 1
        if n == 0:
            pendentes.append(nome)
    for nome in ["D-centroide-oficial", "D-medoide-oficial", "D-pen0.5-oficial", "D-pen1-oficial"]:
        if nome not in {p[0] for p in pares_brutos} and nome not in pendentes:
            pendentes.append(nome)

    rng = random.Random(SAL)
    pares, gabarito, curtos, marcas_por_cond = [], {}, Counter(), {}
    for nome, a, b, pid, s, ptxt, ta, tb in pares_brutos:
        wa, wb = limpar(ta["texto"], None).split(" "), limpar(tb["texto"], None).split(" ")
        n = min(PALAVRAS, len(wa), len(wb))
        if n < PALAVRAS:
            curtos[nome] += 1
        xa, xb = " ".join(wa[:n]), " ".join(wb[:n])
        for c, x in ((a, xa), (b, xb)):
            m = marcas_por_cond.setdefault(c, Counter())
            m.update(marcas(x)); m["textos"] += 1; m["caracteres"] += len(x)
        trocar = rng.random() < 0.5
        (ca, xa2, ma), (cb, xb2, mb) = ((b, xb, tb), (a, xa, ta)) if trocar else ((a, xa, ta), (b, xb, tb))
        pid_op = "p" + hashlib.sha256(f"{SAL}|{nome}|{pid}|{s}".encode()).hexdigest()[:8]
        pares.append({"id": pid_op, "prompt": ultimas(ptxt, PROMPT_PALAVRAS), "texto_A": xa2, "texto_B": xb2})
        gabarito[pid_op] = {"conjunto": nome, "A": ca, "B": cb, "prompt_id": pid, "semente": s, "palavras": n,
                            "meta_A": {k: v for k, v in ma.items() if k not in ("texto", "prompt")},
                            "meta_B": {k: v for k, v in mb.items() if k not in ("texto", "prompt")}}
    rng.shuffle(pares)
    (out / "pares").mkdir(exist_ok=True)
    (out / "_chave").mkdir(exist_ok=True)
    with open(out / "pares" / "pares.jsonl", "w", encoding="utf-8") as f:
        for p in pares:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    por_conj = Counter(g["conjunto"] for g in gabarito.values())
    taxa = {c: {k: round(v / max(m["caracteres"], 1) * 1000, 3) for k, v in m.items() if k not in ("textos", "caracteres")}
            for c, m in marcas_por_cond.items()}
    proibidas = ("@", "=", "quebra", "<|", "espaco_duplo", "espaco_antes_pontuacao")
    guarda_ok = all(marcas_por_cond[c][k] == 0 for c in marcas_por_cond for k in proibidas)
    resumo = {"pares_por_conjunto": dict(por_conj), "conjuntos_pendentes": pendentes,
              "pares_cortados_abaixo_de_96_palavras": dict(curtos),
              "marcas_por_1000_caracteres_por_condicao": taxa,
              "guarda_formatacao_ok": guarda_ok,
              "guarda": "zero ocorrências de @, =, quebra de linha, <|, espaço duplo e espaço antes de pontuação em todas as condições; não-ASCII só relatado",
              "a_b": {c: Counter(g["A"] for g in gabarito.values() if g["conjunto"] == c) for c in por_conj}}
    json.dump({"descricao": "Gabarito dos pares da âncora (rodada 2). NÃO mostrar aos juízes.", "sal": SAL,
               "pipeline": "detok (montar_pares.detok) -> espaço único -> 96 palavras (ou o mínimo dos dois lados)",
               "resumo": resumo, "gabarito": gabarito},
              open(out / "_chave" / "gabarito.json", "w"), indent=1, ensure_ascii=False)
    json.dump(resumo, open(out / "resumo_pares.json", "w"), indent=1, ensure_ascii=False)
    print(json.dumps(resumo, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
