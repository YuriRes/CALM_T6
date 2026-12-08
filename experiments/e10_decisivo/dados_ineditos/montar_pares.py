#!/usr/bin/env python3
"""Monta pares CEGOS de escolha forçada a partir dos JSONs de geração do experimento decisivo, e apura os votos.

Uso:
  montar:  python3 -I montar_pares.py montar --prompts prompts.json --geracao dec_geracao.json [outro.json ...] \
               --saida <pasta_pares> [--chave <pasta_chave>] [--semente 0] [--pares "a:b,c:d"]
  apurar:  python3 -I montar_pares.py apurar --chave <pasta_chave>/chave_pares.json --votos votos.json [...] \
               [--saida apuracao.json]

Formatos de geração aceitos (um ou mais arquivos; os braços são unidos):
  (1) {"bracos": {"<braco>": [ {"prompt_id": "p07" | "indice": 7, "texto"|"continuacao"|"geracao": "..."}, ...]}}
  (2) {"amostras"|"geracoes"|"resultados": [ {"braco": "...", "prompt_id"|"indice": ..., "texto"|...: "..."}, ...]}
  (3) {"<braco>": [ ... como em (1) ... ou lista de strings na ordem dos prompts ]}
  Chaves que começam com "_" (ex.: "_chave", "_meta") são ignoradas. Se o texto gerado começar pelo prompt,
  o prompt é removido. "--braco_arquivo nome=arquivo.json" lê um arquivo que só tem UM braço (lista ou formato 1/2).
O braço "humano" vem de prompts.json (continuacao_humana).

Normalização (igual para todos os braços, inclusive o humano): artefatos do WikiText (" @-@ " -> "-", " @,@ " -> ",",
" @.@ " -> "."), espaços colapsados, tokens especiais (<|endoftext|>, <|begin_of_text|>, </s>) removidos, corte em
400 bytes na fronteira de palavra. Ordem A/B sorteada por item (semente), itens embaralhados, ids opacos.
Saídas: <saida>/pares_cegos.jsonl (todos), <saida>/lote_<Lxx>.json (um por comparação, nome opaco) e
<chave>/chave_pares.json (gabarito: item -> comparação, braço A, braço B, prompt). A pasta da chave NÃO vai aos juízes.

Votos (apurar): lista (ou {"votos": [...]}) de {"item_id", "escolha": "A"|"B"|"empate", "juiz": "..."} (campos extras
como coerencia_A/coerencia_B são repassados à média por braço). Saída: por comparação e por juiz, vitórias do
1º braço da comparação, derrotas, empates, fração sem empates com IC de Wilson 95%, e a média entre juízes.
"""
import argparse
import hashlib
import json
import math
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

PARES_PADRAO = [
    ("J1", "calm_leitura_T1", "calm_oficial_T1"),
    ("J2", "calm_leitura_T1", "pythia_leitura_T1"),
    ("J2b", "calm_leitura_T1", "pythia_T1"),
    ("J3", "pythia_leitura_T1", "pythia_T1"),
    ("X1_p09", "calm_leitura_p09", "pythia_leitura_p09"),
    ("X2_p09", "pythia_leitura_p09", "pythia_p09"),
    ("X3_p09", "calm_leitura_p09", "calm_oficial_T1"),
]
BRACOS_HUMANO = ["calm_leitura_T1", "calm_oficial_T1", "pythia_leitura_T1", "pythia_T1",
                 "calm_leitura_p09", "pythia_leitura_p09", "pythia_p09"]
CAMPOS_TEXTO = ("texto", "continuacao", "geracao", "gerado", "texto_gerado", "saida", "completion")
CAMPOS_PROMPT = ("prompt_id", "indice", "i", "idx", "prompt_idx", "id_prompt")
LIMITE_BYTES = 400

INSTRUCAO = (
    "Each item shows the beginning of an English text (PROMPT) and two candidate continuations (A and B), "
    "each cut at about 400 bytes. Choose the continuation that is the more coherent and natural continuation of the "
    "prompt: grammatical, on topic, consistent with what came before, and meaningful as text. Ignore that the "
    "continuations may stop mid-sentence. Answer 'A', 'B' or 'empate' (only if truly indistinguishable), and give "
    "a 1-5 coherence score for each side (coerencia_A, coerencia_B).")


def corte_palavra(s, limite):
    b = s.encode("utf-8")
    if len(b) <= limite:
        return s
    p = b[:limite + 1].decode("utf-8", "ignore")
    i = max(p.rfind(" "), p.rfind("\n"))
    return p[:i].rstrip() if i > 0 else p[:limite]


def normalizar(t):
    t = t.replace(" @-@ ", "-").replace(" @,@ ", ",").replace(" @.@ ", ".").replace("@-@", "-")
    t = re.sub(r"<\|endoftext\|>|<\|begin_of_text\|>|<\|end_of_text\|>|</s>|<s>", " ", t)
    t = re.sub(r"[ \t\r\f\v]+", " ", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    t = re.sub(r" *\n *", "\n", t)
    return corte_palavra(t.strip(), LIMITE_BYTES)


def pid(v, n_prompts):
    if isinstance(v, str) and re.fullmatch(r"p\d+", v):
        return f"p{int(v[1:]):02d}"
    if isinstance(v, (int, float)) or (isinstance(v, str) and v.isdigit()):
        return f"p{int(v):02d}"
    return None


def texto_de(reg):
    if isinstance(reg, str):
        return reg
    for c in CAMPOS_TEXTO:
        if isinstance(reg.get(c), str):
            return reg[c]
    return None


def prompt_de(reg, pos, n):
    if isinstance(reg, dict):
        for c in CAMPOS_PROMPT:
            if c in reg and pid(reg[c], n):
                return pid(reg[c], n)
    return f"p{pos:02d}"


def ler_lista(lst, n):
    out = {}
    for pos, reg in enumerate(lst):
        t = texto_de(reg)
        if t is not None:
            out[prompt_de(reg, pos, n)] = t
    return out


def ler_geracao(obj, n, nome_unico=None):
    """Devolve {braco: {prompt_id: texto}}."""
    bracos = defaultdict(dict)
    if nome_unico is not None:
        if isinstance(obj, list):
            bracos[nome_unico].update(ler_lista(obj, n))
            return bracos
        for v in obj.values():
            if isinstance(v, list):
                bracos[nome_unico].update(ler_lista(v, n))
        return bracos
    if isinstance(obj.get("bracos"), dict):
        obj = obj["bracos"]
    for chave in ("amostras", "geracoes", "resultados"):
        if isinstance(obj.get(chave), list) and obj[chave] and isinstance(obj[chave][0], dict) \
                and "braco" in obj[chave][0]:
            for pos, reg in enumerate(obj[chave]):
                t = texto_de(reg)
                if t is not None:
                    bracos[reg["braco"]][prompt_de(reg, pos, n)] = t
            return bracos
    for k, v in obj.items():
        if k.startswith("_") or not isinstance(v, (list, dict)):
            continue
        if isinstance(v, dict):  # {prompt_id: texto} ou {prompt_id: {texto: ...}}
            for p, reg in v.items():
                t = texto_de(reg)
                if t is not None and pid(p, n):
                    bracos[k][pid(p, n)] = t
        else:
            bracos[k].update(ler_lista(v, n))
    return bracos


def montar(a):
    prompts = json.load(open(a.prompts, encoding="utf-8"))["prompts"]
    n = len(prompts)
    P = {p["prompt_id"]: p for p in prompts}
    bracos = defaultdict(dict)
    for f in a.geracao or []:
        for b, d in ler_geracao(json.load(open(f, encoding="utf-8")), n).items():
            bracos[b].update(d)
    for spec in a.braco_arquivo or []:
        nome, f = spec.split("=", 1)
        for b, d in ler_geracao(json.load(open(f, encoding="utf-8")), n, nome_unico=nome).items():
            bracos[b].update(d)
    for spec in a.alias or []:
        de, para = spec.split("=", 1)
        if de in bracos:
            bracos[para] = bracos.pop(de)
    # remove o prompt se o texto vier com ele; normaliza
    limpos = {}
    for b, d in bracos.items():
        limpos[b] = {}
        for p, t in d.items():
            if p not in P:
                continue
            pr = P[p]["prompt"]
            if t.startswith(pr):
                t = t[len(pr):]
            limpos[b][p] = normalizar(t)
    limpos["humano"] = {p: normalizar(P[p]["continuacao_humana"]) for p in P}
    print("braços lidos:", {b: len(d) for b, d in limpos.items()}, file=sys.stderr)

    if a.pares:
        comps = []
        for i, s in enumerate(a.pares.split(",")):
            x, y = s.split(":")
            comps.append((f"C{i + 1}_{x}_x_{y}", x, y))
    else:
        comps = list(PARES_PADRAO) + [(f"H_{b}", "humano", b) for b in BRACOS_HUMANO]
    rng = random.Random(a.semente)
    itens, chave, lotes, resumo = [], {}, {}, {}
    nomes_lote = [f"L{i:02d}" for i in range(1, len(comps) + 1)]
    rng.shuffle(nomes_lote)
    for (comp, x, y), lote in zip(comps, nomes_lote):
        if x not in limpos or y not in limpos:
            resumo[comp] = "ausente: " + ",".join(b for b in (x, y) if b not in limpos)
            continue
        comuns = sorted(set(limpos[x]) & set(limpos[y]))
        vazios = 0
        lst = []
        for p in comuns:
            tx, ty = limpos[x][p], limpos[y][p]
            if not tx.strip() or not ty.strip():
                vazios += 1
            troca = rng.random() < 0.5
            A, B = (y, x) if troca else (x, y)
            iid = hashlib.sha256(f"{a.semente}|{comp}|{p}|{rng.random()}".encode()).hexdigest()[:12]
            item = dict(item_id=iid, lote=lote, prompt=P[p]["prompt"], A=limpos[A][p], B=limpos[B][p])
            lst.append(item)
            chave[iid] = dict(comparacao=comp, lote=lote, A=A, B=B, prompt_id=p, doc_id=P[p]["doc_id"],
                              primeiro=x, segundo=y)
        rng.shuffle(lst)
        itens += lst
        lotes[lote] = dict(comparacao=comp, primeiro=x, segundo=y, n=len(lst), vazios=vazios)
        resumo[comp] = dict(lote=lote, n=len(lst), vazios=vazios)
    rng.shuffle(itens)
    saida = Path(a.saida)
    saida.mkdir(parents=True, exist_ok=True)
    pchave = Path(a.chave) if a.chave else saida.parent / "_chave"
    pchave.mkdir(parents=True, exist_ok=True)
    with open(saida / "pares_cegos.jsonl", "w", encoding="utf-8") as fo:
        for it in itens:
            fo.write(json.dumps(it, ensure_ascii=False) + "\n")
    por_lote = defaultdict(list)
    for it in itens:
        por_lote[it["lote"]].append(it)
    for l, lst in por_lote.items():
        with open(saida / f"lote_{l}.json", "w", encoding="utf-8") as fo:
            json.dump(dict(lote=l, instrucao=INSTRUCAO, n=len(lst), itens=lst), fo, ensure_ascii=False, indent=1)
    with open(pchave / "chave_pares.json", "w", encoding="utf-8") as fo:
        json.dump(dict(semente=a.semente, arquivos_geracao=[str(f) for f in (a.geracao or [])],
                       limite_bytes=LIMITE_BYTES, lotes=lotes, itens=chave), fo, ensure_ascii=False, indent=1)
    print(json.dumps(resumo, ensure_ascii=False, indent=1))


def wilson(k, n, z=1.96):
    if n == 0:
        return [None, None]
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(c - m, 4), round(c + m, 4)]


def apurar(a):
    ch = json.load(open(a.chave, encoding="utf-8"))
    itens = ch["itens"]
    votos = []
    for f in a.votos:
        o = json.load(open(f, encoding="utf-8"))
        lst = o["votos"] if isinstance(o, dict) else o
        juiz_padrao = Path(f).stem
        for v in lst:
            v = dict(v)
            v.setdefault("juiz", juiz_padrao)
            votos.append(v)
    tab = defaultdict(lambda: defaultdict(lambda: dict(v=0, d=0, e=0, coer=defaultdict(list))))
    desconhecidos = 0
    for v in votos:
        c = itens.get(v.get("item_id"))
        if not c:
            desconhecidos += 1
            continue
        esc = str(v.get("escolha", "")).strip().lower()
        venc = c["A"] if esc == "a" else c["B"] if esc == "b" else None
        t = tab[c["comparacao"]][v["juiz"]]
        if venc is None:
            t["e"] += 1
        elif venc == c["primeiro"]:
            t["v"] += 1
        else:
            t["d"] += 1
        for lado in ("A", "B"):
            if isinstance(v.get(f"coerencia_{lado}"), (int, float)):
                t["coer"][c[lado]].append(v[f"coerencia_{lado}"])
    out = {}
    for comp, pj in tab.items():
        primeiro = next(c["primeiro"] for c in itens.values() if c["comparacao"] == comp)
        segundo = next(c["segundo"] for c in itens.values() if c["comparacao"] == comp)
        res = dict(primeiro=primeiro, segundo=segundo, juizes={})
        fr = []
        for j, t in pj.items():
            n = t["v"] + t["d"]
            f = t["v"] / n if n else None
            if f is not None:
                fr.append(f)
            res["juizes"][j] = dict(vitorias_primeiro=t["v"], derrotas=t["d"], empates=t["e"],
                                    frac_sem_empate=None if f is None else round(f, 4), wilson95=wilson(t["v"], n),
                                    coerencia_media={b: round(sum(x) / len(x), 3) for b, x in t["coer"].items()})
        res["media_juizes_frac_sem_empate"] = round(sum(fr) / len(fr), 4) if fr else None
        out[comp] = res
    out["_meta"] = dict(n_votos=len(votos), votos_sem_item=desconhecidos)
    s = json.dumps(out, ensure_ascii=False, indent=1)
    if a.saida:
        Path(a.saida).write_text(s, encoding="utf-8")
    print(s)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("montar")
    m.add_argument("--prompts", required=True)
    m.add_argument("--geracao", nargs="*")
    m.add_argument("--braco_arquivo", nargs="*", help="nome=arquivo.json (arquivo com um único braço)")
    m.add_argument("--alias", nargs="*", help="nome_no_json=nome_padrao (ex.: calm_T1=calm_oficial_T1)")
    m.add_argument("--saida", required=True)
    m.add_argument("--chave")
    m.add_argument("--semente", type=int, default=0)
    m.add_argument("--pares", help='lista "a:b,c:d"; padrão = J1, J2, J2b, J3, p09 e humano x cada braço')
    r = sub.add_parser("apurar")
    r.add_argument("--chave", required=True)
    r.add_argument("--votos", nargs="+", required=True)
    r.add_argument("--saida")
    a = ap.parse_args()
    montar(a) if a.cmd == "montar" else apurar(a)


if __name__ == "__main__":
    main()
