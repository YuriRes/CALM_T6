#!/usr/bin/env python3
"""dec_ineditos, fase 2: seleciona, trunca, checa contaminação contra o WikiText-103 e CONGELA o conjunto inédito.

Entradas: <pasta>/_saida_bruto/candidatos.jsonl (de baixar.py) e os parquet do WikiText-103 (train/validation/test, document level).
Saídas em <pasta>:
  textos.jsonl      um documento por linha: id, texto, fonte, data, url, titulo, papel (prompt|bpb), n_bytes, n_palavras, sha256
  manifesto.json    lista congelada (sem os textos) + sha256 de textos.jsonl e prompts.json + critérios + contaminação
  prompts.json      64 prompts de geração (rodízio entre fontes, semente 0), com a continuação humana
  contaminacao_wikitext.json   fração de 13-gramas de cada documento presente no WikiText-103 (todas as partições)
Rodar com: $PY -I selecionar.py --pasta <pasta> --wikitext <parquet> [<parquet> ...]
Regras (registradas aqui, antes de olhar resultados de modelo):
  - data >= 2026-01-01; inglês; texto truncado em <= 6000 bytes no fim de um parágrafo; >= 2000 bytes e >= 400 palavras;
  - documento descartado se > 1% dos seus 13-gramas de palavras aparecem no WikiText-103 (qualquer partição);
  - quase-duplicata entre documentos (>= 20% de 13-gramas em comum) -> fica o de url menor;
  - no máximo 40 por fonte (amostra com semente 0); 64 prompts em rodízio entre fontes (semente 0), o resto é BPB;
  - parágrafos de rodapé editorial removidos; texto que se declara republicação de antes de 2026 é descartado.
"""
import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

DATA_MIN = "2026-01-01"
MAX_BYTES, MIN_BYTES, MIN_PAL = 6000, 2000, 400
MAX_FONTE, N_PROMPTS = 40, 64
LIM_WT, LIM_DUP = 0.01, 0.20
PROMPT_BYTES, CONT_BYTES = 240, 400
PREFIXO = {"wikinews": "wn", "wikipedia_2026": "wp", "globalvoices": "gv", "theconversation": "tc",
           "grist": "gr", "kffhealthnews": "kf"}
BOILER = re.compile(
    r"(does not work for, consult|do not work for, consult|receives? funding from|has received funding|"
    r"receive[sd]? (research )?funding|works? for .* and has received|disclosed no relevant affiliations|"
    r"KFF Health News is a national newsroom|This article first appeared on|republished here under a Creative Commons|"
    r"^This (story|post|article) is part of|Subscribe to|Sign up for|^Read more:|^Related:|"
    r"edited version is (being )?republished|content-sharing agreement|Grist is a nonprofit|This story was originally published by|Creative Commons Attribution)", re.I)
TEXTO_ANTIGO = re.compile(r"(updated version of an (article|story) (first |originally )?published|"
                          r"originally (published|appeared) .{0,80}(19|20[01]\d|202[0-5]))", re.I)


def limpar_boilerplate(texto):
    """Remove parágrafos de rodapé/cabeçalho editorial; None se o texto se declara republicação de antes de 2026."""
    if TEXTO_ANTIGO.search(texto):
        return None
    return "\n\n".join(p for p in texto.split("\n\n") if p.strip() and not BOILER.search(p))


def sha(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def nb(s):
    return len(s.encode("utf-8"))


def truncar(texto):
    pars = [p for p in texto.split("\n\n") if p.strip()]
    out, tot = [], 0
    for p in pars:
        add = nb(p) + (2 if out else 0)
        if tot + add > MAX_BYTES:
            break
        out.append(p)
        tot += add
    if not out and pars:  # 1º parágrafo enorme: corta em fim de frase
        p = pars[0].encode("utf-8")[:MAX_BYTES].decode("utf-8", "ignore")
        m = list(re.finditer(r"[.!?][\"”’)]?\s", p))
        out = [p[:m[-1].end()].strip()] if m else []
    return "\n\n".join(out)


def palavras_norm(s):
    s = s.replace("@-@", "-").replace("@,@", ",").replace("@.@", ".")
    return re.findall(r"[a-z0-9]+", s.lower())


def ngramas(ws, n=13):
    return {hash(" ".join(ws[i:i + n])) for i in range(len(ws) - n + 1)}


def corte_palavra(s, limite):
    """Maior prefixo de s com <= limite bytes terminando em fronteira de palavra."""
    b = s.encode("utf-8")
    if len(b) <= limite:
        return s
    p = b[:limite + 1].decode("utf-8", "ignore")
    i = max(p.rfind(" "), p.rfind("\n"))
    return p[:i].rstrip() if i > 0 else p[:limite]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pasta", required=True)
    ap.add_argument("--wikitext", nargs="+", required=True)
    a = ap.parse_args()
    pasta = Path(a.pasta)
    import pandas as pd

    cands = [json.loads(l) for l in open(pasta / "_saida_bruto" / "candidatos.jsonl", encoding="utf-8")]
    motivos = Counter()
    vistos_url, docs = set(), []
    for c in cands:
        if c["url"] in vistos_url:
            motivos["url_repetida"] += 1
            continue
        vistos_url.add(c["url"])
        if not c.get("ingles"):
            motivos["nao_ingles"] += 1
            continue
        if not c.get("data") or c["data"] < DATA_MIN:
            motivos["data"] += 1
            continue
        tl = limpar_boilerplate(c["texto_completo"])
        if tl is None:
            motivos["republicacao_antiga"] += 1
            continue
        c["texto_completo"] = tl
        t = truncar(tl)
        npal = len(t.split())
        if nb(t) < MIN_BYTES or npal < MIN_PAL:
            motivos["curto"] += 1
            continue
        docs.append(dict(fonte=c["fonte"], url=c["url"], titulo=c.get("titulo", ""), data=c["data"], texto=t,
                         n_bytes=nb(t), n_palavras=npal, n_palavras_original=len(c["texto_completo"].split())))
    print("elegíveis antes da contaminação:", Counter(d["fonte"] for d in docs), dict(motivos), file=sys.stderr)

    # --- 13-gramas dos candidatos e varredura do WikiText-103 (streaming: não monta o conjunto do WikiText)
    for d in docs:
        d["_ng"] = ngramas(palavras_norm(d["texto"]))
    alvo = set().union(*[d["_ng"] for d in docs])
    achados, n_docs_wt, por_part = set(), 0, {}
    for f in a.wikitext:
        df = pd.read_parquet(f)
        col = "page" if "page" in df.columns else df.columns[0]
        antes = len(achados)
        for txt in df[col]:
            ws = palavras_norm(txt)
            for i in range(len(ws) - 12):
                h = hash(" ".join(ws[i:i + 13]))
                if h in alvo:
                    achados.add(h)
            n_docs_wt += 1
        por_part[Path(f).name] = dict(docs=len(df), ngramas_novos_achados=len(achados) - antes)
        print(f"wikitext {Path(f).name}: {len(df)} docs, achados acumulados {len(achados)}", file=sys.stderr)
    contam = []
    for d in docs:
        k = len(d["_ng"] & achados)
        d["frac_13g_wikitext"] = k / max(1, len(d["_ng"]))
        contam.append(dict(url=d["url"], fonte=d["fonte"], n_13g=len(d["_ng"]), n_no_wikitext=k,
                           frac=round(d["frac_13g_wikitext"], 6)))
    descart_wt = [d for d in docs if d["frac_13g_wikitext"] > LIM_WT]
    docs = [d for d in docs if d["frac_13g_wikitext"] <= LIM_WT]

    # --- quase-duplicatas entre documentos
    docs.sort(key=lambda d: d["url"])
    mant, dups = [], []
    for d in docs:
        if any(len(d["_ng"] & m["_ng"]) / max(1, min(len(d["_ng"]), len(m["_ng"]))) >= LIM_DUP for m in mant):
            dups.append(d["url"])
            continue
        mant.append(d)
    docs = mant

    # --- amostra por fonte (semente 0) e reserva de prompts
    rng = random.Random(0)
    por_fonte = defaultdict(list)
    for d in sorted(docs, key=lambda d: (d["fonte"], d["url"])):
        por_fonte[d["fonte"]].append(d)
    escolhidos = []
    for f in sorted(por_fonte):
        lst = por_fonte[f]
        if len(lst) > MAX_FONTE:
            lst = rng.sample(lst, MAX_FONTE)
        escolhidos.append((f, sorted(lst, key=lambda d: (d["data"], d["url"]))))
    # prompts: 64 distribuídos em rodízio entre as fontes (ordem alfabética), deixando >= 1/3 de cada fonte p/ BPB
    rng_p = random.Random(0)
    quota = {f: 0 for f, _ in escolhidos}
    tot = 0
    while tot < N_PROMPTS:
        mudou = False
        for f, l in escolhidos:
            if tot < N_PROMPTS and quota[f] < len(l) * 2 // 3:
                quota[f] += 1
                tot += 1
                mudou = True
        if not mudou:
            break
    final = []
    for f, l in escolhidos:
        reserv = set(id(x) for x in rng_p.sample(l, quota[f]))
        for k, d in enumerate(l):
            d["id"] = f"{PREFIXO.get(f, f[:2])}_{k:03d}"
            d["papel"] = "prompt" if id(d) in reserv else "bpb"
            d["sha256"] = sha(d["texto"])
            final.append(d)

    campos = ["id", "texto", "fonte", "data", "url", "titulo", "papel", "n_bytes", "n_palavras",
              "n_palavras_original", "frac_13g_wikitext", "sha256"]
    with open(pasta / "textos.jsonl", "w", encoding="utf-8") as fo:
        for d in final:
            fo.write(json.dumps({k: d[k] for k in campos}, ensure_ascii=False) + "\n")

    # --- prompts
    prompts = []
    for d in [d for d in final if d["papel"] == "prompt"]:
        t = d["texto"]
        p = corte_palavra(t, PROMPT_BYTES)
        resto = t[len(p):].lstrip()
        p60 = " ".join(t.split()[:60])
        prompts.append(dict(prompt_id=None, doc_id=d["id"], fonte=d["fonte"], prompt=p, n_bytes_prompt=nb(p),
                            continuacao_humana=corte_palavra(resto, CONT_BYTES),
                            prompt_60_palavras=p60,
                            continuacao_humana_apos_60_palavras=corte_palavra(" ".join(t.split()[60:]),
                                                                              CONT_BYTES)))
    random.Random(0).shuffle(prompts)
    for i, p in enumerate(prompts):
        p["prompt_id"] = f"p{i:02d}"
    obj_prompts = dict(
        descricao="Prompts de geração do experimento decisivo (PLANO §2.6). 'prompt' = primeiros ~240 bytes do "
                  "documento cortados em fronteira de palavra (registrado no PLANO); 'prompt_60_palavras' = "
                  "alternativa com as primeiras 60 palavras. 'continuacao_humana' = os ~400 bytes seguintes ao "
                  "'prompt' (braço humano dos pares cegos). Semente = índice do prompt (int(prompt_id[1:])).",
        n=len(prompts), semente_reserva=0, prompts=prompts)
    with open(pasta / "prompts.json", "w", encoding="utf-8") as fo:
        json.dump(obj_prompts, fo, ensure_ascii=False, indent=1)

    with open(pasta / "contaminacao_wikitext.json", "w", encoding="utf-8") as fo:
        json.dump(dict(limite_por_doc=LIM_WT, particoes=por_part, n_docs_wikitext=n_docs_wt,
                       n_13g_candidatos=len(alvo), n_13g_achados=len(achados),
                       descartados=[dict(url=d["url"], fonte=d["fonte"], frac=round(d["frac_13g_wikitext"], 4))
                                    for d in descart_wt],
                       por_doc=contam), fo, ensure_ascii=False, indent=1)

    ng_final = set().union(*[d["_ng"] for d in final])
    frac_global = len(ng_final & achados) / max(1, len(ng_final))
    h_textos = hashlib.sha256((pasta / "textos.jsonl").read_bytes()).hexdigest()
    h_prompts = hashlib.sha256((pasta / "prompts.json").read_bytes()).hexdigest()
    man = dict(
        experimento="decisivo (leitura discreta AR: CALM-M x Pythia-410m)", congelado_em=str(date.today()),
        arquivo_textos="textos.jsonl", sha256_textos_jsonl=h_textos, sha256_prompts_json=h_prompts,
        n_docs=len(final), n_bpb=sum(d["papel"] == "bpb" for d in final),
        n_prompt=sum(d["papel"] == "prompt" for d in final),
        por_fonte={f: dict(total=len(l), prompt=quota[f]) for f, l in escolhidos},
        bytes_total=sum(d["n_bytes"] for d in final), bytes_bpb=sum(d["n_bytes"] for d in final if d["papel"] == "bpb"),
        datas=dict(min=min(d["data"] for d in final), max=max(d["data"] for d in final)),
        criterios=dict(data_min=DATA_MIN, max_bytes=MAX_BYTES, min_bytes=MIN_BYTES, min_palavras=MIN_PAL,
                       max_por_fonte=MAX_FONTE, n_prompts=N_PROMPTS, prompts_rodizio_por_fonte=True, limite_13g_wikitext_por_doc=LIM_WT,
                       limite_quase_duplicata=LIM_DUP, semente=0, prompt_bytes=PROMPT_BYTES,
                       continuacao_bytes=CONT_BYTES),
        contaminacao_wikitext=dict(frac_13g_global_final=frac_global, docs_descartados=len(descart_wt),
                                   max_frac_doc_final=max(d["frac_13g_wikitext"] for d in final),
                                   docs_com_algum_13g=sum(d["frac_13g_wikitext"] > 0 for d in final)),
        quase_duplicatas_descartadas=dups, motivos_descarte=dict(motivos),
        docs=[{k: d[k] for k in ["id", "fonte", "data", "url", "papel", "n_bytes", "n_palavras", "sha256"]}
              for d in final])
    with open(pasta / "manifesto.json", "w", encoding="utf-8") as fo:
        json.dump(man, fo, ensure_ascii=False, indent=1)
    print(json.dumps({k: man[k] for k in ["n_docs", "n_bpb", "n_prompt", "por_fonte", "datas", "bytes_bpb",
                                          "contaminacao_wikitext", "sha256_textos_jsonl"]}, ensure_ascii=False,
                     indent=1))


if __name__ == "__main__":
    main()
