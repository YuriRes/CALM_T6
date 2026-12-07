"""Piloto do juiz de coerência (rodada 1, ramo G): monta 16 pares (A, B) às cegas com gabarito separado.

Fontes: gerações do E8 (CALM-M, L, XL; prompts e semente/continuação registrados) e as continuações
HUMANAS reais do WikiText-103 teste (as 48 palavras após as 60 do prompt, como em
CALM_T6/experiments/e08_n_extremo/gerar.py::continuacoes_reais).

Cuidados para não vazar a origem:
* o prompt mostrado é o prompt EFETIVO do E8 (cortado em múltiplo de 4 tokens e decodificado pelo
  tokenizer do CALM); a continuação humana recebe de volta as palavras que o corte removeu, para
  emendar exatamente no ponto onde o CALM começou a gerar;
* a mesma normalização vale para tudo (prompt, A, B): artefatos do WikiText ("@-@", " , ") desfeitos,
  quebras de linha e espaços colapsados, corte nas primeiras 48 palavras;
* posição A/B e ordem dos pares sorteadas com semente fixa; pares.jsonl só tem par, prompt, A, B.

Uso (no Linux, sem GPU): python3 gerar_pares.py
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from datetime import datetime, timezone
from pathlib import Path

AQUI = Path(__file__).resolve().parent
EXP = AQUI.parents[2]                     # .../experimentos
WIKITEXT = EXP / "CALM_T6/external/calm/data/wikitext_document_level-test.json"
E8 = {"M": EXP / "CALM_T6/results/e08_n_extremo/geracao_m.json",
      "L": EXP / "_spark/calm-fila/e8_l_fp32.json",
      "XL": EXP / "_spark/calm-fila/e8_xl_fp32.json"}
SEMENTE = 20261206
PALAVRAS = 48
PALAVRAS_PROMPT, N_WIKITEXT = 60, 3       # iguais ao E8


def normalizar(texto: str) -> str:
    t = texto.replace(" @-@ ", "-").replace(" @,@ ", ",").replace(" @.@ ", ".")
    t = re.sub(r"\s+", " ", t).strip()
    t = re.sub(r" ([,.;:!?)\]}%])", r"\1", t)
    t = re.sub(r"([(\[{]) ", r"\1", t)
    t = re.sub(r" (n't|'s|'re|'ve|'ll|'d|'m)\b", r"\1", t)
    partes = t.split('"')                           # aspas do WikiText (" Craig ") sem espaço interno,
    if len(partes) % 2 == 1:                        # só quando as aspas fecham em pares
        t = '"'.join(p.strip() if i % 2 else p for i, p in enumerate(partes))
    return t


def cortar(texto: str, n: int = PALAVRAS) -> str:
    return " ".join(normalizar(texto).split()[:n])


def humanos() -> dict[str, str]:
    """prompt efetivo normalizado -> continuação humana emendada no ponto de corte do E8."""
    docs = [json.loads(l)["text"] for l in WIKITEXT.read_text(encoding="utf-8").splitlines()]
    escolhidos = docs[:: max(1, len(docs) // N_WIKITEXT)][:N_WIKITEXT]
    efetivos = {normalizar(g["prompt_efetivo"]) for g in json.loads(E8["M"].read_text())["geracoes"]}
    saida = {}
    for doc in escolhidos:
        longo = normalizar(" ".join(doc.split()[:PALAVRAS_PROMPT + PALAVRAS + 4]))
        casa = [e for e in efetivos if longo.startswith(e)]
        assert len(casa) == 1, f"prompt efetivo não encontrado para: {longo[:60]}"
        saida[casa[0]] = longo[len(casa[0]):]
    return saida


def main() -> None:
    gers = {m: json.loads(p.read_text())["geracoes"] for m, p in E8.items()}
    hum = humanos()
    prompts = list(dict.fromkeys(normalizar(g["prompt_efetivo"]) for g in gers["M"]))
    wiki = [p for p in prompts if p in hum]            # Boulter, Eastern Exit, Manila
    livres = [p for p in prompts if p not in hum]      # Supervised learning, Goiânia
    usados: set[str] = set()

    def calm(modelo, regra, prompt, chave=lambda g: (g["semente"], g["continuacao"])):
        """Primeira geração (na ordem de `chave`) ainda não usada em outro par."""
        cands = sorted((g for g in gers[modelo] if g["regra"] == regra and normalizar(g["prompt_efetivo"]) == prompt),
                       key=chave)
        for g in cands:
            txt = cortar(g["texto"])
            if txt not in usados and len(txt.split()) >= 30:
                usados.add(txt)
                return txt, {"fonte": f"CALM-{modelo}", "regra": regra, "semente": g["semente"],
                             "continuacao": g["continuacao"], "repeticao_4gramas": g["repeticao_4gramas"],
                             "ppl_gpt2": g.get("ppl_gpt2"), "arquivo": str(E8[modelo].relative_to(EXP))}
        raise RuntimeError(f"sem geração livre: {modelo} {regra} {prompt[:30]}")

    def humano(prompt):
        return cortar(hum[prompt]), {"fonte": "humano (WikiText-103 teste)", "arquivo": str(WIKITEXT.relative_to(EXP))}

    pares = []   # (tipo, prompt, (txt1, meta1), (txt2, meta2), esperado: 1, 2 ou 0=empate)
    FORCA = {"humano x CALM-M": "forte", "humano x CALM-XL": "forte", "humano x CALM-L": "forte", "idênticos": "forte",
             "CALM-L T=1/2 N=5000 x CALM-M T=1": "forte", "loop": "média", "CALM-XL N=20000 x CALM-M N=20000": "fraca"}
    for p in wiki:
        pares.append(("humano x CALM-M T=1 (salada)", p, humano(p), calm("M", "T=1", p), 1))
    for p in wiki:
        pares.append(("humano x CALM-XL T=1/2 N=20000", p, humano(p), calm("XL", "T=1/2 N=20000", p), 1))
    for p in [wiki[0], wiki[2], livres[1]]:
        pares.append(("CALM-XL N=20000 x CALM-M N=20000", p, calm("XL", "T=1/2 N=20000", p),
                      calm("M", "T=1/2 N=20000", p), 1))
    # loop: T=1/4 com MAIS repetição de 4-gramas × T=1/2 N=20000 com MENOS, mesmo modelo e prompt
    mais_rep = lambda g: (-g["repeticao_4gramas"], g["semente"], g["continuacao"])
    # sem loop: repetição <= 0,05 e, entre essas, a de menor ppl GPT-2 (evita escolher lixo só por não repetir)
    menos_rep = lambda g: (g["repeticao_4gramas"] > 0.05, g.get("ppl_gpt2") or 1e9, g["semente"], g["continuacao"])
    for modelo, p in [("XL", wiki[0]), ("XL", wiki[1]), ("M", wiki[0])]:
        pares.append((f"loop (CALM-{modelo} T=1/4) x sem loop (CALM-{modelo} T=1/2 N=20000)", p,
                      calm(modelo, "T=1/4 N=20000", p, mais_rep), calm(modelo, "T=1/2 N=20000", p, menos_rep), 2))
    for modelo, regra, p in [("XL", "T=1/2 N=2000", livres[0]), ("L", "T=1/2 N=5000", wiki[1])]:
        t = calm(modelo, regra, p)
        pares.append((f"idênticos (CALM-{modelo} {regra})", p, t, t, 0))
    p = wiki[2]
    pares.append(("humano x CALM-L T=1/2 N=5000", p, humano(p), calm("L", "T=1/2 N=5000", p), 1))
    p = livres[0]
    pares.append(("CALM-L T=1/2 N=5000 x CALM-M T=1 (salada)", p, calm("L", "T=1/2 N=5000", p), calm("M", "T=1", p), 1))
    assert len(pares) == 16

    rng = random.Random(SEMENTE)
    rng.shuffle(pares)
    linhas, chave = [], []
    for i, (tipo, prompt, (t1, m1), (t2, m2), esperado) in enumerate(pares, 1):
        troca = rng.random() < 0.5
        (a, ma), (b, mb) = ((t2, m2), (t1, m1)) if troca else ((t1, m1), (t2, m2))
        esp = "empate" if esperado == 0 else ("A" if (esperado == 1) != troca else "B")
        pid = f"p{i:02d}"
        linhas.append({"par": pid, "prompt": prompt, "A": a, "B": b})
        forca = next(v for k, v in FORCA.items() if tipo.startswith(k))
        chave.append({"par": pid, "tipo": tipo, "esperado_mais_coerente": esp, "forca_do_controle": forca, "A": ma, "B": mb,
                      "palavras_A": len(a.split()), "palavras_B": len(b.split())})
    (AQUI / "pares.jsonl").write_text("".join(json.dumps(l, ensure_ascii=False) + "\n" for l in linhas), encoding="utf-8")
    sha = hashlib.sha256((AQUI / "pares.jsonl").read_bytes()).hexdigest()
    (AQUI / "_chave").mkdir(exist_ok=True)
    meta = {"descricao": "Gabarito do piloto do juiz de coerência (NÃO mostrar aos juízes)",
            "criado_em": datetime.now(timezone.utc).isoformat(), "script": "gerar_pares.py", "semente": SEMENTE,
            "sha256_pares_jsonl": sha, "palavras_por_texto": PALAVRAS,
            "normalizacao": "artefatos WikiText desfeitos (@-@, espaço antes de pontuação), espaços/quebras colapsados, "
                            "corte nas primeiras 48 palavras; idem para prompt, A e B",
            "prompt": "prompt efetivo do E8 (múltiplo de 4 tokens); humano emendado no mesmo ponto",
            "esperado": "A/B = texto que deveria ser julgado mais coerente; empate = textos idênticos",
            "forca_do_controle": "forte = resposta certa inequívoca; média = loop vs. sem loop (ambos CALM); "
                                 "fraca = XL vs. M com N=20000 (expectativa pela escala/BrierLM, não gabarito duro)",
            "contagem_por_tipo": {t: sum(c["tipo"] == t for c in chave) for t in dict.fromkeys(c["tipo"] for c in chave)}}
    (AQUI / "_chave" / "chave.json").write_text(json.dumps({"meta": meta, "pares": chave}, ensure_ascii=False, indent=2),
                                                encoding="utf-8")
    print(f"{len(linhas)} pares; sha256 {sha[:12]}")
    for c in chave:
        print(c["par"], c["esperado_mais_coerente"], c["forca_do_controle"], c["tipo"])


if __name__ == "__main__":
    main()
