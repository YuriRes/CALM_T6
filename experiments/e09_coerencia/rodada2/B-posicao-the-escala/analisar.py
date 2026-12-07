"""r2 B-posicao-the-escala (N0, CPU): P(" the" | posição no bloco) por escala (E8: M, L, XL) contra o humano na mesma grade.

Sem GPU. Retokeniza as continuações do E8 com o tokenizer do CALM (sem tokens especiais); a grade começa no início da
continuação (o prompt do E8 tem comprimento múltiplo de 4). Humano: os 3 documentos do WikiText-103 teste do E8,
tokenizados inteiros (cru, como o prompt do E8); grade = posição a partir do início do documento; blocos depois do prompt.
Validação da retokenização: r1_B-thethe (ids verdadeiros) × os mesmos textos retokenizados. Ver PLANO.md.
Uso: python analisar.py   (grava resultado_n0.json nesta pasta)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import g3_comum as G
from calm_t6.registro import metadados, salvar_json
from calm_t6.upstream import carregar_tokenizer

EXP = Path("<RAIZ_LINUX>/experimentos")
FONTES = {"m": EXP / "CALM_T6/results/e08_n_extremo/geracao_m.json",
          "l": EXP / "_spark/calm-fila/e8_l_fp32.json",
          "xl": EXP / "_spark/calm-fila/e8_xl_fp32.json"}
R1_THETHE = EXP / "_spark/calm-fila/r1_B-thethe-fase-decoder.json"
REGRA_PRINCIPAL = "T=1/2 N=2000"
K = 4
NB = 5000


def contagens(seqs, the_id):
    """seqs: listas de ids começando num início de bloco -> (the[4], blocos[4]) por posição (só blocos completos)."""
    the, tot = np.zeros(4, int), np.zeros(4, int)
    for s in seqs:
        n = len(s) - len(s) % K
        for i in range(n):
            tot[i % K] += 1
            the[i % K] += s[i] == the_id
    return the, tot


def por_texto(seqs, the_id):
    return np.array([np.concatenate(contagens([s], the_id)) for s in seqs])   # (T, 8): the[4], tot[4]


def razao(the, tot):
    p = the / np.maximum(tot, 1)
    m = p[:3].mean()
    return float(p[3] / m) if m > 0 else float("nan")


def boot_razao(mat, semente=0):
    """Bootstrap sobre textos: devolve (amostras de R, amostras de max/min)."""
    rng = np.random.default_rng(semente)
    rs, mm = [], []
    for _ in range(NB):
        s = mat[rng.integers(0, len(mat), len(mat))].sum(0)
        p = s[:4] / np.maximum(s[4:], 1)
        rs.append(p[3] / p[:3].mean() if p[:3].mean() > 0 else np.nan)
        mm.append(p.max() / p.min() if p.min() > 0 else np.nan)
    return np.array(rs), np.array(mm)


def descrever(seqs, the_id, semente=0):
    mat = por_texto(seqs, the_id)
    s = mat.sum(0)
    the, tot = s[:4], s[4:]
    p = the / np.maximum(tot, 1)
    rs, mm = boot_razao(mat, semente)
    return {"n_textos": len(seqs), "blocos": int(tot[3]), "the_por_posicao": the.tolist(), "tokens_por_posicao": tot.tolist(),
            "p_the": [float(x) for x in p],
            "ic95_wilson": [G.ic_binomial(int(a), int(b)) for a, b in zip(the, tot)],
            "razao_pos4_media123": razao(the, tot), "ic95_razao": [float(np.nanpercentile(rs, 2.5)), float(np.nanpercentile(rs, 97.5))],
            "max_sobre_min": float(p.max() / p.min()) if p.min() > 0 else None,
            "ic95_max_sobre_min": [float(np.nanpercentile(mm, 2.5)), float(np.nanpercentile(mm, 97.5))],
            "_boot_razao": rs}


def limpar(d):
    return {k: v for k, v in d.items() if not k.startswith("_")}


def main():
    tok = carregar_tokenizer("m")
    the_id = tok(" the", add_special_tokens=False).input_ids[0]
    retok = lambda t: tok(t, add_special_tokens=False).input_ids
    saida = {"meta": metadados("r2 B-posicao-the-escala N0: P(' the' | posição no bloco) por escala vs humano",
                               id="r2_B-posicao-the-escala_n0"),
             "config": {"fontes": {k: str(v.relative_to(EXP)) for k, v in FONTES.items()}, "regra_principal": REGRA_PRINCIPAL,
                        "the_id": the_id, "retokenizacao": "tokenizer do CALM, add_special_tokens=False, grade a partir do início da continuação",
                        "humano": "3 documentos do E8 (WikiText-103 teste, cru = ' '.join(doc.split())), tokenizados inteiros; "
                                  "blocos a partir do fim do prompt (60 palavras cortadas em múltiplo de 4 tokens); bootstrap sobre janelas de 16 blocos",
                        "razao": "P(pos4) / média(P(pos1), P(pos2), P(pos3)); IC por bootstrap sobre textos (5000)"},
             "escalas": {}, "humano": {}, "validacao_retokenizacao": {}}

    boots = {}
    for m, f in FONTES.items():
        d = json.loads(f.read_text())
        por_regra = {}
        for regra in dict.fromkeys(g["regra"] for g in d["geracoes"]):
            ids = [retok(g["texto"]) for g in d["geracoes"] if g["regra"] == regra]
            r = descrever(ids, the_id)
            alinh = [x for x in ids if len(x) == 64]
            r["alinhadas_64"] = limpar(descrever(alinh, the_id)) if alinh else None
            if regra == REGRA_PRINCIPAL:
                boots[m] = r["_boot_razao"]
            por_regra[regra] = limpar(r)
        ids_t = [retok(g["texto"]) for g in d["geracoes"] if g["regra"] != "T=1"]
        saida["escalas"][m] = {"principal": por_regra[REGRA_PRINCIPAL], "por_regra": por_regra,
                               "agregado_T_menor_1": limpar(descrever(ids_t, the_id))}
        p = por_regra[REGRA_PRINCIPAL]
        print(f"{m:3s} {REGRA_PRINCIPAL}: p_the {np.round(p['p_the'], 3)} R {p['razao_pos4_media123']:.2f} "
              f"{np.round(p['ic95_razao'], 2)} blocos {p['blocos']}", flush=True)

    # razões entre escalas (bootstrap independente)
    comp = {}
    for a, b in (("xl", "m"), ("l", "m"), ("xl", "l")):
        q = boots[a] / boots[b]
        comp[f"R_{a}/R_{b}"] = {"pontual": saida["escalas"][a]["principal"]["razao_pos4_media123"] /
                                           saida["escalas"][b]["principal"]["razao_pos4_media123"],
                                "ic95": [float(np.nanpercentile(q, 2.5)), float(np.nanpercentile(q, 97.5))]}
    saida["comparacao_escalas"] = comp

    # humano: mesmos documentos do E8, mesma grade
    docs = G.documentos()
    janelas, janela_64 = [], []
    for i in G.indices_docs_e8():
        cru = " ".join(docs[i].split())
        ids_doc = retok(cru)
        p_ids = G.ids_cortados(tok, " ".join(docs[i].split()[:G.PALAVRAS_POR_PROMPT]), K)
        lp = len(p_ids)
        prefixo_ok = ids_doc[:lp] == p_ids
        resto = ids_doc[lp:]
        janela_64.append(resto[:64])
        janelas.extend(resto[j:j + 64] for j in range(0, len(resto) - 63, 64))
        saida["humano"].setdefault("docs", []).append({"indice": i, "tokens_prompt": lp, "prefixo_igual_ao_prompt": prefixo_ok,
                                                        "tokens_continuacao": len(resto)})
    h = descrever(janelas, the_id)
    saida["humano"]["mesmos_docs_e8"] = limpar(h)
    saida["humano"]["janela_64_apos_prompt"] = limpar(descrever(janela_64, the_id))
    for nome, textos in (("wikitext_teste_cru", [" ".join(d.split()) for d in docs]),
                         ("wikitext_teste_detok", [G.detok_wikitext(d) for d in docs])):
        jan = []
        for t in textos:
            ids = retok(t)
            jan.extend(ids[j:j + 64] for j in range(0, len(ids) - 63, 64))
        saida["humano"][nome] = limpar(descrever(jan, the_id))
    print(f"humano (docs E8): p_the {np.round(h['p_the'], 3)} max/min {h['max_sobre_min']:.2f} R {h['razao_pos4_media123']:.2f} "
          f"blocos {h['blocos']}", flush=True)

    # validação da retokenização: ids verdadeiros (r1_B-thethe, oficial M T=1/2 N=2000) x retokenizados
    if R1_THETHE.exists():
        d = json.loads(R1_THETHE.read_text())
        gs = [g for g in d["geracoes"] if g["condicao"] == "oficial"]
        verd = [g["tokens"] for g in gs]
        ret = [retok(g["texto"]) for g in gs]
        saida["validacao_retokenizacao"] = {"fonte": str(R1_THETHE.relative_to(EXP)),
                                            "ids_verdadeiros": limpar(descrever(verd, the_id)),
                                            "retokenizados": limpar(descrever(ret, the_id)),
                                            "fracao_retok_identica": float(np.mean([a == b for a, b in zip(verd, ret)]))}

    # previsões e decisão
    pm, pxl = saida["escalas"]["m"]["principal"], saida["escalas"]["xl"]["principal"]
    hum = saida["humano"]["mesmos_docs_e8"]
    rx = comp["R_xl/R_m"]
    saida["previsoes"] = {
        "humano_max_min_le_1_3": {"valor": hum["max_sobre_min"], "ic95": hum["ic95_max_sobre_min"], "cumpre": hum["max_sobre_min"] <= 1.3},
        "humano_faixa_0_07_0_11": {"valor": hum["p_the"], "cumpre": all(0.07 <= x <= 0.11 for x in hum["p_the"])},
        "R_xl_le_0_6_R_m": {"valor": rx["pontual"], "ic95": rx["ic95"], "cumpre": rx["pontual"] <= 0.6},
        "p_pos4_xl_le_0_15": {"valor": pxl["p_the"][3], "ic95": pxl["ic95_wilson"][3], "cumpre": pxl["p_the"][3] <= 0.15},
    }
    cai = rx["pontual"] <= 0.6 and rx["ic95"][1] < 1
    nao_cai = rx["ic95"][0] <= 1 <= rx["ic95"][1] or rx["pontual"] >= 1
    saida["decisao"] = {
        "cai_com_escala": cai, "nao_cai": nao_cai,
        "leitura": ("viés cai com a escala: 'the the' como limitação de porte; higiene B-thethe opcional" if cai else
                    "viés não cai com a escala: hipótese de viés de treino na posição da grade (A-fase-grade)" if nao_cai else
                    "intermediário: cai, mas menos que o previsto (IC da razão abaixo de 1, pontual > 0,6)"),
        "guardas": {"blocos_por_escala_ge_300": all(saida["escalas"][m]["principal"]["blocos"] >= 300 for m in FONTES),
                    "blocos_humano": hum["blocos"], "mesma_retokenizacao": True},
        "p_pos4_m": pm["p_the"][3], "p_pos4_xl": pxl["p_the"][3]}
    # EXPLORATÓRIO (não registrado no PLANO; visto depois da 1ª execução): o viés existe já em T=1 (uma amostra da
    # cabeça) ou só aparece com a regra de votação (T<1, N grande)? R(T=1) por escala e R(T<1)/R(T=1).
    expl = {}
    for m in FONTES:
        d = json.loads(FONTES[m].read_text())
        ids1 = [retok(g["texto"]) for g in d["geracoes"] if g["regra"] == "T=1"]
        idsv = [retok(g["texto"]) for g in d["geracoes"] if g["regra"] != "T=1" and g["n_amostras"] >= 2000]
        r1, rv = descrever(ids1, the_id, 1), descrever(idsv, the_id, 2)
        q = rv["_boot_razao"] / r1["_boot_razao"]
        expl[m] = {"T=1": limpar(r1), "T<1_N>=2000": limpar(rv),
                   "razao_R_votacao_sobre_R_T1": {"pontual": rv["razao_pos4_media123"] / r1["razao_pos4_media123"],
                                                 "ic95": [float(np.nanpercentile(q, 2.5)), float(np.nanpercentile(q, 97.5))]}}
        print(f"[expl] {m}: R(T=1) {r1['razao_pos4_media123']:.2f} {np.round(r1['ic95_razao'], 2)}  "
              f"R(T<1,N>=2000) {rv['razao_pos4_media123']:.2f} {np.round(rv['ic95_razao'], 2)}")
    saida["exploratorio_T1_vs_votacao"] = {"nota": "não registrado no PLANO; sugerido pelos números por regra", "por_escala": expl}
    print(json.dumps({"previsoes": saida["previsoes"], "decisao": saida["decisao"], "comparacao": comp}, indent=1, ensure_ascii=False))
    out = Path(__file__).with_name("resultado_n0.json")
    salvar_json(out, saida)
    print("salvo em", out)


if __name__ == "__main__":
    main()
