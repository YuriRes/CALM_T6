"""r3_F-objetivo-conjunta, parte 0 (N0 sobre JSONs existentes do CALM-M): o ES ordena contextos, mas não ordena cabeças?

(0a) Spearman(−ES_ruidoso, acc_tok) entre as 983 posições do r1_F-dispersao-vs-margem (a = 1), IC por bootstrap de documentos.
(0b) Concordância de sinal ΔES × Δacc_bloco_amostra entre cabeças geradoras do r2_H-sonda-cabeca (oficial, 4, 8, 16 blocos),
     por documento e par de cabeças, empates de acc excluídos; IC por bootstrap de documentos.
Secundário: o mesmo com acc_tok_amostra; e as 9 escalas a ∈ [0,6; 1,4] do r1 tratadas como "cabeças" por posição.
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

RAIZ = Path("<RAIZ_LINUX>/experimentos")
F1 = RAIZ / "_spark/calm-fila/r1_F-dispersao-vs-margem.json"
F2 = RAIZ / "_spark/calm-fila/r2_H-sonda-cabeca.json"
NB = 5000
rng = np.random.default_rng(0)


def concord(dE, dA):
    """ES menor é melhor; acc maior é melhor. Concordante: ES melhor ⇔ acc melhor. Empates em acc (ou ES) fora."""
    m = (dA != 0) & (dE != 0)
    return (np.sign(-dE[m]) == np.sign(dA[m])), m.sum()


def main():
    d1 = json.load(open(F1))
    esc = d1["config"]["escalas"]
    i1 = esc.index(1.0)
    P = d1["por_posicao"]
    docs = np.array([p["doc"] for p in P])
    es = np.array([p["es_ruidoso"] for p in P])            # (P, 10)
    at = np.array([p["acc_tok"] for p in P])
    ab = np.array([p["acc_bloco"] for p in P])
    ud = np.unique(docs)
    por_doc = {u: np.where(docs == u)[0] for u in ud}

    def sp(idx, a=i1, acc=at):
        return spearmanr(-es[idx, a], acc[idx, a]).correlation
    rho = sp(np.arange(len(P)))
    bs = []
    for _ in range(NB):
        idx = np.concatenate([por_doc[u] for u in rng.choice(ud, len(ud))])
        bs.append(sp(idx))
    rho_bloco = spearmanr(-es[:, i1], ab[:, i1]).correlation
    # Spearman dentro de documento (média das correlações por doc), para separar "documento fácil" de "posição fácil"
    rho_intra = [spearmanr(-es[ix, i1], at[ix, i1]).correlation for ix in por_doc.values() if np.std(at[ix, i1]) > 0]
    # Spearman com ES contra μ (alvo determinístico)
    esmu = np.array([p["es_mu"] for p in P])
    rho_mu = spearmanr(-esmu[:, i1], at[:, i1]).correlation

    # escalas como cabeças (a ∈ 0,6..1,4; a = 0 é a média, fora)
    sc = [j for j, a in enumerate(esc) if a > 0]
    res_esc = {}
    for nome, acc in (("acc_bloco", ab), ("acc_tok", at)):
        hits, n = [], 0
        por_pos = []
        for p in range(len(P)):
            h_p = []
            for j, k in itertools.combinations(sc, 2):
                c, m = concord(np.array([es[p, j] - es[p, k]]), np.array([acc[p, j] - acc[p, k]]))
                h_p += list(c)
            por_pos.append(h_p)
        tot = [x for h in por_pos for x in h]
        doc_hits = {u: [x for i in por_doc[u] for x in por_pos[i]] for u in ud}
        bsc = []
        for _ in range(2000):
            s = rng.choice(ud, len(ud))
            v = [x for u in s for x in doc_hits[u]]
            bsc.append(np.mean(v) if v else np.nan)
        res_esc[nome] = {"concordancia": float(np.mean(tot)) if tot else None, "n_pares_sem_empate": len(tot),
                         "ic95": [float(np.nanpercentile(bsc, 2.5)), float(np.nanpercentile(bsc, 97.5))]}

    # ---------------- H-sonda: cabeças geradoras por documento
    d2 = json.load(open(F2))
    PD = d2["por_documento"]
    cabs = ["oficial", "cabeca_4blocos", "cabeca_8blocos", "cabeca_16blocos"]
    dids = sorted(PD["oficial"].keys())
    res_cab = {}
    for nome in ("acc_bloco_amostra", "acc_tok_amostra", "acc_bloco_media", "acc_tok_media"):
        por_d = {}
        for dd in dids:
            h = []
            for a, b in itertools.combinations(cabs, 2):
                dE = PD[a][dd]["es_ruidoso"] - PD[b][dd]["es_ruidoso"]
                dA = PD[a][dd][nome] - PD[b][dd][nome]
                c, m = concord(np.array([dE]), np.array([dA]))
                h += list(c)
            por_d[dd] = h
        tot = [x for h in por_d.values() for x in h]
        bsc = []
        for _ in range(NB):
            s = rng.choice(dids, len(dids))
            v = [x for u in s for x in por_d[u]]
            bsc.append(np.mean(v))
        # por par de cabeças (agregado no documento)
        par = {}
        for a, b in itertools.combinations(cabs, 2):
            dE = np.array([PD[a][dd]["es_ruidoso"] - PD[b][dd]["es_ruidoso"] for dd in dids])
            dA = np.array([PD[a][dd][nome] - PD[b][dd][nome] for dd in dids])
            c, m = concord(dE, dA)
            par[f"{a}-{b}"] = {"concordancia": float(c.mean()) if m else None, "n": int(m),
                               "dES_medio": float(dE.mean()), "dacc_medio": float(dA.mean())}
        res_cab[nome] = {"concordancia": float(np.mean(tot)), "n_pares_sem_empate": len(tot),
                         "ic95": [float(np.percentile(bsc, 2.5)), float(np.percentile(bsc, 97.5))], "por_par": par}
    # Spearman entre documentos para a oficial (secundário)
    rho_doc_of = spearmanr([-PD["oficial"][dd]["es_ruidoso"] for dd in dids],
                           [PD["oficial"][dd]["acc_tok_amostra"] for dd in dids]).correlation

    out = {
        "fontes": [str(F1), str(F2)],
        "parte0a_spearman_menosES_acc_tok_posicoes": {"rho": float(rho), "ic95_boot_doc": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                                                      "n_posicoes": len(P), "n_docs": len(ud), "escala_a": 1.0,
                                                      "rho_acc_bloco": float(rho_bloco), "rho_intra_doc_media": float(np.mean(rho_intra)),
                                                      "n_docs_intra": len(rho_intra), "rho_es_mu": float(rho_mu)},
        "parte0a_spearman_docs_oficial_hsonda": float(rho_doc_of),
        "parte0b_concordancia_cabecas_hsonda": res_cab,
        "parte0b_secundario_escalas_r1": res_esc,
        "previsao": {"spearman_ge_0_4": bool(rho >= 0.4),
                     "concordancia_acc_bloco_amostra_le_0_55": bool(res_cab["acc_bloco_amostra"]["concordancia"] <= 0.55)},
        "nota": "ES orientado como perda (menor é melhor) nas duas fontes; concordante = ES melhor ⇔ acc melhor; empates fora.",
    }
    sys.path.insert(0, str(RAIZ / "CALM_T6/src"))
    from calm_t6.registro import metadados, salvar_json
    saida = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "parte0.json"
    salvar_json(saida, {"meta": metadados("r3_F-objetivo-conjunta parte 0 (N0): ES ordena contextos, não cabeças?"), **out})
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
