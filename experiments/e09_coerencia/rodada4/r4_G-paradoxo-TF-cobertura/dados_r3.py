"""Carregador comum (r4_G e r4_A; cópia idêntica nas duas pastas): junta por posição os JSONs da R3 e os estratos de palavra.

Fontes (1959 posições, posicoes_wikitext(por_doc=32, semente 0)):
  M  = _spark/calm-fila/r3_C-calibracao-orcamento-M.json      (N = 2000; acc_bloco, c4, ck)
  XL = _spark/calm-fila/r3_E-escala-cabeca-XL.json            (idem)
  LM = _laco/fila3050/saidas/r3_E-escala-cabeca-XL_lm.json    (pythia410m, gpt2: n_validas, p_hat, c4, ck)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import gammaln

EXP = Path("<RAIZ_LINUX>/experimentos")
F_M = EXP / "_spark/calm-fila/r3_C-calibracao-orcamento-M.json"
F_XL = EXP / "_spark/calm-fila/r3_E-escala-cabeca-XL.json"
F_LM = EXP / "_laco/fila3050/saidas/r3_E-escala-cabeca-XL_lm.json"
N_CALM = 2000


def _alnum(c: str) -> bool:
    return c.isalnum()


def meio_de_palavra(t_ant: str, t_prox: str) -> bool:
    """t_prox continua a palavra de t_ant (strings byte-level do Llama-3; 'Ġ' espaço, 'Ċ' nova linha)."""
    if not t_ant or not t_prox:
        return False
    if t_prox[0] in "ĠĊ":
        return False
    return _alnum(t_prox[0]) and _alnum(t_ant[-1])


def p_cobre_hiper(K, n, N=N_CALM):
    """P(≥1 acerto em n sorteados sem reposição de N com K acertos) = 1 − C(N−K,n)/C(N,n). Vetorizado."""
    K = np.asarray(K, dtype=np.float64)
    n = np.asarray(n, dtype=np.float64)
    ok = (N - K) >= n
    lz = np.where(ok, gammaln(N - K + 1) - gammaln(N - K - n + 1) - gammaln(N + 1) + gammaln(N - n + 1), -np.inf)
    return np.where(K <= 0, 0.0, 1.0 - np.exp(lz))


def carregar():
    """-> dict de arrays numpy alinhados por posição (ordem do r3_C) + estratos."""
    M = json.load(open(F_M))["por_posicao"]
    XL = json.load(open(F_XL))["por_posicao"]
    LM = json.load(open(F_LM))["por_posicao"]
    chave = lambda l: (l["doc"], l["j"])
    ixl = {chave(l): l for l in XL}
    ilm = {chave(l): l for l in LM}
    assert len(M) == len(XL) == len(LM) == 1959
    # ids reconstruídos com o tokenizer Llama do CALM
    sys.path.insert(0, str(EXP / "_laco/rodada3/C-calibracao-orcamento-M"))
    from posicoes import posicoes_wikitext
    from calm_t6.upstream import carregar_tokenizer
    tok = carregar_tokenizer("m")
    docs = {it["doc"]: it["ids"] for it in posicoes_wikitext(tok, por_doc=32)}
    D = {k: [] for k in ("doc", "j", "pM", "pXL", "c4M", "c4XL", "pP", "nP", "c4P", "pG", "nG", "c4G",
                         "piCkM", "piCkXL", "piCkP", "meio_inicio", "meio_fim", "fim_def", "artefato",
                         "digito_inicio", "digito_fim", "ids_conferem")}
    for l in M:
        k = chave(l)
        x, lm = ixl[k], ilm[k]
        ids = docs[l["doc"]]
        j = l["j"]
        blk = ids[4 * j:4 * j + 4]
        D["ids_conferem"].append(blk == l["bloco_verdadeiro"] == x["bloco_verdadeiro"])
        ts = tok.convert_ids_to_tokens(ids[4 * j - 1:4 * j + 5])     # t(4j−1) .. t(4j+4) (pode faltar o último)
        D["meio_inicio"].append(meio_de_palavra(ts[0], ts[1]))
        tem_prox = len(ts) == 6
        D["fim_def"].append(tem_prox)
        D["meio_fim"].append(meio_de_palavra(ts[4], ts[5]) if tem_prox else False)
        texto = tok.decode(blk, clean_up_tokenization_spaces=False)
        D["artefato"].append(("@" in texto) or ("<unk>" in texto))
        st = texto.lstrip()
        D["digito_inicio"].append(bool(st) and st[0].isdigit())
        D["digito_fim"].append(bool(texto) and texto[-1].isdigit())
        D["doc"].append(l["doc"]); D["j"].append(j)
        D["pM"].append(l["acc_bloco"]); D["pXL"].append(x["acc_bloco"])
        D["c4M"].append(l["c4"]); D["c4XL"].append(x["c4"])
        D["piCkM"].append(float(np.prod(l["ck"]))); D["piCkXL"].append(float(np.prod(x["ck"])))
        for nome, pre in (("pythia410m", "P"), ("gpt2", "G")):
            o = lm[nome]
            D["n" + pre].append(o["n_validas"])
            D["p" + pre].append(o.get("p_hat_bloco_verdadeiro", np.nan) if o["n_validas"] > 0 else np.nan)
            D["c4" + pre].append(o.get("c4", np.nan) if o["n_validas"] >= 2 else np.nan)
            if pre == "P":
                D["piCkP"].append(float(np.prod(o["ck"])) if o["n_validas"] >= 2 else np.nan)
    D = {k: np.asarray(v) for k, v in D.items()}
    D["KM"] = np.rint(D["pM"] * N_CALM)
    D["KXL"] = np.rint(D["pXL"] * N_CALM)
    D["hitsP"] = np.rint(np.nan_to_num(D["pP"]) * D["nP"])
    D["hitsG"] = np.rint(np.nan_to_num(D["pG"]) * D["nG"])
    return D


def bootstrap_docs(docs, estat, B=5000, semente=0):
    """estat(mascara_pesos) -> float ou array; reamostra documentos (pesos = nº de vezes sorteado). -> (ponto, réplicas)."""
    ud = np.unique(docs)
    idx = {d: np.where(docs == d)[0] for d in ud}
    ponto = estat(np.ones(len(docs)))
    rng = np.random.default_rng(semente)
    reps = []
    for _ in range(B):
        s = rng.choice(ud, len(ud), replace=True)
        w = np.zeros(len(docs))
        for d, c in zip(*np.unique(s, return_counts=True)):
            w[idx[d]] = c
        reps.append(estat(w))
    return ponto, np.asarray(reps, dtype=np.float64)


def ic(reps, q=(2.5, 97.5)):
    r = reps[np.isfinite(reps)] if reps.ndim == 1 else reps
    return [float(np.percentile(r, q[0])), float(np.percentile(r, q[1]))]
