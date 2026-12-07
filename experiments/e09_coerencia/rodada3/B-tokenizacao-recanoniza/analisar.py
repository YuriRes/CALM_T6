"""r3_B-tokenizacao-recanoniza, estágio 1 (N0, CPU): taxa de blocos com ids não canônicos nas gerações existentes.

Uso: python analisar.py [--saida resultado_n0.json] [--rapido]
"""
from __future__ import annotations

import argparse
import difflib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from calm_t6.registro import metadados, salvar_json
from calm_t6.upstream import carregar_autoencoder, carregar_tokenizer

EXP = Path("<RAIZ_LINUX>/experimentos")
F_DPEN = EXP / "_spark/calm-fila/r2_D-penalidade-latente.json"
F_ANC = EXP / "_spark/calm-fila/r2_G-ancora-pythia.json"
F_THE = EXP / "_spark/calm-fila/r1_B-thethe-fase-decoder.json"
K = 4
NB = 5000


LIMPEZA = False   # clean_up_tokenization_spaces do decode (o tokenizer do CALM vem com True: apaga espaço antes de , . 's)


def nao_canonicos(tok, ids):
    """Máscara (len(ids),) True onde o token não sobrevive a decode→encode; e exemplos."""
    ids = list(ids)
    texto = tok.decode(ids, clean_up_tokenization_spaces=LIMPEZA)
    novo = tok(texto, add_special_tokens=False).input_ids
    m = np.ones(len(ids), bool)
    sm = difflib.SequenceMatcher(None, ids, novo, autojunk=False)
    ex = []
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal":
            m[i1:i2] = False
        elif len(ex) < 3:
            ex.append({"gerado": [tok.decode([t]) for t in ids[i1:i2]], "canonico": [tok.decode([t]) for t in novo[j1:j2]]})
    return m, ex, len(novo)


def blocos_nc(m):
    n = len(m) // K
    return m[:n * K].reshape(n, K).any(1)


def rep4_local(ids, b):
    """fração de 4-gramas na janela dos blocos b+1..b+4 que já ocorreram antes na sequência."""
    ini, fim = (b + 1) * K, (b + 5) * K
    if fim > len(ids):
        return None
    vistos = set()
    tot = rep = 0
    for p in range(len(ids) - 3):
        g = tuple(ids[p:p + 4])
        if ini <= p and p + 4 <= fim:
            tot += 1
            rep += g in vistos
        vistos.add(g)
    return rep / tot if tot else None


def analisar_textos(tok, itens, pular_primeiro=False):
    """itens: lista de dicts {grupo(prompt), ids}. Devolve por texto: n_blocos, n_nc, tem_nc_64, rep4 após nc/c."""
    out = []
    exs = []
    for it in itens:
        ids = list(it["ids"])
        m, ex, nnovo = nao_canonicos(tok, ids)
        b = blocos_nc(m)
        if pular_primeiro:
            b = b[1:]
        b64 = blocos_nc(m[:64])[(1 if pular_primeiro else 0):]
        r_nc, r_c = [], []
        bb = blocos_nc(m)
        for i in range(len(bb)):
            r = rep4_local(ids, i)
            if r is None:
                continue
            (r_nc if bb[i] else r_c).append(r)
        out.append({"grupo": it["grupo"], "n_blocos": int(len(b)), "n_nc": int(b.sum()), "tem_nc_64": bool(b64.any()),
                    "mesmo_comprimento": nnovo == len(ids), "rep4_apos_nc": float(np.mean(r_nc)) if r_nc else None,
                    "rep4_apos_c": float(np.mean(r_c)) if r_c else None})
        if ex and len(exs) < 12:
            exs.append({"grupo": it["grupo"], "exemplos": ex})
    return out, exs


def boot_grupo(vals_por_grupo, f, semente=0):
    rng = np.random.default_rng(semente)
    gs = list(vals_por_grupo)
    res = []
    for _ in range(NB):
        amostra = [vals_por_grupo[gs[i]] for i in rng.integers(0, len(gs), len(gs))]
        res.append(f(sum(amostra, [])))
    res = np.array([x for x in res if x is not None and np.isfinite(x)])
    return [float(np.percentile(res, 2.5)), float(np.percentile(res, 97.5))] if len(res) else None


def taxa(rs):
    nb = sum(r["n_blocos"] for r in rs)
    return 100 * sum(r["n_nc"] for r in rs) / nb if nb else float("nan")


def resumir(rs, nome):
    pg = defaultdict(list)
    for r in rs:
        pg[r["grupo"]].append(r)
    d = {"n_textos": len(rs), "n_blocos": sum(r["n_blocos"] for r in rs), "n_blocos_nc": sum(r["n_nc"] for r in rs),
         "nc_por_100_blocos": taxa(rs), "ic95_nc_por_100": boot_grupo(pg, taxa),
         "fracao_textos_com_nc_64": float(np.mean([r["tem_nc_64"] for r in rs])),
         "ic95_fracao_textos_nc_64": boot_grupo(pg, lambda x: float(np.mean([r["tem_nc_64"] for r in x]))),
         "fracao_mesmo_comprimento_retok": float(np.mean([r["mesmo_comprimento"] for r in rs]))}
    pares = [r for r in rs if r["rep4_apos_nc"] is not None and r["rep4_apos_c"] is not None]
    if pares:
        pgp = defaultdict(list)
        for r in pares:
            pgp[r["grupo"]].append(r)
        dif = lambda x: float(np.mean([r["rep4_apos_nc"] - r["rep4_apos_c"] for r in x])) if x else None
        d["rep4_apos_nc_menos_c"] = {"n_textos": len(pares), "media": dif(pares), "ic95": boot_grupo(pgp, dif),
                                    "rep4_apos_nc": float(np.mean([r["rep4_apos_nc"] for r in pares])),
                                    "rep4_apos_c": float(np.mean([r["rep4_apos_c"] for r in pares]))}
    print(f"{nome:28s} nc/100 {d['nc_por_100_blocos']:.2f} {d['ic95_nc_por_100']}  textos c/ nc(64) {d['fracao_textos_com_nc_64']:.2f}"
          f"  rep4 Δ {d.get('rep4_apos_nc_menos_c', {}).get('media')}", flush=True)
    return d


@torch.no_grad()
def reconstruir_humanos(tok, humanos):
    ae = carregar_autoencoder("autoencoder", device="cpu")
    out = []
    for h in humanos:
        ids = torch.tensor(h["ids"][: len(h["ids"]) // K * K]).reshape(1, -1)
        st = ae.encoder(input_ids=ids)
        st = st if isinstance(st, torch.Tensor) else st[0]
        st = st.reshape(-1, st.shape[-1])
        lat = ae.config.latent_size
        mu = st[:, :lat]
        pred = ae.decoder(latent_states=mu.unsqueeze(0)).argmax(-1).reshape(-1).tolist()
        out.append({"grupo": h["grupo"], "ids": pred, "acc_bloco": float((torch.tensor(pred).reshape(-1, K) == ids.reshape(-1, K)).all(1).float().mean())})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--saida", default=str(Path(__file__).resolve().parent / "resultado_n0.json"))
    ap.add_argument("--rapido", action="store_true")
    ap.add_argument("--com-limpeza", action="store_true", help="decode com clean_up_tokenization_spaces=True (artefato; só comparação)")
    a = ap.parse_args()
    global LIMPEZA
    LIMPEZA = a.com_limpeza
    tok = carregar_tokenizer("m")
    dpen, anc, the = (json.loads(f.read_text()) for f in (F_DPEN, F_ANC, F_THE))
    lim = 4 if a.rapido else None
    fontes = {
        "M_dpen_oficial": [{"grupo": g["prompt_id"], "ids": g["tokens"]} for g in dpen["geracoes"] if g["condicao"] == "oficial"][:lim],
        "M_ancora": [{"grupo": g["prompt_id"], "ids": g["tokens"]} for g in anc["geracoes"] if g["condicao"] == "calm_m"][:lim],
        "XL_ancora": [{"grupo": g["prompt_id"], "ids": g["tokens"]} for g in anc["geracoes"] if g["condicao"] == "calm_xl"][:lim],
        "M_thethe_oficial_64": [{"grupo": g["prompt_id"], "ids": g["tokens"]} for g in the["geracoes"] if g["condicao"] == "oficial"][:lim],
        "humano_ids_verdadeiros": [{"grupo": h["prompt_id"], "ids": h["tokens"]} for h in dpen["humanos"]][:lim],
    }
    res = {"meta": metadados("r3_B-tokenizacao-recanoniza estágio 1 (N0): ids não canônicos", id="r3_B-tokenizacao-recanoniza_n0"),
           "config": {"fontes": {"dpen": str(F_DPEN.relative_to(EXP)), "ancora": str(F_ANC.relative_to(EXP)), "thethe": str(F_THE.relative_to(EXP))},
                      "detector": "decode(ids) -> encode(add_special_tokens=False) -> difflib (autojunk=False); token fora de 'equal' = não canônico; bloco de 4 com ≥1",
                      "bootstrap": f"{NB} reamostras por prompt", "rapido": a.rapido, "clean_up_tokenization_spaces": LIMPEZA},
           "fontes": {}, "exemplos": {}}
    for nome, itens in fontes.items():
        rs, ex = analisar_textos(tok, itens)
        res["fontes"][nome] = resumir(rs, nome)
        res["exemplos"][nome] = ex
        if nome == "humano_ids_verdadeiros":
            rs2, _ = analisar_textos(tok, itens, pular_primeiro=True)
            res["fontes"]["humano_ids_verdadeiros_sem_1o_bloco"] = resumir(rs2, "humano (sem 1º bloco)")
        res["fontes"][nome]["_por_texto"] = rs
    rec = reconstruir_humanos(tok, fontes["humano_ids_verdadeiros"])
    rs, ex = analisar_textos(tok, rec)
    res["fontes"]["humano_reconstrucao_ae_mu"] = resumir(rs, "humano reconstr. AE μ")
    res["fontes"]["humano_reconstrucao_ae_mu"]["acc_bloco_reconstrucao"] = float(np.mean([r["acc_bloco"] for r in rec]))
    res["exemplos"]["humano_reconstrucao_ae_mu"] = ex
    # XL/M pareado por prompt (G-ancora)
    pm, px = defaultdict(list), defaultdict(list)
    for r in res["fontes"]["M_ancora"]["_por_texto"]:
        pm[r["grupo"]].append(r)
    for r in res["fontes"]["XL_ancora"]["_por_texto"]:
        px[r["grupo"]].append(r)
    gs = sorted(set(pm) & set(px))
    rng = np.random.default_rng(1)
    razs = []
    for _ in range(NB):
        s = [gs[i] for i in rng.integers(0, len(gs), len(gs))]
        tm, tx = taxa(sum([pm[g] for g in s], [])), taxa(sum([px[g] for g in s], []))
        if tm > 0:
            razs.append(tx / tm)
    tm, tx = taxa(sum([pm[g] for g in gs], [])), taxa(sum([px[g] for g in gs], []))
    res["razao_XL_sobre_M_ancora"] = {"pontual": tx / tm if tm > 0 else None,
                                      "ic95": [float(np.percentile(razs, 2.5)), float(np.percentile(razs, 97.5))] if razs else None}
    mp = res["fontes"]["M_dpen_oficial"]
    rep = mp.get("rep4_apos_nc_menos_c", {})
    res["previsoes"] = {
        "taxa_M_ge_2_por_100_ic_exclui_0": bool(mp["nc_por_100_blocos"] >= 2 and mp["ic95_nc_por_100"][0] > 0),
        "fracao_textos_nc_64_ge_30pc": bool(mp["fracao_textos_com_nc_64"] >= 0.30),
        "xl_sobre_m_le_0_75": (res["razao_XL_sobre_M_ancora"]["pontual"] or 99) <= 0.75,
        "rep4_apos_nc_maior_ic_exclui_0": bool(rep.get("ic95") and rep["ic95"][0] > 0),
        "falsifica_taxa_M_lt_0_5": bool(mp["nc_por_100_blocos"] < 0.5),
        "estagio2_liberado_ge_2_por_100": bool(mp["nc_por_100_blocos"] >= 2),
    }
    print("XL/M", res["razao_XL_sobre_M_ancora"], "\nprevisões", res["previsoes"])
    salvar_json(Path(a.saida), res)
    print("->", a.saida)


if __name__ == "__main__":
    main()
