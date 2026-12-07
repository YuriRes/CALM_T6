"""r5_D-busca-vs-pythia (b) — fração G da lacuna de NLL_dedup (Pythia-1b) fechada por cada regra do E8 (N0, CPU do Linux).

Textos: E8 M/L/XL (8 regras × 5 prompts × 2 sementes × 4 continuações), Pythia-410m T=1 (gerar_pythia.py, mesmas unidades) e
continuação humana (só os 3 prompts do WikiText). Normalização ÚNICA (só formato): limpar_artefatos do r4_G-juiz2-normalizado
(cópia em montar_lote_r4.py) no prompt e na continuação; por unidade (prompt, semente, continuação), todos os textos são
cortados no mesmo nº de palavras W = min(palavras dos textos válidos da unidade, 48); texto com < 12 palavras é descartado
(contado) e W é recalculado sem ele.
Pontuador: Pythia-1b fp32 (CPU). Entrada = <|endoftext|> + tokens(prompt) + tokens(" " + continuação).
NLL_dedup = média de −log p nos tokens da continuação cujo 4-grama de tokens Pythia (terminando no token) é a 1ª ocorrência na
continuação (os 3 primeiros tokens sempre contam). NLL_bruta = média em todos. Fração descartada pela dedup gravada por regra.
G(regra, modelo) = (L_T1 − L_regra) / (L_T1 − L_Pythia), L = média nas unidades de NLL_dedup; IC95%: bootstrap de unidades
(principal, 5000) e de prompts (cluster, 5000). Saturação: G(T=1/2 N=20000) − G(T=1/2 N=2000).
Uso: CALM_T6/.venv/bin/python pontuar_g.py [--rapido] [--threads 10]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

AQUI = Path(__file__).resolve().parent
EXP = AQUI.parents[2]
os.environ.setdefault("HF_HOME", str(EXP.parent / "_dados" / "hf"))
sys.path.insert(0, str(AQUI))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from montar_lote_r4 import limpar_artefatos  # noqa: E402
from calm_t6.paths import WIKITEXT_TESTE  # noqa: E402
from calm_t6.registro import metadados, salvar_json  # noqa: E402

E8 = {"m": EXP / "CALM_T6/results/e08_n_extremo/geracao_m.json", "l": EXP / "_spark/calm-fila/e8_l_fp32.json",
      "xl": EXP / "_spark/calm-fila/e8_xl_fp32.json"}
REGRAS = ["T=1", "T=1/2 N=200", "T=1/2 N=2000", "T=1/2 N=5000", "T=1/2 N=10000", "T=1/2 N=20000", "T=1/3 N=20000", "T=1/4 N=20000"]
PONT = "EleutherAI/pythia-1b"
WMAX, WMIN = 48, 12


def humano(prompt):
    """Continuação humana: o prompt do E8 é o início do documento com espaçamento de pontuação diferente; alinho ignorando
    espaços em branco e devolvo o resto do documento (formato WikiText cru; a normalização limpa depois)."""
    docs = [json.loads(l)["text"] for l in WIKITEXT_TESTE.read_text(encoding="utf-8").splitlines()]
    pc = "".join(prompt.split())
    for d in docs:
        if not "".join(d[:2 * len(prompt) + 50].split()).startswith(pc[:60]):
            continue
        k = i = 0
        while k < len(pc) and i < len(d):
            if d[i].isspace():
                i += 1
                continue
            if d[i] != pc[k]:
                break
            i += 1
            k += 1
        if k == len(pc):
            return d[i:]
    return None


@torch.no_grad()
def nll_tokens(m, tp, prompt, cont):
    ip = [tp.eos_token_id] + tp(prompt)["input_ids"]
    ic = tp(" " + cont)["input_ids"]
    ids = torch.tensor([ip + ic])
    lp = torch.log_softmax(m(input_ids=ids).logits[0, :-1].float(), -1)
    alvo = ids[0, 1:]
    nll = -lp.gather(1, alvo[:, None])[:, 0].numpy()[len(ip) - 1:]
    return nll, ic


@torch.no_grad()
def nll_lote(m, tp, prompt, conts, lote=14):
    """Mesmo cálculo de nll_tokens, em lote com padding à direita (máscara de atenção; posições reais idênticas)."""
    ip = [tp.eos_token_id] + tp(prompt)["input_ids"]
    out = []
    for i in range(0, len(conts), lote):
        ics = [tp(" " + c)["input_ids"] for c in conts[i:i + lote]]
        L = len(ip) + max(len(x) for x in ics)
        ids = torch.full((len(ics), L), tp.eos_token_id, dtype=torch.long)
        am = torch.zeros((len(ics), L), dtype=torch.long)
        for r, ic in enumerate(ics):
            ids[r, :len(ip) + len(ic)] = torch.tensor(ip + ic)
            am[r, :len(ip) + len(ic)] = 1
        lp = torch.log_softmax(m(input_ids=ids, attention_mask=am).logits[:, :-1].float(), -1)
        for r, ic in enumerate(ics):
            alvo = ids[r, 1:len(ip) + len(ic)]
            nll = -lp[r, :len(alvo)].gather(1, alvo[:, None])[:, 0].numpy()[len(ip) - 1:]
            out.append((nll, ic))
    return out


def dedup_mask(ic):
    vistos, mk = set(), []
    for i in range(len(ic)):
        if i < 3:
            mk.append(True)
            continue
        g = tuple(ic[i - 3:i + 1])
        mk.append(g not in vistos)
        vistos.add(g)
    return np.array(mk)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rapido", action="store_true")
    ap.add_argument("--threads", type=int, default=10)
    ap.add_argument("--pythia", default=str(AQUI / "geracoes_pythia_e8.json"))
    ap.add_argument("--saida", default=str(AQUI / "resultado_n0_G.json"))
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    t0 = time.time()
    # ---------------- textos por unidade
    U = {}       # (ip, s, c) -> {cond: texto}
    prompts = []
    for mod, f in E8.items():
        for g in json.loads(f.read_text())["geracoes"]:
            if g["prompt_efetivo"] not in prompts:
                prompts.append(g["prompt_efetivo"])
            ip = prompts.index(g["prompt_efetivo"])
            U.setdefault((ip, g["semente"], g["continuacao"]), {})[f"{mod}|{g['regra']}"] = g["texto"]
    py = json.loads(Path(a.pythia).read_text())
    for g in py["geracoes"]:
        ip = prompts.index(g["prompt_efetivo"])
        U[(ip, g["semente"], g["continuacao"])]["pythia410m_T1"] = g["texto"]
    hum = {ip: humano(p) for ip, p in enumerate(prompts)}
    origem = {}
    for g in json.loads(E8["xl"].read_text())["geracoes"]:
        origem[prompts.index(g["prompt_efetivo"])] = g["origem"]
    for (ip, s, c), d in U.items():
        if hum[ip] and origem[ip].startswith("WikiText"):
            d["humano"] = hum[ip]
    unidades = sorted(U)
    if a.rapido:
        unidades = unidades[:2]
    # ---------------- normalização e corte comum por unidade
    descartes, W_unid, txt = [], {}, {}
    for u in unidades:
        lim = {k: [w for w in limpar_artefatos(v).split(" ") if w] for k, v in U[u].items()}
        for k in [k for k, w in lim.items() if len(w) < WMIN]:
            descartes.append({"unidade": list(u), "cond": k, "palavras": len(lim[k])})
            del lim[k]
        W = min(WMAX, min(len(w) for w in lim.values()))
        W_unid[u] = W
        txt[u] = {k: " ".join(w[:W]) for k, w in lim.items()}
    # ---------------- pontuação
    tp = AutoTokenizer.from_pretrained(PONT)
    m = AutoModelForCausalLM.from_pretrained(PONT, torch_dtype=torch.float32).eval()
    P = {ip: limpar_artefatos(p) for ip, p in enumerate(prompts)}
    linhas = []
    n = 0
    for u in unidades:
        ks = list(txt[u])
        res_u = nll_lote(m, tp, P[u[0]], [txt[u][k] for k in ks])
        for k, (nll, ic) in zip(ks, res_u):
            mk = dedup_mask(ic)
            linhas.append({"unidade": list(u), "cond": k, "W": W_unid[u], "n_tok": int(len(ic)), "n_dedup": int(mk.sum()),
                           "nll_bruta": float(nll.mean()), "nll_dedup": float(nll[mk].mean()), "texto": txt[u][k]})
        n += 1
        print(f"[{time.time() - t0:5.0f}s] unidade {n}/{len(unidades)}", flush=True)
    # ---------------- G
    idx = {(tuple(l["unidade"]), l["cond"]): l for l in linhas}
    res = {}
    rng = np.random.default_rng(0)
    for mod in E8:
        us = [u for u in unidades if (u, f"{mod}|T=1") in idx and (u, "pythia410m_T1") in idx]
        L = lambda cond, sel: np.array([idx[(u, cond)]["nll_dedup"] for u in sel])
        bu = [rng.integers(0, len(us), len(us)) for _ in range(5000)]
        pids = sorted({u[0] for u in us})
        bp = []
        for _ in range(5000):
            esc = rng.choice(pids, len(pids))
            bp.append(np.concatenate([[i for i, u in enumerate(us) if u[0] == p] for p in esc]).astype(int))
        base, alvo = L(f"{mod}|T=1", us), L("pythia410m_T1", us)
        r = {"n_unidades": len(us), "L_T1": float(base.mean()), "L_pythia": float(alvo.mean()), "regras": {}}
        Gb = {}
        for rg in REGRAS[1:]:
            ok = [i for i, u in enumerate(us) if (u, f"{mod}|{rg}") in idx]
            x = np.full(len(us), np.nan)
            x[ok] = L(f"{mod}|{rg}", [us[i] for i in ok])

            def G(ix):
                ix = [i for i in ix if np.isfinite(x[i])]
                return (base[ix].mean() - x[ix].mean()) / (base[ix].mean() - alvo[ix].mean())
            gu = np.array([G(ix) for ix in bu])
            gp = np.array([G(ix) for ix in bp])
            Gb[rg] = gu
            dl = [idx[(u, f"{mod}|{rg}")] for u in us if (u, f"{mod}|{rg}") in idx]
            r["regras"][rg] = {"G": float(G(range(len(us)))), "ic95_unidades": [float(v) for v in np.percentile(gu, [2.5, 97.5])],
                               "ic95_prompts": [float(v) for v in np.nanpercentile(gp, [2.5, 97.5])],
                               "L_regra": float(np.nanmean(x)), "frac_tokens_descartados_dedup": float(1 - sum(d["n_dedup"] for d in dl) / sum(d["n_tok"] for d in dl)),
                               "nll_bruta_media": float(np.mean([d["nll_bruta"] for d in dl]))}
        melhor = max(r["regras"], key=lambda k: r["regras"][k]["G"])
        sat = Gb["T=1/2 N=20000"] - Gb["T=1/2 N=2000"]
        r["melhor_regra"] = melhor
        r["saturacao_G20k_menos_G2k"] = {"dif": float(r["regras"]["T=1/2 N=20000"]["G"] - r["regras"]["T=1/2 N=2000"]["G"]),
                                         "ic95_unidades": [float(v) for v in np.percentile(sat, [2.5, 97.5])]}
        for c in ("T=1", ):
            dl = [idx[(u, f"{mod}|{c}")] for u in us]
            r["frac_tokens_descartados_dedup_T1"] = float(1 - sum(d["n_dedup"] for d in dl) / sum(d["n_tok"] for d in dl))
        dl = [idx[(u, "pythia410m_T1")] for u in us]
        r["frac_tokens_descartados_dedup_pythia"] = float(1 - sum(d["n_dedup"] for d in dl) / sum(d["n_tok"] for d in dl))
        uh = [u for u in us if (u, "humano") in idx]
        if uh:
            r["ancora_humano_wikitext"] = {"n": len(uh), "L_humano": float(L("humano", uh).mean()),
                                           "L_T1_mesmas": float(L(f"{mod}|T=1", uh).mean()), "L_pythia_mesmas": float(L("pythia410m_T1", uh).mean())}
        res[mod] = r
    xl = res["xl"]
    mb = xl["regras"][xl["melhor_regra"]]
    prev = {"Pb_G_melhor_regra_XL_le_0_5": bool(mb["G"] <= 0.5), "Pb_IC_sup_lt_0_7": bool(mb["ic95_unidades"][1] < 0.7),
            "Pb_saturacao_ic_contem_0": bool(xl["saturacao_G20k_menos_G2k"]["ic95_unidades"][0] <= 0 <= xl["saturacao_G20k_menos_G2k"]["ic95_unidades"][1]),
            "slide_restrito_a_T1_se_G_ge_0_8": bool(mb["G"] >= 0.8)}
    salvar_json(Path(a.saida), {
        "meta": metadados("r5 D-busca-vs-pythia (b): fração G da lacuna NLL_dedup (Pythia-1b) T=1 → Pythia-T1 por regra do E8",
                          dispositivo="cpu", segundos_total=time.time() - t0, threads=a.threads, pontuador=PONT),
        "config": {"e8": {k: str(v) for k, v in E8.items()}, "pythia": a.pythia, "regras": REGRAS, "W_max": WMAX, "W_min": WMIN,
                   "normalizacao": "limpar_artefatos (r4_G-juiz2-normalizado) + corte comum por unidade", "rapido": a.rapido,
                   "dedup": "1ª ocorrência do 4-grama de tokens Pythia terminando no token; 3 primeiros sempre contam"},
        "descartes_curto": descartes, "W_por_unidade": {str(k): v for k, v in W_unid.items()},
        "resultados": res, "previsoes": prev, "por_texto": linhas})
    for mod, r in res.items():
        print(mod, "L_T1", round(r["L_T1"], 3), "L_py", round(r["L_pythia"], 3), "melhor", r["melhor_regra"],
              {k: (round(v["G"], 3), [round(x, 2) for x in v["ic95_unidades"]], round(v["frac_tokens_descartados_dedup"], 3)) for k, v in r["regras"].items()})
        print("   sat", r["saturacao_G20k_menos_G2k"], r.get("ancora_humano_wikitext"))
    print(prev, f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
