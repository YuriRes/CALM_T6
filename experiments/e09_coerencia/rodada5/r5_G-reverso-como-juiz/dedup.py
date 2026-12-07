"""r4_G-juiz2-normalizado (c): métrica GPT-2 "dedup" (só a 1ª ocorrência de cada 4-grama) × log-ppl bruta, contra o juiz. Ver PLANO.md.

N0 na CPU do Linux. Rótulos: R2 (2 juízes × 260), R3 (juiz 1 × 236) e, se --notas-r4 for dado, os juízes da R4 (lote/).
Unidade = (juiz, par) sem empate; exclui CTRL-identico. A métrica escolhe o lado de MENOR log-ppl.
Uso: CALM_T6/.venv/bin/python dedup.py [--notas-r4 caminho] [--rapido] [--saida X.json]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
E = AQUI.parents[2]
os.environ.setdefault("HF_HOME", str(E.parent / "_dados" / "hf"))
sys.path.insert(0, str(AQUI))
import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from confund import rep4  # noqa: E402
from calm_t6.registro import metadados, salvar_json  # noqa: E402

FONTES = {"R2": (E / "_laco/rodada2/julgamento", None), "R3": (E / "_laco/rodada3/julgamento", None)}
CACHE = AQUI / "_cache_gpt2.json"


def carregar_notas(caminho):
    d = json.load(open(caminho))
    if isinstance(d, dict) and "juizes" in d:
        d = d["juizes"]
    if isinstance(d, dict):
        d = [{"juiz": k, "julgamentos": v if isinstance(v, list) else v.get("julgamentos", [])} for k, v in d.items()]
    out = []
    for i, j in enumerate(d):
        out.append((str(j.get("juiz", i)), {x["id"]: x for x in j.get("julgamentos", []) if "id" in x}))
    return out


def chave_prompt(rodada, g):
    p = g.get("prompt") or g.get("prompt_id")
    p = str(p)
    if ":" not in p:
        p = "p16:" + p
    return p


class Pontuador:
    def __init__(self, nome="gpt2"):
        self.tok = AutoTokenizer.from_pretrained(nome)
        self.m = AutoModelForCausalLM.from_pretrained(nome, torch_dtype=torch.float32).eval()
        self.cache = json.load(open(CACHE)) if CACHE.exists() else {}

    @torch.no_grad()
    def __call__(self, prompt, texto):
        k = hashlib.sha256((prompt + "\x00" + texto).encode()).hexdigest()
        if k in self.cache:
            return self.cache[k]
        sep = "" if (not texto or texto[0] in ".,;:!?')]") else " "
        ctx = prompt + sep
        full = ctx + texto
        enc = self.tok(full, return_offsets_mapping=True, return_tensors="pt", truncation=True, max_length=1024)
        ids, off = enc["input_ids"], enc["offset_mapping"][0].tolist()
        logits = self.m(ids).logits[0, :-1].float()
        nll = torch.nn.functional.cross_entropy(logits, ids[0, 1:], reduction="none").tolist()
        alvo = [i for i in range(1, ids.shape[1]) if off[i][0] >= len(ctx) or off[i][1] > len(ctx)]
        tids = ids[0].tolist()
        vistos, keep = set(), []
        for i in alvo:
            g = tuple(tids[max(alvo[0], i - 3):i + 1])
            novo = len(g) < 4 or g not in vistos
            if len(g) == 4:
                vistos.add(g)
            keep.append(novo)
        v = [nll[i - 1] for i in alvo]
        r = {"bruta": float(np.mean(v)) if v else float("nan"),
             "dedup": float(np.mean([x for x, kk in zip(v, keep) if kk])) if any(keep) else float("nan"),
             "n_tokens": len(v), "n_dedup": int(sum(keep))}
        self.cache[k] = r
        return r

    def salvar(self):
        json.dump(self.cache, open(CACHE, "w"))


def logistica(X, y, l2=1e-2, it=50):
    w = np.zeros(X.shape[1])
    for _ in range(it):
        p = 1 / (1 + np.exp(-X @ w))
        g = X.T @ (p - y) + l2 * w
        H = (X * (p * (1 - p))[:, None]).T @ X + l2 * np.eye(len(w))
        w -= np.linalg.solve(H, g)
    return w


def cv_por_prompt(X, y, grupos):
    pred = np.zeros(len(y))
    for gname in np.unique(grupos):
        te = grupos == gname
        mu, sd = X[~te].mean(0), X[~te].std(0) + 1e-9
        Xtr = np.c_[np.ones((~te).sum()), (X[~te] - mu) / sd]
        Xte = np.c_[np.ones(te.sum()), (X[te] - mu) / sd]
        w = logistica(Xtr, y[~te])
        pred[te] = (Xte @ w) > 0
    return (pred == y).astype(float)


def boot_cluster(obs, grupos, f, n=4000, semente=0):
    rng = np.random.default_rng(semente)
    ug = np.unique(grupos)
    idx = {g: np.where(grupos == g)[0] for g in ug}
    vals = []
    for _ in range(n):
        s = rng.choice(ug, len(ug))
        ii = np.concatenate([idx[g] for g in s])
        vals.append(f(ii))
    return [float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--notas-r4", default=None)
    ap.add_argument("--lote-r4", default=str(AQUI / "lote"))
    ap.add_argument("--rapido", action="store_true")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--saida", default=None)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    t0 = time.time()
    fontes = {r: (p / "textos.jsonl", p / "_chave/gabarito.json", p / "notas_juizes.json") for r, (p, _) in FONTES.items()}
    if args.notas_r4:
        L = Path(args.lote_r4)
        fontes["R4"] = (L / "textos.jsonl", L / "_chave/gabarito.json", Path(args.notas_r4))
    pont = Pontuador()
    obs = []
    for rod, (ft, fg, fn) in fontes.items():
        gab = json.load(open(fg))["gabarito"]
        textos = {json.loads(l)["id"]: json.loads(l) for l in open(ft, encoding="utf-8")}
        notas = carregar_notas(fn)
        if rod == "R3":
            notas = [n for n in notas if len(n[1]) > 50]  # juiz 2 da R3 tem só 4 entradas: fora (não há concordância a medir)
        ids = list(textos)[:20] if args.rapido else list(textos)
        for iid in ids:
            g, x = gab[iid], textos[iid]
            if g["conjunto"].endswith("CTRL-identico") or g["conjunto"].endswith("CTRL-identico-N"):
                continue
            sa, sb = pont(x["prompt"], x["texto_A"]), pont(x["prompt"], x["texto_B"])
            for juiz, nj in notas:
                if iid not in nj or nj[iid].get("escolha") not in ("A", "B"):
                    continue
                obs.append({"rodada": rod, "juiz": f"{rod}:{juiz}", "id": iid, "conjunto": g["conjunto"], "tipo": g["tipo"],
                            "prompt": chave_prompt(rod, g), "y": 1.0 if nj[iid]["escolha"] == "A" else 0.0,
                            "d_bruta": sa["bruta"] - sb["bruta"], "d_dedup": sa["dedup"] - sb["dedup"],
                            "d_rep4": rep4(x["texto_A"]) - rep4(x["texto_B"]), "coerencia": nj[iid].get("coerencia")})
        pont.salvar()
        print(f"{rod}: {sum(o['rodada'] == rod for o in obs)} observações ({time.time() - t0:.0f}s)", flush=True)

    def resumo(sub, nome):
        if not sub:
            return {"n": 0}
        y = np.array([o["y"] for o in sub]); gr = np.array([o["prompt"] for o in sub])
        ab = (np.array([o["d_bruta"] for o in sub]) < 0).astype(float)
        ad = (np.array([o["d_dedup"] for o in sub]) < 0).astype(float)
        dr = np.array([o["d_rep4"] for o in sub])
        arep = np.where(dr == 0, 0.5, (dr < 0).astype(float))
        cb, cd, cr = (ab == y).astype(float), (ad == y).astype(float), (arep == y).astype(float)
        X = np.c_[[o["d_bruta"] for o in sub], [o["d_dedup"] for o in sub], dr]
        cc = cv_por_prompt(X, y, gr) if len(np.unique(gr)) >= 5 else np.full(len(y), np.nan)
        return {"conjunto": nome, "n": len(sub), "n_prompts": int(len(np.unique(gr))),
                "conc_bruta": float(cb.mean()), "conc_bruta_ic95": boot_cluster(cb, gr, lambda i: cb[i].mean()),
                "conc_dedup": float(cd.mean()), "conc_dedup_ic95": boot_cluster(cd, gr, lambda i: cd[i].mean()),
                "dif_dedup_menos_bruta": float(cd.mean() - cb.mean()),
                "dif_ic95": boot_cluster(cd, gr, lambda i: cd[i].mean() - cb[i].mean()),
                "conc_rep4": float(cr.mean()), "conc_rep4_ic95": boot_cluster(cr, gr, lambda i: cr[i].mean()),
                "conc_combinada_cv_prompt": float(np.nanmean(cc)),
                "conc_combinada_ic95": boot_cluster(cc, gr, lambda i: np.nanmean(cc[i])) if not np.isnan(cc).all() else None}
    nao_ident = obs
    exper = [o for o in obs if o["tipo"] == "experimental"]
    rep_igual = [o for o in obs if abs(o["d_rep4"]) <= 0.05]
    out = {"principal_todos_sem_identicos": resumo(nao_ident, "todos (sem CTRL-identico)"),
           "so_experimentais": resumo(exper, "experimentais"),
           "abs_delta_rep4_le_0.05": resumo(rep_igual, "|Δrep4|<=0,05"),
           "coerencia_le_1": resumo([o for o in obs if (o["coerencia"] or 0) <= 1], "coerência<=1"),
           "coerencia_ge_2": resumo([o for o in obs if (o["coerencia"] or 0) >= 2], "coerência>=2"),
           "por_rodada": {r: resumo([o for o in obs if o["rodada"] == r], r) for r in sorted({o["rodada"] for o in obs})},
           "por_conjunto": {}}
    grupos = defaultdict(list)
    for o in obs:
        grupos[o["conjunto"].replace("CRU:", "")].append(o)
    for c, v in sorted(grupos.items()):
        y = np.array([o["y"] for o in v])
        out["por_conjunto"][c] = {"n": len(v), "conc_bruta": float(((np.array([o["d_bruta"] for o in v]) < 0) == y).mean()),
                                  "conc_dedup": float(((np.array([o["d_dedup"] for o in v]) < 0) == y).mean())}
    p = out["principal_todos_sem_identicos"]
    out["veredito_previsao"] = {"dedup_ge_0.75": p["conc_dedup"] >= 0.75, "bruta_le_0.60": p["conc_bruta"] <= 0.60,
                                "dif_ic_exclui_0": p["dif_ic95"][0] > 0, "combinada_ge_0.80": p["conc_combinada_cv_prompt"] >= 0.80}
    saida = Path(args.saida) if args.saida else AQUI / ("_saida_teste/dedup_teste.json" if args.rapido else "resultado_dedup.json")
    saida.parent.mkdir(parents=True, exist_ok=True)
    salvar_json(saida, {"meta": metadados("r4_G-juiz2-normalizado (c): GPT-2 dedup × bruta contra o juiz",
                                          id="r4_G-juiz2-normalizado", pontuador="gpt2 (small)", segundos=time.time() - t0),
                        "config": {"fontes": {r: [str(Path(x).relative_to(E)) for x in v] for r, v in fontes.items()},
                                   "unidade": "(juiz, par) sem empate; exclui CTRL-identico; juiz 2 da R3 (4 entradas) fora",
                                   "bruta": "média NLL GPT-2 small dos tokens da continuação mostrada, contexto = prompt mostrado",
                                   "dedup": "idem, só tokens cujo 4-grama de ids GPT-2 (terminando no token, dentro da continuação) é 1ª ocorrência",
                                   "escolha_metrica": "lado de menor valor", "rep4_base": "menos repetitivo; Δrep4 = 0 vale 0,5",
                                   "combinada": "logística L2=1e-2 em [Δbruta, Δdedup, Δrep4] padronizados, CV deixando um prompt fora",
                                   "ic": "bootstrap por prompt (4000)"},
                        "resultado": out, "observacoes": obs})
    print(json.dumps({k: out[k] for k in ("principal_todos_sem_identicos", "so_experimentais", "abs_delta_rep4_le_0.05", "veredito_previsao")}, indent=1))


if __name__ == "__main__":
    main()
