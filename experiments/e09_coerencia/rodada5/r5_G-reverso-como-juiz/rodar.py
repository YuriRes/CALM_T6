"""r5_G-reverso-como-juiz — passo 0: dedup.py corrigido (NaN descartado, empate rep4 = 0,5, regra híbrida recalculada);
passo 1: a regra "menor NLL_dedup da Pythia-1b condicionada ao prompt" contra a híbrida, nos pares julgados R2–R4. Ver PLANO.md.

Uso (de experimentos/_laco): $PY rodada5/r5_G-reverso-como-juiz/rodar.py --saida X.json [--modelo EleutherAI/pythia-1b]
       [--controle gpt2-medium] [--dispositivo cuda|cpu] [--rapido] [--B 4000]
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

AQUI = Path(__file__).resolve().parent
LACO = AQUI.parents[1]
os.environ.setdefault("HF_HOME", str(AQUI.parents[3] / "_dados" / "hf"))
sys.path.insert(0, str(AQUI))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from confund import rep4  # noqa: E402

FONTES = {r: LACO / f"rodada{r[1]}/julgamento" for r in ("R2", "R3", "R4")}
ID_REGRESSAO = "r3je8cf9d9ea5"
TOL_REP = 0.05


def carregar_notas(caminho):
    d = json.load(open(caminho))
    if isinstance(d, dict) and "juizes" in d:
        d = d["juizes"]
    if isinstance(d, dict):
        d = [{"juiz": k, "julgamentos": v if isinstance(v, list) else v.get("julgamentos", [])} for k, v in d.items()]
    return [(str(j.get("juiz", i)), {x["id"]: x for x in j.get("julgamentos", []) if "id" in x}) for i, j in enumerate(d)]


def chave_prompt(g):
    p = str(g.get("prompt") or g.get("prompt_id"))
    return p if ":" in p else "p16:" + p


class Pontuador:
    """Igual ao dedup.py da R4 (contexto = prompt mostrado; NLL média dos tokens da continuação; dedup = 1ª ocorrência do 4-grama
    de ids do pontuador), com modelo, dispositivo e cache configuráveis."""

    def __init__(self, nome, dev, cache=None, dtype=None):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.nome = nome
        self.tok = AutoTokenizer.from_pretrained(nome)
        dtype = dtype or (torch.float16 if (dev == "cuda" and "pythia-1b" in nome) else torch.float32)
        self.m = AutoModelForCausalLM.from_pretrained(nome, torch_dtype=dtype).to(dev).eval()
        self.dev = dev
        self.dtype = str(dtype)
        self.cache = json.load(open(cache)) if cache and Path(cache).exists() else {}
        self.truncados = 0
        self.novos = 0

    @torch.no_grad()
    def __call__(self, prompt, texto):
        k = hashlib.sha256((prompt + "\x00" + texto).encode()).hexdigest()
        if k in self.cache:
            return self.cache[k]
        sep = "" if (not texto or texto[0] in ".,;:!?')]") else " "
        ctx = prompt + sep
        enc = self.tok(ctx + texto, return_offsets_mapping=True, return_tensors="pt", truncation=True, max_length=1024)
        ids, off = enc["input_ids"].to(self.dev), enc["offset_mapping"][0].tolist()
        if ids.shape[1] >= 1024:
            self.truncados += 1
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
        self.novos += 1
        return r


def pesos_prompt(grupos, B, semente=0):
    """Matriz (B, n) de pesos do bootstrap por prompt (cluster)."""
    rng = np.random.default_rng(semente)
    ug = np.unique(grupos)
    idx = {g: np.where(grupos == g)[0] for g in ug}
    W = np.zeros((B, len(grupos)))
    for b in range(B):
        for g, c in zip(*np.unique(rng.choice(ug, len(ug)), return_counts=True)):
            W[b, idx[g]] = c
    return W


def ic_media(W, v):
    reps = (W @ v) / W.sum(1)
    return [float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--saida", required=True)
    ap.add_argument("--modelo", default="EleutherAI/pythia-1b")
    ap.add_argument("--controle", default="gpt2-medium")
    ap.add_argument("--dispositivo", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--B", type=int, default=4000)
    ap.add_argument("--rapido", action="store_true", help="20 itens por rodada, B=200")
    args = ap.parse_args()
    if args.rapido:
        args.B = 200
    torch.set_num_threads(8)
    t0 = time.time()
    from calm_t6.registro import metadados, salvar_json
    # ------------------------------------------------------------ itens julgados
    itens, obs = {}, []
    for rod, p in FONTES.items():
        gab = json.load(open(p / "_chave/gabarito.json"))["gabarito"]
        textos = [json.loads(l) for l in open(p / "textos.jsonl", encoding="utf-8")]
        notas = carregar_notas(p / "notas_juizes.json")
        if rod == "R3":
            notas = [n for n in notas if len(n[1]) > 50]
        if args.rapido:
            textos = textos[:20]
        for x in textos:
            iid = x["id"]
            g = gab[iid]
            if g["conjunto"].endswith("CTRL-identico") or g["conjunto"].endswith("CTRL-identico-N"):
                continue
            itens[(rod, iid)] = {"rodada": rod, "id": iid, "conjunto": g["conjunto"], "tipo": g["tipo"], "prompt_k": chave_prompt(g),
                                 "prompt": x["prompt"], "A": x["texto_A"], "B": x["texto_B"]}
            for juiz, nj in notas:
                if iid in nj and nj[iid].get("escolha") in ("A", "B"):
                    obs.append({"rodada": rod, "juiz": f"{rod}:{juiz}", "id": iid, "y": 1.0 if nj[iid]["escolha"] == "A" else 0.0})
    print(f"{len(itens)} itens, {len(obs)} observações (juiz, par) ({time.time() - t0:.0f}s)", flush=True)
    # ------------------------------------------------------------ pontuação
    pont = {}
    cache_r4 = AQUI / "_cache_gpt2_r4.json"
    tempos = {}
    for rot, nome, cache in (("gpt2", "gpt2", cache_r4), ("ctl", args.controle, None), ("rev", args.modelo, None)):
        t1 = time.time()
        sc = Pontuador(nome, args.dispositivo if rot != "gpt2" else "cpu", cache)
        for k, it in itens.items():
            for lado in ("A", "B"):
                it[f"{rot}_{lado}"] = sc(it["prompt"], it[lado])
        pont[rot] = {"modelo": nome, "dtype": sc.dtype, "truncados": sc.truncados, "pontuados_agora": sc.novos,
                     "do_cache": len(itens) * 2 - sc.novos}
        tempos[rot] = time.time() - t1
        print(f"{rot} ({nome}): {tempos[rot]:.0f}s, novos {sc.novos}", flush=True)
        del sc
        if args.dispositivo == "cuda":
            torch.cuda.empty_cache()
    metr = {"gpt2_bruta": ("gpt2", "bruta"), "gpt2_dedup": ("gpt2", "dedup"), "ctl_bruta": ("ctl", "bruta"),
            "ctl_dedup": ("ctl", "dedup"), "rev_bruta": ("rev", "bruta"), "rev_dedup": ("rev", "dedup")}
    for it in itens.values():
        for m, (rot, campo) in metr.items():
            it[f"d_{m}"] = it[f"{rot}_A"][campo] - it[f"{rot}_B"][campo]
        it["d_rep4"] = rep4(it["A"]) - rep4(it["B"])
    # ------------------------------------------------------------ passo 0: regressão do NaN e reprodução da híbrida
    reg = None
    if ("R3", ID_REGRESSAO) in itens:
        it = itens[("R3", ID_REGRESSAO)]
        reg = {"id": ID_REGRESSAO, "len_A": len(it["A"]), "len_B": len(it["B"]),
               "valores": {m: (None if not np.isfinite(it[f"d_{m}"]) else it[f"d_{m}"]) for m in metr},
               "nao_finito": any(not np.isfinite(it[f"d_{m}"]) for m in metr)}
    finito = lambda it: all(np.isfinite(it[f"d_{m}"]) for m in metr) and np.isfinite(it["d_rep4"])
    descartados = sorted(k[1] for k, it in itens.items() if not finito(it))
    escolhe_A = {}

    def regras(it):
        dr = it["d_rep4"]
        r = {m: float(it[f"d_{m}"] < 0) for m in metr}
        r["rep4"] = 0.5 if dr == 0 else float(dr < 0)
        r["hibrida"] = float(dr < 0) if abs(dr) > TOL_REP else float(it["d_gpt2_bruta"] < 0)
        return r
    for k, it in itens.items():
        escolhe_A[k] = regras(it)
    nomes_regras = ["hibrida", "rev_dedup", "rev_bruta", "ctl_dedup", "ctl_bruta", "gpt2_dedup", "gpt2_bruta", "rep4"]

    def acerto(esc, y):
        return 0.5 if esc == 0.5 else float(esc == y)
    # híbrida BUGADA (NaN → lado B, como a R4) na unidade (juiz, par), todos os itens
    hb_bug = []
    for o in obs:
        it = itens[(o["rodada"], o["id"])]
        dr = it["d_rep4"]
        db = it["d_gpt2_bruta"]
        e = float(dr < 0) if abs(dr) > TOL_REP else float(db < 0)
        hb_bug.append(float(e == o["y"]))
    # ------------------------------------------------------------ unidades
    obs_ok = [o for o in obs if (o["rodada"], o["id"]) not in {(k[0], k[1]) for k, it in itens.items() if not finito(it)}]
    U_par = [{"k": (o["rodada"], o["id"]), "y": o["y"]} for o in obs_ok]
    por_item = defaultdict(list)
    for o in obs_ok:
        por_item[(o["rodada"], o["id"])].append(o["y"])
    U_item, divididos = [], 0
    for k, ys in por_item.items():
        m = float(np.mean(ys))
        if m == 0.5:
            divididos += 1
            continue
        U_item.append({"k": k, "y": float(m > 0.5)})

    def avaliar(U, filtro=lambda it: True):
        U = [u for u in U if filtro(itens[u["k"]])]
        if not U:
            return {"n": 0}
        gr = np.array([itens[u["k"]]["prompt_k"] for u in U])
        A = {r: np.array([acerto(escolhe_A[u["k"]][r], u["y"]) for u in U]) for r in nomes_regras}
        out = {"n": len(U), "n_prompts": int(len(np.unique(gr))), "nan_em_alguma_regra": bool(any(np.isnan(v).any() for v in A.values()))}
        W = pesos_prompt(gr, args.B)
        for r in nomes_regras:
            out[r] = {"conc": float(A[r].mean()), "ic95": ic_media(W, A[r])}
            if r != "hibrida":
                d = A[r] - A["hibrida"]
                out[r]["dif_vs_hibrida"] = {"ponto": float(d.mean()), "ic95": ic_media(W, d)}
        d = A["rev_dedup"] - A["rev_bruta"]
        out["rev_dedup_menos_rev_bruta"] = {"ponto": float(d.mean()), "ic95": ic_media(W, d)}
        d = A["rev_dedup"] - A["ctl_dedup"]
        out["rev_dedup_menos_ctl_dedup"] = {"ponto": float(d.mean()), "ic95": ic_media(W, d)}
        return out
    fora_xlt1 = lambda it: "XLT1" not in it["conjunto"]
    so_xlt1 = lambda it: "XLT1" in it["conjunto"]
    rep_igual = lambda it: abs(it["d_rep4"]) <= TOL_REP
    # (revisor G2) guarda de viés de família: conjuntos com texto gerado por Pythia são pontuados por um Pythia-1b
    sem_pythia = lambda it: not any(s in it["conjunto"] for s in ("H-P", "P-XL", "P-M", "P1puro"))
    res = {}
    for nome_u, U in (("item_maioria", U_item), ("juiz_par", U_par)):
        res[nome_u] = {"todos": avaliar(U), "fora_XLT1": avaliar(U, fora_xlt1), "so_XLT1": avaliar(U, so_xlt1),
                       "abs_drep4_le_0.05": avaliar(U, rep_igual), "sem_textos_pythia": avaliar(U, sem_pythia),
                       "por_rodada": {r: avaliar(U, lambda it, r=r: it["rodada"] == r) for r in ("R2", "R3", "R4")},
                       "por_rodada_fora_XLT1": {r: avaliar(U, lambda it, r=r: it["rodada"] == r and fora_xlt1(it)) for r in ("R2", "R3", "R4")}}
    por_conj = defaultdict(list)
    for u in U_item:
        por_conj[itens[u["k"]]["conjunto"].replace("CRU:", "")].append(u)
    res["por_conjunto_item"] = {c: {"n": len(v), **{r: float(np.mean([acerto(escolhe_A[u["k"]][r], u["y"]) for u in v]))
                                                   for r in ("hibrida", "rev_dedup", "gpt2_bruta", "ctl_dedup")}}
                                for c, v in sorted(por_conj.items())}
    P = res["item_maioria"]
    rd = P["todos"]["rev_dedup"]
    v = {"prev_rev_dedup_ge_hibrida_mais_0_03_ic_gt_0": bool(rd["dif_vs_hibrida"]["ponto"] >= 0.03 and rd["dif_vs_hibrida"]["ic95"][0] > 0),
         "prev_rev_dedup_fora_XLT1_ge_0_75": bool(P["fora_XLT1"].get("rev_dedup", {}).get("conc", 0) >= 0.75),
         "rev_dedup_le_hibrida_ic_contem_0": bool(rd["dif_vs_hibrida"]["ponto"] <= 0 or rd["dif_vs_hibrida"]["ic95"][0] <= 0 <= rd["dif_vs_hibrida"]["ic95"][1])}
    v["leitura"] = ("rev_dedup_vira_triagem_oficial" if v["prev_rev_dedup_ge_hibrida_mais_0_03_ic_gt_0"] and v["prev_rev_dedup_fora_XLT1_ge_0_75"]
                    else "hibrida_corrigida_fica_oficial; N3 exige juiz")
    hib_par = res["juiz_par"]["todos"]["hibrida"]["conc"]
    guardas = {"regressao_nan": reg, "descartados_nao_finitos": descartados,
               "nenhum_nan_no_recalculo": bool(not any(x["nan_em_alguma_regra"] for u in ("item_maioria", "juiz_par")
                                                       for x in [res[u]["todos"]] if x.get("n"))),
               "hibrida_bugada_juiz_par_todos": {"n": len(hb_bug), "conc": float(np.mean(hb_bug)) if hb_bug else None},
               "hibrida_corrigida_juiz_par": hib_par,
               "hibrida_reproduz_0_827_tol_0_005": bool(abs(hib_par - 0.827) <= 0.005),
               "itens_divididos_entre_juizes": divididos, "pontuadores": pont}
    salvar_json(Path(args.saida), {
        "meta": metadados("r5 G-reverso-como-juiz: dedup corrigido + Pythia-1b NLL_dedup como juiz", dispositivo=args.dispositivo,
                          segundos_total=time.time() - t0, segundos=tempos,
                          pico_memoria_gpu_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2) if args.dispositivo == "cuda" else None),
        "config": {**vars(args), "fontes": {r: str(p.relative_to(LACO)) for r, p in FONTES.items()},
                   "hibrida": f"|Δrep4|>{TOL_REP} → menos repetitivo; senão menor log-ppl bruta GPT-2 small",
                   "rep4": "empate vale 0,5", "nao_finitos": "descartados (mesmo conjunto em todas as regras)",
                   "unidade_principal": "item, rótulo = maioria dos juízes (divididos fora)", "ic": f"bootstrap por prompt ({args.B})",
                   "rev": "NLL média dos tokens da continuação (contexto = prompt mostrado); dedup = 1ª ocorrência do 4-grama de ids"},
        "guardas": guardas, "resultado": res, "veredito": v,
        "itens": [{k2: it[k2] for k2 in it if k2 not in ("prompt", "A", "B")} for it in itens.values()]})
    print(json.dumps({"veredito": v, "guardas": {k: guardas[k] for k in guardas if k != "pontuadores"},
                      "item_todos": {r: P["todos"][r] for r in ("hibrida", "rev_dedup", "rev_bruta", "ctl_dedup", "gpt2_bruta")},
                      "item_fora_XLT1": {r: P["fora_XLT1"].get(r, {}).get("conc") for r in ("hibrida", "rev_dedup", "ctl_dedup")}},
                     ensure_ascii=False, indent=1))
    print("salvo em", args.saida, f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
