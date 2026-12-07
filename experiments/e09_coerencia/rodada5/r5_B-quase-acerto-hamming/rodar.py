"""r5_B-quase-acerto-hamming (N0, CPU): excesso de amostras a Hamming 1 do bloco verdadeiro sobre o produto das marginais.

Ver PLANO.md. Uso: python rodar.py --saida X.json [--rapido]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
EXP = AQUI.parents[2]
sys.path.insert(0, str(AQUI))
from posicoes_c import carregar_conferido  # noqa: E402  (cópia do r4_C-vazamento-reverso)

from calm_t6.registro import metadados, salvar_json  # noqa: E402
from calm_t6.upstream import carregar_tokenizer  # noqa: E402

FILA = EXP / "_spark" / "calm-fila"
CALM = FILA / "r4_C-vazamento-reverso_calm.json"
REF = {"xl": FILA / "r3_E-escala-cabeca-XL.json", "m": FILA / "r3_C-calibracao-orcamento-M.json"}
PALAVRA = re.compile(r"[A-Za-z]+")
ESTRATOS = ("aberta", "intermediaria", "topo")


def palavras_completas(ctx_texto, txt):
    ws = [(m.start(), m.end(), m.group()) for m in PALAVRA.finditer(txt)]
    if ws and ws[0][0] == 0 and ctx_texto and ctx_texto[-1].isalpha():
        ws = ws[1:]
    if ws and ws[-1][1] == len(txt):
        ws = ws[:-1]
    return [w for _, _, w in ws]


def dist_ind(a):
    """a (4,) probabilidades de acerto -> P(H=h) h=0..4 sob independência."""
    p = np.zeros(5); p[0] = 1.0
    for ak in a:
        q = np.zeros(5)
        q[:5] += p * ak
        q[1:] += p[:4] * (1 - ak)
        p = q
    return p


def estat(T, y):
    """T (n,4) amostras, y (4,) verdadeiro -> dict de estatísticas por posição."""
    ok = T == y[None]
    a = ok.mean(0)
    H = 4 - ok.sum(1)
    pobs = np.bincount(H, minlength=5) / len(H)
    pind = dist_ind(a)
    k_err = np.zeros(4)
    for row in ok[H == 1]:
        k_err[np.where(~row)[0][0]] += 1
    k_esp = np.array([(1 - a[k]) * np.prod(np.delete(a, k)) for k in range(4)])
    return {"a": a, "pobs": pobs, "pind": pind, "k_err": k_err, "k_esp": k_esp, "n": len(H)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--saida", required=True)
    ap.add_argument("--rapido", action="store_true")
    ap.add_argument("--B", type=int, default=5000)
    ap.add_argument("--perms", type=int, default=50)
    args = ap.parse_args()
    if args.rapido:
        args.B, args.perms = 200, 5
    t0 = time.time()
    C = json.load(open(CALM))
    tl = carregar_tokenizer("m")
    itens, h_pos = carregar_conferido(tl)
    assert C["config"]["sha256_posicoes"] == h_pos, "sha256 das posições difere do JSON da Spark"
    lex = {w.strip().lower() for w in open("/usr/share/dict/american-english", encoding="utf-8", errors="ignore")}
    from calm_t6.paths import WIKITEXT_TESTE
    for l in WIKITEXT_TESTE.read_text(encoding="utf-8").splitlines():
        lex |= {w.lower() for w in PALAVRA.findall(json.loads(l)["text"])}
    pos = []
    for it in itens:
        ids = it["ids"]
        for j, est in zip(it["posicoes"], it["estratos"]):
            y = list(ids[4 * j:4 * j + 4])
            ctx = tl.decode(ids[:4 * j], skip_special_tokens=True, clean_up_tokenization_spaces=False)
            txt = tl.decode(y, clean_up_tokenization_spaces=False)
            oov = any(w.lower() not in lex for w in palavras_completas(ctx, txt))
            pos.append({"doc": it["doc"], "j": j, "estrato": est, "y": np.array(y),
                        "descarta": bool(oov or any(t >= 128000 for t in y)), "oov_verdadeiro": bool(oov)})
    if args.rapido:
        pos = pos[:120]
    modelos = list(C["resultado"])
    amostras = {g: {(l["doc"], l["j"]): np.array(l["blocos"]) for l in C["resultado"][g]} for g in modelos}
    # guarda: acc_tok contra o r3 (N=2000)
    guarda, esp = {}, {}
    for g in modelos:
        ref = {(p["doc"], p["j"]): p for p in json.load(open(REF[g]))["por_posicao"]}
        a64, a2k, igual = [], [], []
        for p in pos:
            r = ref[(p["doc"], p["j"])]
            T = amostras[g][(p["doc"], p["j"])]
            a64.append(float((T == p["y"][None]).mean()))
            a2k.append(float(r["acc_tok"]))
            igual.append(list(r["bloco_verdadeiro"]) == p["y"].tolist())
        a64, a2k = np.array(a64), np.array(a2k)
        guarda[g] = {"ref": REF[g].name, "pearson": float(np.corrcoef(a64, a2k)[0, 1]),
                     "media_dif_64_menos_2000": float((a64 - a2k).mean()), "media_abs_dif": float(np.abs(a64 - a2k).mean()),
                     "bloco_verdadeiro_igual_frac": float(np.mean(igual))}
        guarda[g]["ok"] = bool(guarda[g]["pearson"] >= 0.9 and abs(guarda[g]["media_dif_64_menos_2000"]) <= 0.01
                               and guarda[g]["bloco_verdadeiro_igual_frac"] == 1.0)
        tot = sum(len(amostras[g][(p["doc"], p["j"])]) for p in pos)
        ne = sum(int((amostras[g][(p["doc"], p["j"])] >= 128000).any(1).sum()) for p in pos)
        esp[g] = {"amostras_com_especial": ne, "total": tot, "frac": ne / tot}
    print("guardas", json.dumps(guarda), flush=True)
    # estatísticas por posição
    S = {g: [] for g in modelos}
    Sperm = {g: [] for g in modelos}
    prng = np.random.default_rng(1)
    for p in pos:
        for g in modelos:
            T = amostras[g][(p["doc"], p["j"])]
            T = T[~(T >= 128000).any(1)]
            S[g].append(estat(T, p["y"]))
            pe = []
            for _ in range(args.perms):
                Tp = np.stack([T[prng.permutation(len(T)), k] for k in range(4)], 1)
                s = estat(Tp, p["y"]); pe.append((s["pobs"][1], s["pind"][1]))
            Sperm[g].append(np.mean(pe, 0))
    docs = np.array([p["doc"] for p in pos])
    est = np.array([p["estrato"] for p in pos])
    desc = np.array([p["descarta"] for p in pos])
    ud = np.unique(docs)
    idx = {d: np.where(docs == d)[0] for d in ud}
    brng = np.random.default_rng(0)
    pesos = []
    for _ in range(args.B):
        w = np.zeros(len(pos))
        for d, c in zip(*np.unique(brng.choice(ud, len(ud)), return_counts=True)):
            w[idx[d]] = c
        pesos.append(w)
    pesos = np.array(pesos)

    def boot(f):
        reps = np.array([f(w) for w in pesos], float)
        reps = reps[np.isfinite(reps)]
        pt = f(np.ones(len(pos)))
        return {"ponto": float(pt), "ic95": [float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5))] if len(reps) else None}

    res = {}
    for g in modelos:
        po1 = np.array([s["pobs"][1] for s in S[g]]); pi1 = np.array([s["pind"][1] for s in S[g]])
        pobs = np.array([s["pobs"] for s in S[g]]); pind = np.array([s["pind"] for s in S[g]])
        kerr = np.array([s["k_err"] for s in S[g]]); kesp = np.array([s["k_esp"] for s in S[g]])
        pp = np.array(Sperm[g])
        res[g] = {}
        for filtro in ("com_descarte", "sem_descarte"):
            for e in ESTRATOS + ("todas",):
                m = (est == e) if e != "todas" else np.ones(len(pos), bool)
                if filtro == "com_descarte":
                    m = m & ~desc
                mf = m.astype(float)
                E1 = lambda w, mf=mf: (w * mf * po1).sum() / (w * mf * pi1).sum() if (w * mf * pi1).sum() > 0 else np.nan
                ke = (kerr * mf[:, None]).sum(0)
                kx = (kesp * mf[:, None]).sum(0)
                r = {"n_posicoes": int(m.sum()), "E1": boot(E1),
                     "soma_Pobs_H1": float((mf * po1).sum()), "soma_Pind_H1": float((mf * pi1).sum()),
                     "P_obs_H": (pobs[m].mean(0)).tolist() if m.any() else None,
                     "P_ind_H": (pind[m].mean(0)).tolist() if m.any() else None,
                     "P_obs_H_ge3": float(pobs[m][:, 3:].sum(1).mean()) if m.any() else None,
                     "casos_H1": int(ke.sum()), "frac_erro_k_em_H1": (ke / max(ke.sum(), 1)).tolist(),
                     "frac_esperada_k_independencia": (kx / max(kx.sum(), 1e-12)).tolist(),
                     "frac_erro_k4_em_H1": float(ke[3] / max(ke.sum(), 1)),
                     "E1_permutacao": float((mf * pp[:, 0]).sum() / max((mf * pp[:, 1]).sum(), 1e-12)),
                     "acc_tok_k_media": np.mean([s["a"] for s, mm in zip(S[g], m) if mm], 0).tolist() if m.any() else None}
                res[g][f"{filtro}/{e}"] = r
    # pareado XL − M
    par = {}
    if "m" in modelos and "xl" in modelos:
        po = {g: np.array([s["pobs"][1] for s in S[g]]) for g in modelos}
        pi = {g: np.array([s["pind"][1] for s in S[g]]) for g in modelos}
        for e in ESTRATOS:
            mf = ((est == e) & ~desc).astype(float)
            def f(w, mf=mf):
                a = (w * mf * pi["xl"]).sum(); b = (w * mf * pi["m"]).sum()
                if a <= 0 or b <= 0:
                    return np.nan
                return (w * mf * po["xl"]).sum() / a - (w * mf * po["m"]).sum() / b
            par[e] = boot(f)
    # veredito registrado
    def ok_disp(g, e):
        r = res[g][f"com_descarte/{e}"]
        return bool(r["E1"]["ponto"] >= 1.5 and r["E1"]["ic95"] and r["E1"]["ic95"][0] > 1)
    v = {}
    for g in modelos:
        rt, ri, ra = (res[g][f"com_descarte/{e}"] for e in ("topo", "intermediaria", "aberta"))
        k4 = (rt["casos_H1"] * rt["frac_erro_k4_em_H1"] + ri["casos_H1"] * ri["frac_erro_k4_em_H1"]) / max(rt["casos_H1"] + ri["casos_H1"], 1)
        disp = ok_disp(g, "topo") and ok_disp(g, "intermediaria") and k4 >= 0.4
        salada = bool(ra["E1"]["ponto"] is not None and 0.8 <= ra["E1"]["ponto"] <= 1.2 and ra["P_obs_H_ge3"] >= 0.8)
        v[g] = {"dispersao_decoder": disp, "salada": salada, "frac_k4_H1_topo_intermediaria": float(k4),
                "veredito": "dispersao_decoder" if disp and not salada else "salada" if salada and not disp
                else "ambos" if disp and salada else "intermediario"}
    v["promove_mecanismo"] = bool(all(sum(ok_disp(g, e) for e in ESTRATOS) >= 2 for g in modelos))
    print(json.dumps(v, ensure_ascii=False), flush=True)
    for g in modelos:
        for e in ESTRATOS:
            r = res[g][f"com_descarte/{e}"]
            print(g, e, "E1", r["E1"], "P(H)", np.round(r["P_obs_H"], 3).tolist(), "ind", np.round(r["P_ind_H"], 3).tolist(),
                  "k_err", np.round(r["frac_erro_k_em_H1"], 2).tolist(), "perm", round(r["E1_permutacao"], 3), flush=True)
    salvar_json(Path(args.saida), {
        "meta": metadados("r5 B-quase-acerto-hamming: excesso de Hamming 1 sobre o produto das marginais (CALM-M/XL, 500 posições)",
                          dispositivo="cpu", segundos_total=time.time() - t0),
        "config": {**vars(args), "fonte_amostras": str(CALM.relative_to(EXP)), "sha256_posicoes": h_pos,
                   "E1": "razão de somas Σ P_obs(H=1) / Σ P_ind(H=1) por estrato", "semente_bootstrap": 0, "semente_perm": 1},
        "guardas": {"acc_tok_vs_r3": guarda, "amostras_com_especial_descartadas": esp,
                    "posicoes_descartadas_oov_ou_especial": int(desc.sum()), "frac_posicoes_descartadas": float(desc.mean()),
                    "descartadas_por_estrato": {e: int((desc & (est == e)).sum()) for e in ESTRATOS}},
        "resultado": res, "pareado_E1_xl_menos_m": par, "veredito": v,
        "por_posicao": [{"doc": p["doc"], "j": p["j"], "estrato": p["estrato"], "descarta": p["descarta"],
                         **{f"{g}_pobs": np.round(S[g][i]["pobs"], 4).tolist() for g in modelos},
                         **{f"{g}_a": np.round(S[g][i]["a"], 4).tolist() for g in modelos}} for i, p in enumerate(pos)]})
    print("salvo em", args.saida, f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
