"""r5_E-escala-por-estrato — etapa 3050: pontua M, L, XL e o bloco verdadeiro com Pythia-1b na MESMA execução e analisa.

Blocos do M e do XL: _spark/calm-fila/r4_C-vazamento-reverso_calm.json (r4); do L: --calm-l (Spark, r5, mesmo script/semente).
Pontuador, retokenização e léxico idênticos ao r4 (importados de pontuar.py, cópia do r4). Âncoras Pythia-410m/GPT-2m: JSON do r4.
Uso: $PY rodada5/r5_E-escala-por-estrato/pontuar_escala.py --calm-l ../_spark/calm-fila/r5_E-escala-por-estrato_calm.json --saida X.json [--rapido]
--rapido: 12 posições, e sem o JSON do L usa os blocos do M no lugar do L (só teste de encanamento).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import pontuar as P  # noqa: E402  (define HF_HOME como no r4)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from amostrador_lm import AmostradorLM  # noqa: E402
from posicoes_c import carregar_conferido  # noqa: E402
import analisar_escala as A  # noqa: E402

EXP = AQUI.parents[2]
CALM_R4 = EXP / "_spark/calm-fila/r4_C-vazamento-reverso_calm.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calm-l", required=True)
    ap.add_argument("--saida", required=True)
    ap.add_argument("--B", type=int, default=5000)
    ap.add_argument("--rapido", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    if args.rapido:
        args.B = 200
    from calm_t6.registro import metadados, salvar_json
    from calm_t6.upstream import carregar_tokenizer
    tl = carregar_tokenizer("m")
    itens, h_pos = carregar_conferido(tl)
    C4 = json.load(open(CALM_R4))
    assert C4["config"]["sha256_posicoes"] == h_pos
    blocos = {g: {(l["doc"], l["j"]): l["blocos"] for l in C4["resultado"][g]} for g in ("m", "xl")}
    pl = Path(args.calm_l)
    if pl.exists():
        CL = json.load(open(pl))
        assert CL["config"]["sha256_posicoes"] == h_pos, "hash das posições difere"
        assert CL["config"]["n"] == C4["config"]["n"]
        blocos["l"] = {(l["doc"], l["j"]): l["blocos"] for l in CL["resultado"]["l"]}
        meta_l = CL["meta"]
    elif args.rapido:
        blocos["l"] = blocos["m"]
        meta_l = {"aviso": "rapido sem JSON do L: L := M"}
    else:
        raise SystemExit(f"falta {pl} (rodar r5_E-escala-por-estrato_calm na Spark e bin/trazer.sh)")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    geradores = ["m", "l", "xl", "verdadeiro"]
    pos = []
    for it in itens:
        ids = it["ids"]
        dec = lambda k, ids=ids: tl.decode(ids[:k], skip_special_tokens=True, clean_up_tokenization_spaces=False)
        for j in it["posicoes"]:
            k = (it["doc"], j)
            if not all(k in blocos[g] for g in ("m", "l", "xl")):
                continue
            pos.append({"doc": it["doc"], "j": j, "ctx": dec(4 * j), "verdadeiro": [list(ids[4 * j:4 * j + 4])],
                        **{g: blocos[g][k] for g in ("m", "l", "xl")}})
    if args.rapido:
        pos = pos[:12]
    t1 = time.time()
    sc = AmostradorLM(P.PONTUADOR, dev)
    val = sc.validar_neox("The quick brown fox jumps over the lazy dog. It was", [257, 1077, 285, 13])
    esp = {g: [0, 0] for g in geradores}
    for p in pos:
        uniq = {}
        for g in geradores:
            p[f"{g}_txt"] = []
            for b in p[g]:
                esp[g][1] += 1
                t = None if any(x >= 128000 for x in b) else tl.decode(b, clean_up_tokenization_spaces=False)
                if t is not None and not t.strip():
                    t = None
                if t is None:
                    esp[g][0] += 1
                p[f"{g}_txt"].append(t)
                if t is not None:
                    uniq.setdefault(t, None)
        lista = list(uniq)
        lps, toks = P.pontuar_blocos(sc, p["ctx"], lista) if lista else ([], [])
        mp = dict(zip(lista, lps))
        nt = dict(zip(lista, [len(x) for x in toks]))
        for g in geradores:
            vs = [t for t in p[f"{g}_txt"] if t is not None]
            p[f"{g}_lp"] = [mp[t] for t in vs]
            p[f"{g}_ntok"] = float(np.mean([nt[t] for t in vs])) if vs else float("nan")
            p[f"{g}_distintos"] = len(set(vs))
    t_pont = time.time() - t1
    pico = round(torch.cuda.max_memory_allocated() / 1e9, 2) if dev == "cuda" else None
    del sc
    # léxico (igual ao r4)
    lex = set()
    try:
        lex |= {w.strip().lower() for w in open("/usr/share/dict/american-english", encoding="utf-8", errors="ignore")}
    except OSError:
        pass
    from calm_t6.paths import WIKITEXT_TESTE
    for l in WIKITEXT_TESTE.read_text(encoding="utf-8").splitlines():
        lex |= {w.lower() for w in P.PALAVRA.findall(json.loads(l)["text"])}
    for p in pos:
        for g in geradores:
            pal = [w for t in p[f"{g}_txt"] if t is not None for w in P.palavras_completas(p["ctx"], t)]
            p[f"{g}_oov"] = [sum(w.lower() not in lex for w in pal), len(pal)]
    # mediana por posição
    for p in pos:
        for g in geradores:
            mn = 1 if g == "verdadeiro" else P.MIN_VALIDAS
            p[f"med_{g}"] = float(np.median(p[f"{g}_lp"])) if len(p[f"{g}_lp"]) >= mn else float("nan")
    # base (estratos, pesos, âncoras do r4)
    linhas, info = A.carregar_base()
    idx = {(l["doc"], l["j"]): l for l in linhas}
    lin = [idx[(p["doc"], p["j"])] for p in pos]
    # guarda de reprodução M/XL contra o r4
    repro = {}
    for g in ("m", "xl", "verdadeiro"):
        d = np.array([p[f"med_{g}"] - (l["med"][g] if l["med"][g] is not None else np.nan) for p, l in zip(pos, lin)])
        d = d[np.isfinite(d)]
        repro[g] = {"mediana_abs": float(np.median(np.abs(d))), "max_abs": float(np.max(np.abs(d))), "n": int(len(d))}
    repro_ok = all(r["mediana_abs"] <= 0.05 and r["max_abs"] <= 0.5 for r in repro.values())
    med = {g: np.array([p[f"med_{g}"] for p in pos]) for g in ("m", "l", "xl", "verdadeiro")}
    for g in ("pythia410m", "gpt2medium"):
        med[g] = np.array([np.nan if l["med"][g] is None else l["med"][g] for l in lin])
    res = A.analisar(lin, med, ["xl", "l", "m"], args.B)
    # guardas por escala e estrato S1
    est = np.array([l["S1"] for l in lin], dtype=object)
    guard = {}
    for e in A.NOMES:
        m = est == e
        guard[e] = {g: {"oov_frac": float(sum(p[f"{g}_oov"][0] for p, mm in zip(pos, m) if mm) /
                                         max(sum(p[f"{g}_oov"][1] for p, mm in zip(pos, m) if mm), 1)),
                        "tokens_pythia_por_bloco": float(np.nanmean([p[f"{g}_ntok"] for p, mm in zip(pos, m) if mm])) if m.any() else None,
                        "blocos_distintos_medio": float(np.mean([p[f"{g}_distintos"] for p, mm in zip(pos, m) if mm])) if m.any() else None}
                    for g in ("m", "l", "xl")}
    # previsões (S1, IPW)
    r = res["S1_ipw"]
    I = r["interacao"]["(xl-m)_topo-aberta"]
    ab, tp = r["aberta"], r["topo"]
    v = {"P1_I_ge_5_ic_gt_0": bool(I["ponto"] >= 5 and I["ic95"][0] > 0),
         "P2_aberto_tudo_a_3_nats": bool(all(abs(ab[k]["ponto"]) <= 3 for k in ("xl-m", "l-m", "xl-l"))),
         "P3_topo_m_le_l_le_xl": bool(tp["l-m"]["ponto"] >= 0 and tp["xl-l"]["ponto"] >= 0),
         "P3_topo_l-m_ge_3_ic_gt_0": bool(tp["l-m"]["ponto"] >= 3 and tp["l-m"]["ic95"][0] > 0),
         "falsifica_ganho_aberto_ge_5_ic_gt_0": bool(any(ab[k]["ponto"] >= 5 and ab[k]["ic95"][0] > 0 for k in ("l-m", "xl-m"))),
         "guarda_reproducao_m_xl": bool(repro_ok)}
    v["promove"] = bool(v["P1_I_ge_5_ic_gt_0"] and v["P2_aberto_tudo_a_3_nats"] and repro_ok)
    por_posicao = [{"doc": p["doc"], "j": p["j"], "S0": l["S0"], "S1": l["S1"], "S2": l["S2"], "w_ipw": l["w"],
                    "p_ref_pythia1b": l["p_ref_pythia1b"],
                    **{f"med_{g}": (None if not np.isfinite(p[f"med_{g}"]) else p[f"med_{g}"]) for g in geradores},
                    **{f"n_{g}": len(p[f"{g}_lp"]) for g in geradores}, **{f"oov_{g}": p[f"{g}_oov"] for g in ("m", "l", "xl")},
                    "l_txt_exemplos": [t for t in p["l_txt"][:4]]} for p, l in zip(pos, lin)]
    salvar_json(Path(args.saida), {
        "meta": metadados("r5 E-escala-por-estrato: M/L/XL na mesma régua (Pythia-1b), interação estrato × escala",
                          dispositivo=dev, segundos_total=time.time() - t0, segundos_pontuacao=t_pont, pico_memoria_gpu_gb=pico,
                          meta_calm_l=meta_l),
        "config": {**vars(args), "sha256_posicoes": h_pos, "pontuador": P.PONTUADOR, "ctx_pontuador_tokens": P.CTX_PONT,
                   "min_validas": P.MIN_VALIDAS, "calm_m_xl": str(CALM_R4), "estratos": "S1 principal (p Pythia-1b do verdadeiro), S2, S0",
                   "pesos": "IPW pelo sorteio estratificado por c4 do XL", **info},
        "guardas": {"validacao_passo_neox_max_dlogit": val, "reproducao_r4": repro, "especiais_ou_vazios": esp, "por_estrato_S1": guard},
        "analise": res, "veredito": v, "por_posicao": por_posicao})
    print(json.dumps({"veredito": v, "I": I, "aberta": {k: ab[k] for k in ("xl-m", "l-m", "xl-l")},
                      "topo": {k: tp[k] for k in ("xl-m", "l-m", "xl-l")}, "repro": repro}, indent=1, ensure_ascii=False))
    print("salvo em", args.saida, f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
