"""bk_vazamento-cabeca-decoder-escala — etapa 3050: pontuação reversa Pythia-1b (fp16), em 4 partes de ≤ 35 min.

  --parte ref : NÃO depende da Spark. Pythia-410m (ctx ≤ 512) e GPT-2-medium (ctx ≤ 256): 64 continuações T = 1 de 8 tokens
                → 4 ids Llama (amostrador_lm.retokenizar), gerador cuda 4243 (como o r4_C), em TODAS as 847 posições do pool
                (o estrato só é conhecido depois do XL); Pythia-1b pontua essas amostras e o bloco verdadeiro.
  --parte m|l|xl : precisa do JSON da Spark (--calm). Posições = as 600 primeiras (ordem doc, j) com c4_n2000 do XL < 1e-3
                ("abertas", regra do r4_C) — se o XL faltar/estiver cortado, usa as do maior modelo disponível e registra.
                Pythia-1b pontua os braços a, b, b_r, b2, c, d, e, f, f_iso e o verdadeiro do modelo.
Pontuador = pontuar.pontuar_blocos do r4_C (prefixo compartilhado, passo NeoX validado contra o forward HF em cada parte),
contexto = últimos 256 tokens Pythia (com BOS). Por posição e braço: mediana de log p (mín. 8 válidos; 1 para a/verdadeiro),
lista de log p, nº de tokens Pythia, fração fora do léxico, especiais/vazios.
Uso: $PY pontuar_bk.py --parte ref --saida X.json [--rapido]
     $PY pontuar_bk.py --parte m --calm ../_spark/calm-fila/bk_vazamento-cabeca-decoder-escala.json --saida Y.json [--rapido]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

AQUI = Path(__file__).resolve().parent
os.environ.setdefault("HF_HOME", str(AQUI.parents[3] / "_dados" / "hf"))
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
sys.path.insert(0, str(AQUI))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from amostrador_lm import AmostradorLM, preparar_cauda, retokenizar  # noqa: E402
from pontuar import pontuar_blocos, palavras_completas  # noqa: E402
from posicoes_bk import carregar  # noqa: E402

LMS = {"pythia410m": ("EleutherAI/pythia-410m", 64, 512), "gpt2medium": ("gpt2-medium", 32, 256)}
PONTUADOR = "EleutherAI/pythia-1b"
BRACOS = ["a", "b", "b_r", "b2", "c", "d", "e", "f", "f_iso"]
N_ABERTAS, LIM_ABERTA, MIN_VALIDAS, ESP = 600, 1e-3, 8, 128000


def lexico():
    import re
    lex = set()
    try:
        lex |= {w.strip().lower() for w in open("/usr/share/dict/american-english", encoding="utf-8", errors="ignore")}
    except OSError:
        pass
    from calm_t6.paths import WIKITEXT_TESTE
    for l in WIKITEXT_TESTE.read_text(encoding="utf-8").splitlines():
        lex |= {w.lower() for w in re.findall(r"[A-Za-z]+", json.loads(l)["text"])}
    return lex


def abertas(C, n):
    """-> (lista de (doc, j) abertas na ordem, modelo usado para o estrato, info)."""
    res = C["resultado"]
    ref = "xl" if "xl" in res and not res["xl"]["cortado_timebox"] else max(res, key=lambda m: len(res[m]["por_posicao"]))
    lin = res[ref]["por_posicao"]
    ab = sorted([(l["doc"], l["j"]) for l in lin if l["c4_n2000"] < LIM_ABERTA])
    return ab[:n], ref, {"modelo_estrato": ref, "abertas_disponiveis": len(ab), "pool_com_estrato": len(lin),
                        "frac_abertas": len(ab) / max(len(lin), 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parte", required=True, choices=["ref", "m", "l", "xl"])
    ap.add_argument("--calm", default=None)
    ap.add_argument("--saida", required=True)
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--n-abertas", type=int, default=N_ABERTAS)
    ap.add_argument("--rapido", action="store_true", help="12 posições, N = 16")
    args = ap.parse_args()
    if args.rapido:
        args.n = 16
    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    from calm_t6.registro import metadados, salvar_json
    from calm_t6.upstream import carregar_tokenizer
    tl = carregar_tokenizer("m")
    itens, h_pos = carregar(tl, "vaz")
    info_sel, C = {}, None
    if args.parte != "ref":
        if not args.calm or not Path(args.calm).exists():
            raise SystemExit(f"falta o JSON da Spark: {args.calm} (rodar bk_vazamento-cabeca-decoder-escala e bin/trazer.sh)")
        C = json.load(open(args.calm))
        assert C["config"]["sha256_posicoes"] == h_pos, "hash das posições difere entre Spark e 3050"
        if args.parte not in C["resultado"]:
            raise SystemExit(f"modelo {args.parte} ausente no JSON da Spark")
        sel, _, info_sel = abertas(C, args.n_abertas if not args.rapido else 12)
        calm = {(l["doc"], l["j"]): l for l in C["resultado"][args.parte]["por_posicao"]}
        sel = [s for s in sel if s in calm]
        info_sel["pontuadas"] = len(sel)
        alvo = set(sel)
    pos = []
    for it in itens:
        ids = it["ids"]
        dec = lambda k, ids=ids: tl.decode(ids[:k], skip_special_tokens=True, clean_up_tokenization_spaces=False)
        for j in it["posicoes"]:
            if args.parte != "ref" and (it["doc"], j) not in alvo:
                continue
            cauda, ids_cauda = preparar_cauda(tl, ids[:4 * j], dec)
            p = {"doc": it["doc"], "fonte": it["fonte"], "j": j, "ctx": dec(4 * j), "cauda": cauda, "ids_cauda": ids_cauda,
                 "verdadeiro": [list(ids[4 * j:4 * j + 4])]}
            if args.parte != "ref":
                l = calm[(it["doc"], j)]
                for b in BRACOS:
                    p[b] = l["blocos"][b]
                p["reproj"] = l["reproj"]
            pos.append(p)
    if args.rapido and args.parte == "ref":
        pos = pos[:12]
    print(f"parte {args.parte}: {len(pos)} posições ({time.time() - t0:.0f}s)", flush=True)
    tempos = {}
    if args.parte == "ref":
        geradores = list(LMS) + ["verdadeiro"]
        for nome in LMS:
            t1 = time.time()
            hf, pedaco, ctx_max = LMS[nome]
            lm = AmostradorLM(hf, dev)
            g = torch.Generator(device=dev).manual_seed(4243)
            for p in pos:
                if p["cauda"] is None:
                    p[nome], p[f"{nome}_invalidas"] = [], args.n
                    continue
                conts = lm.amostrar(p["ctx"], args.n, 8, ctx_max, pedaco, g)[None]
                bl = retokenizar(tl, p["cauda"], p["ids_cauda"], conts)
                p[nome] = [list(b) for b in bl if b is not None]
                p[f"{nome}_invalidas"] = sum(b is None for b in bl)
            del lm
            torch.cuda.empty_cache() if dev == "cuda" else None
            tempos[nome] = time.time() - t1
            print(f"{nome}: {tempos[nome]:.0f}s", flush=True)
    else:
        geradores = BRACOS + ["verdadeiro"]
    t1 = time.time()
    sc = AmostradorLM(PONTUADOR, dev)
    val = sc.validar_neox("The quick brown fox jumps over the lazy dog. It was", [257, 1077, 285, 13])
    lex = lexico()
    esp = {g: 0 for g in geradores}
    tot = {g: 0 for g in geradores}
    linhas = []
    for k, p in enumerate(pos):
        txt, unicos = {}, {}
        for gname in geradores:
            txt[gname] = []
            for b in p[gname]:
                b = [int(x) for x in b]
                tot[gname] += 1
                s = None if any(x >= ESP for x in b) else tl.decode(b, clean_up_tokenization_spaces=False)
                if s is None or not s.strip():
                    esp[gname] += 1
                    txt[gname].append(None)
                    continue
                txt[gname].append(s)
                unicos.setdefault(s, None)
        lista = list(unicos)
        lps, toks = pontuar_blocos(sc, p["ctx"], lista) if lista else ([], [])
        mapa = {s: (lp, len(t)) for s, lp, t in zip(lista, lps, toks)}
        lin = {"doc": p["doc"], "fonte": p["fonte"], "j": p["j"], "med": {}, "lp": {}, "ntok_medio": {}, "oov": {}, "pal": {}}
        for gname in geradores:
            lp = [mapa[s][0] if s is not None else None for s in txt[gname]]
            ok = [x for x in lp if x is not None]
            minimo = 1 if gname in ("a", "verdadeiro") else MIN_VALIDAS
            lin["med"][gname] = float(np.median(ok)) if len(ok) >= minimo else None
            lin["lp"][gname] = [None if x is None else round(float(x), 4) for x in lp]
            nt = [mapa[s][1] for s in txt[gname] if s is not None]
            lin["ntok_medio"][gname] = float(np.mean(nt)) if nt else None
            pal = [w for s in txt[gname] if s is not None for w in palavras_completas(p["ctx"], s)]
            lin["pal"][gname] = len(pal)
            lin["oov"][gname] = sum(w.lower() not in lex for w in pal)
        if args.parte == "ref":
            for nome in LMS:
                lin[f"{nome}_invalidas"] = p[f"{nome}_invalidas"]
        else:
            lc = np.array([np.nan if x is None else x for x in lin["lp"]["c"]], float)
            r = np.array(p["reproj"], float)
            okm = np.isfinite(lc)
            if okm.sum() >= 8:
                ra, rb = np.argsort(np.argsort(r[okm])), np.argsort(np.argsort(lc[okm]))
                lin["rho_reproj"] = float(np.corrcoef(ra, rb)[0, 1])
            else:
                lin["rho_reproj"] = None
        linhas.append(lin)
        if k % 100 == 0:
            print(f"  {k + 1}/{len(pos)} ({time.time() - t0:.0f}s)", flush=True)
    tempos["pontuacao"] = time.time() - t1
    resumo = {g: {"mediana_das_medianas": float(np.nanmedian([np.nan if l["med"][g] is None else l["med"][g] for l in linhas])) if linhas else None,
                  "frac_especiais_ou_vazios": esp[g] / max(tot[g], 1),
                  "frac_oov": sum(l["oov"][g] for l in linhas) / max(sum(l["pal"][g] for l in linhas), 1)} for g in geradores}
    print(json.dumps({"resumo": resumo, "val_neox": val, "sel": info_sel}, indent=1, default=str), flush=True)
    salvar_json(Path(args.saida), {
        "meta": metadados(f"bk_vazamento-cabeca-decoder-escala: pontuação Pythia-1b (parte {args.parte})",
                          id=f"bk_vazamento-cabeca-decoder-escala_{args.parte}", dispositivo=dev,
                          segundos_total=time.time() - t0, tempos_s=tempos,
                          pico_memoria_gpu_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2) if dev == "cuda" else None),
        "config": {**vars(args), "sha256_posicoes": h_pos, "pontuador": PONTUADOR, "lms": LMS if args.parte == "ref" else None,
                   "selecao": info_sel, "regra_aberta": f"c4_n2000 do XL < {LIM_ABERTA} (r4_C); as {args.n_abertas} primeiras (doc, j)",
                   "min_validas": MIN_VALIDAS},
        "validacao_passo_neox": val, "resumo": resumo, "por_posicao": linhas})
    print("salvo em", args.saida, f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
