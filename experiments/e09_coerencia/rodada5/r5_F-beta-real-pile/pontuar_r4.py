"""r4_C-vazamento-reverso — etapa 3050: amostras Pythia-410m/GPT-2-medium, pontuação reversa Pythia-1b e análise.

1. Lê as amostras do CALM (M, XL) da Spark (--calm) e confere o hash das posições.
2. Pythia-410m (ctx ≤ 512) e GPT-2-medium (ctx ≤ 256): 64 continuações T = 1 de 8 tokens → 4 ids Llama (amostrador_lm da R3).
3. Pythia-1b (fp16) pontua todo bloco: log p(tokens Pythia do texto do bloco | tokens Pythia do contexto, últimos 256 com BOS),
   com prefixo compartilhado (_passo_neox do amostrador_lm, validado de novo aqui contra o forward HF).
4. Análise registrada no PLANO: mediana por posição e gerador; diferenças pareadas XL − Pythia, XL − GPT-2m, M − XL por estrato,
   bootstrap por documento; fração fora do léxico; blocos especiais/vazios à parte.
Uso: $PY rodada4/r4_C-vazamento-reverso/pontuar.py --calm ../_spark/calm-fila/r4_C-vazamento-reverso_calm.json --saida X.json [--rapido]
"""
from __future__ import annotations

import argparse
import json
import os
import re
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
from posicoes_c import carregar_conferido  # noqa: E402

LMS = {"pythia410m": ("EleutherAI/pythia-410m", 64, 512), "gpt2medium": ("gpt2-medium", 32, 256)}
PONTUADOR = "EleutherAI/pythia-1b"
CTX_PONT = 256
MIN_VALIDAS = 8
PALAVRA = re.compile(r"[A-Za-z]+")


@torch.no_grad()
def pontuar_blocos(sc, ctx_texto, blocos_txt, pedaco=128):
    """-> lista de log p (nats) de cada texto de bloco dado o contexto, sob o LM `sc` (AmostradorLM GPT-NeoX)."""
    ids = ([sc.bos] + sc.tok(ctx_texto)["input_ids"])[-CTX_PONT:]
    out = sc.modelo(input_ids=torch.tensor([ids], device=sc.dev), use_cache=True)
    pkv = out.past_key_values
    if hasattr(pkv, "to_legacy_cache"):
        pkv = pkv.to_legacy_cache()
    pref = [(k[0].float(), v[0].float()) for k, v in pkv]
    ult = out.logits[0, -1].float()
    del out, pkv
    toks = [sc.tok(t, add_special_tokens=False)["input_ids"] for t in blocos_txt]
    res = [0.0] * len(toks)
    for i in range(0, len(toks), pedaco):
        parte = toks[i:i + pedaco]
        c = len(parte)
        Lm = max(len(t) for t in parte)
        tt = torch.zeros((c, Lm), dtype=torch.long, device=sc.dev)
        mk = torch.zeros((c, Lm), device=sc.dev)
        for r, t in enumerate(parte):
            tt[r, :len(t)] = torch.tensor(t, device=sc.dev)
            mk[r, :len(t)] = 1
        logits = ult.expand(c, -1)
        novos = [([], []) for _ in sc.modelo.gpt_neox.layers]
        lp = torch.zeros(c, device=sc.dev)
        for s in range(Lm):
            lp += torch.log_softmax(logits, -1).gather(1, tt[:, s:s + 1])[:, 0] * mk[:, s]
            if s == Lm - 1:
                break
            logits = sc._passo_neox(tt[:, s], len(ids) + s, pref, novos)
        res[i:i + c] = lp.tolist()
    return res, toks


def palavras_completas(ctx_texto, txt):
    ws = [(m.start(), m.end(), m.group()) for m in PALAVRA.finditer(txt)]
    if ws and ws[0][0] == 0 and ctx_texto and ctx_texto[-1].isalpha():
        ws = ws[1:]
    if ws and ws[-1][1] == len(txt):
        ws = ws[:-1]
    return [w for _, _, w in ws]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calm", required=True)
    ap.add_argument("--saida", required=True)
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--B", type=int, default=5000)
    ap.add_argument("--rapido", action="store_true", help="só as posições presentes no JSON do CALM (teste), N = 16, B = 200")
    args = ap.parse_args()
    if args.rapido:
        args.n, args.B = 16, 200
    t0 = time.time()
    calm_path = Path(args.calm)
    if not calm_path.exists():
        raise SystemExit(f"falta o JSON da Spark: {calm_path} (rodar r4_C-vazamento-reverso_calm e bin/trazer.sh antes)")
    C = json.load(open(calm_path))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    from calm_t6.registro import metadados, salvar_json
    from calm_t6.upstream import carregar_tokenizer
    tl = carregar_tokenizer("m")
    itens, h_pos = carregar_conferido(tl)
    assert C["config"]["sha256_posicoes"] == h_pos, "hash das posições difere entre Spark e 3050"
    geradores_calm = list(C["resultado"])
    calm = {g: {(l["doc"], l["j"]): l["blocos"] for l in C["resultado"][g]} for g in geradores_calm}
    pos = []
    for it in itens:
        ids = it["ids"]
        dec = lambda k, ids=ids: tl.decode(ids[:k], skip_special_tokens=True, clean_up_tokenization_spaces=False)
        for j, est in zip(it["posicoes"], it["estratos"]):
            if not all((it["doc"], j) in calm[g] for g in geradores_calm):
                continue
            cauda, ids_cauda = preparar_cauda(tl, ids[:4 * j], dec)
            ctx = dec(4 * j)
            pos.append({"doc": it["doc"], "j": j, "estrato": est, "ctx": ctx, "cauda": cauda, "ids_cauda": ids_cauda,
                        "verdadeiro": [list(ids[4 * j:4 * j + 4])],
                        **{g: calm[g][(it["doc"], j)] for g in geradores_calm}})
    print(f"{len(pos)} posições ({time.time() - t0:.0f}s)", flush=True)
    tempos = {}
    # 2. amostras dos LMs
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
    geradores = geradores_calm + list(LMS) + ["verdadeiro"]
    # 3. pontuação
    t1 = time.time()
    sc = AmostradorLM(PONTUADOR, dev)
    val = sc.validar_neox("The quick brown fox jumps over the lazy dog. It was", [257, 1077, 285, 13])
    retok = []
    rng = np.random.default_rng(0)
    especiais = {g: 0 for g in geradores}
    totais = {g: 0 for g in geradores}
    for p in pos:
        txt_unicos, chave = {}, {}
        for gname in geradores:
            p[f"{gname}_txt"] = []
            for b in p[gname]:
                totais[gname] += 1
                if any(t >= 128000 for t in b):
                    especiais[gname] += 1
                    p[f"{gname}_txt"].append(None)
                    continue
                t = tl.decode(b, clean_up_tokenization_spaces=False)
                if not t.strip():
                    especiais[gname] += 1
                    p[f"{gname}_txt"].append(None)
                    continue
                p[f"{gname}_txt"].append(t)
                txt_unicos.setdefault(t, None)
        lista = list(txt_unicos)
        lps, toks = pontuar_blocos(sc, p["ctx"], lista) if lista else ([], [])
        mapa = dict(zip(lista, lps))
        for gname in geradores:
            p[f"{gname}_lp"] = [mapa[t] for t in p[f"{gname}_txt"] if t is not None]
        if len(retok) < 20 and lista:
            k = int(rng.integers(len(lista)))
            retok.append({"doc": p["doc"], "j": p["j"], "bloco_txt": lista[k], "tokens_pythia": toks[k],
                          "ida_e_volta_ok": sc.tok.decode(toks[k]) == lista[k], "ctx_cauda": p["ctx"][-60:]})
    tempos["pontuacao"] = time.time() - t1
    print(f"pontuação: {tempos['pontuacao']:.0f}s; validação passo NeoX max|Δlogit| = {val:.4f}", flush=True)
    del sc
    # léxico
    lex = set()
    try:
        lex |= {w.strip().lower() for w in open("/usr/share/dict/american-english", encoding="utf-8", errors="ignore")}
    except OSError:
        pass
    from calm_t6.paths import WIKITEXT_TESTE
    for l in WIKITEXT_TESTE.read_text(encoding="utf-8").splitlines():
        lex |= {w.lower() for w in PALAVRA.findall(json.loads(l)["text"])}
    for p in pos:
        for gname in geradores:
            pal = [w for t in p[f"{gname}_txt"] if t is not None for w in palavras_completas(p["ctx"], t)]
            p[f"{gname}_pal"] = len(pal)
            p[f"{gname}_oov"] = sum(w.lower() not in lex for w in pal)
    # 4. análise
    docs = np.array([p["doc"] for p in pos])
    est = np.array([p["estrato"] for p in pos])
    med = {gname: np.array([np.median(p[f"{gname}_lp"]) if len(p[f"{gname}_lp"]) >= (1 if gname == "verdadeiro" else MIN_VALIDAS)
                            else np.nan for p in pos]) for gname in geradores}
    ud = np.unique(docs)
    idx = {d: np.where(docs == d)[0] for d in ud}
    brng = np.random.default_rng(0)
    amostras_docs = [brng.choice(ud, len(ud), replace=True) for _ in range(args.B)]

    def boot(f):
        reps = []
        for s in amostras_docs:
            w = np.zeros(len(docs))
            for d, c in zip(*np.unique(s, return_counts=True)):
                w[idx[d]] = c
            reps.append(f(w))
        reps = np.asarray(reps, dtype=np.float64)
        r = reps[np.isfinite(reps)]
        return {"ponto": f(np.ones(len(docs))),
                "ic95": [float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))] if len(r) else [None, None]}

    def media_dif(a, b, m):
        d = med[a] - med[b]
        ok = (m & np.isfinite(d)).astype(float)
        dd = np.nan_to_num(d)
        return lambda w: float((w * ok * dd).sum() / (w * ok).sum()) if (w * ok).sum() > 0 else np.nan

    analise = {}
    for e in ("aberta", "intermediaria", "topo"):
        m = est == e
        r = {"n_posicoes": int(m.sum()),
             "mediana_logp_por_gerador": {g: float(np.nanmedian(med[g][m])) if np.isfinite(med[g][m]).any() else None for g in geradores}}
        for a, b in (("xl", "pythia410m"), ("xl", "gpt2medium"), ("m", "xl"), ("m", "pythia410m"), ("pythia410m", "gpt2medium"),
                     ("xl", "verdadeiro"), ("pythia410m", "verdadeiro")):
            if a in med and b in med:
                d = med[a] - med[b]
                r[f"{a}-{b}_media"] = boot(media_dif(a, b, m))
                r[f"{a}-{b}_mediana_das_dif"] = float(np.nanmedian(d[m])) if np.isfinite(d[m]).any() else None
                r[f"{a}-{b}_n"] = int((m & np.isfinite(d)).sum())
        oov = {g: (np.array([p[f"{g}_oov"] for p in pos], float), np.array([p[f"{g}_pal"] for p in pos], float)) for g in geradores}
        r["frac_fora_lexico"] = {g: float(oov[g][0][m].sum() / max(oov[g][1][m].sum(), 1)) for g in geradores}

        def razao_oov(a, b, m=m):
            mm = m.astype(float)
            def f(w):
                fa = (w * mm * oov[a][0]).sum() / max((w * mm * oov[a][1]).sum(), 1e-9)
                fb = (w * mm * oov[b][0]).sum() / max((w * mm * oov[b][1]).sum(), 1e-9)
                return float(fa / fb) if fb > 0 else np.nan
            return f
        if "xl" in geradores:
            r["oov_xl/pythia410m"] = boot(razao_oov("xl", "pythia410m"))
            r["oov_xl/gpt2medium"] = boot(razao_oov("xl", "gpt2medium"))
        if "m" in geradores and "xl" in geradores:
            r["oov_m/xl"] = boot(razao_oov("m", "xl"))
        analise[e] = r
    blocos_esp = {g: {"especiais_ou_vazios": especiais[g], "total": totais[g],
                      "frac": especiais[g] / max(totais[g], 1)} for g in geradores}
    invalidas = {n: int(sum(p[f"{n}_invalidas"] for p in pos)) for n in LMS}
    v = {}
    ab, tp = analise["aberta"], analise["topo"]
    if "xl-pythia410m_media" in ab:
        x = ab["xl-pythia410m_media"]
        v["1a_xl-pythia_le_-2_ic_lt_0"] = bool(x["ponto"] <= -2 and x["ic95"][1] is not None and x["ic95"][1] < 0)
        v["falsifica_xl-pythia_gt_-1"] = bool(x["ponto"] > -1)
    if "xl-gpt2medium_media" in ab:
        x = ab["xl-gpt2medium_media"]
        v["1b_xl-gpt2m_le_-1_ic_lt_0"] = bool(x["ponto"] <= -1 and x["ic95"][1] is not None and x["ic95"][1] < 0)
    if "xl-pythia410m_media" in tp:
        v["2_topo_abs_le_0_5"] = bool(abs(tp["xl-pythia410m_media"]["ponto"]) <= 0.5)
    if "m-xl_media" in ab:
        x = ab["m-xl_media"]
        v["3_m_pior_que_xl_ic_lt_0"] = bool(x["ic95"][1] is not None and x["ic95"][1] < 0)
    if "oov_xl/pythia410m" in ab:
        v["4_oov_xl/pythia_ge_2"] = bool(ab["oov_xl/pythia410m"]["ponto"] >= 2)
    exemplos = [{"doc": p["doc"], "j": p["j"], "estrato": p["estrato"], "ctx_cauda": p["ctx"][-120:],
                 **{f"{g}_txt": [t for t in p[f"{g}_txt"]][:6] for g in geradores},
                 **{f"{g}_lp": [round(x, 2) for x in p[f"{g}_lp"][:6]] for g in geradores}} for p in pos[::25]]
    por_posicao = [{"doc": p["doc"], "j": p["j"], "estrato": p["estrato"],
                    **{f"med_{g}": (None if not np.isfinite(med[g][i]) else float(med[g][i])) for g in geradores},
                    **{f"n_{g}": len(p[f"{g}_lp"]) for g in geradores},
                    **{f"oov_{g}": [p[f"{g}_oov"], p[f"{g}_pal"]] for g in geradores}} for i, p in enumerate(pos)]
    salvar_json(Path(args.saida), {
        "meta": metadados("r4 C-vazamento-reverso: plausibilidade reversa (Pythia-1b) das amostras CALM × LMs",
                          dispositivo=dev, segundos_total=time.time() - t0, segundos=tempos,
                          pico_memoria_gpu_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2) if dev == "cuda" else None),
        "config": {**vars(args), "sha256_posicoes": h_pos, "pontuador": PONTUADOR, "ctx_pontuador_tokens": CTX_PONT,
                   "min_validas": MIN_VALIDAS, "lms": LMS, "semente_lms": 4243, "semente_bootstrap": 0,
                   "lexico": "/usr/share/dict/american-english ∪ vocabulário do WikiText-103 teste (minúsculas)"},
        "guardas": {"validacao_passo_neox_max_dlogit": val, "validacao_ok_tol_0_05": val < 0.05,
                    "retokenizacao_20_exemplos": retok,
                    "retokenizacao_ida_e_volta_ok": sum(r["ida_e_volta_ok"] for r in retok),
                    "blocos_especiais_ou_vazios": blocos_esp, "lm_invalidas": invalidas, "tamanho_lexico": len(lex)},
        "analise": analise, "veredito": v, "exemplos": exemplos, "por_posicao": por_posicao})
    print(json.dumps({"veredito": v, "aberta": {k: ab[k] for k in ab if k.endswith("_media")}}, indent=1, ensure_ascii=False, default=str))
    print("salvo em", args.saida, f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
