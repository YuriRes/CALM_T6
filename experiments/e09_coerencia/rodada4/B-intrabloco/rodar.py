"""r4_B-intrabloco (a) — N1 na RTX 3050: déficit AR intra-bloco do CALM contra o GPT-2 MARGINAL, com o mesmo estimador.

Estimador comum (ver PLANO.md): frequência com piso 1/(2·2000) na grade de tokens Llama, N = 2000 dos dois lados.
  CALM: logp_freq_por_token (humano / humano_S2) de r2_G-busca-x-modelo-v2_{m,l,xl}.json (argmax de 2000 amostras da cabeça).
  GPT-2: 2000 continuações T = 1 de 8 tokens GPT-2 (prefixo compartilhado, gpt2_prefixo.py) a partir do texto do prefixo, retokenizadas em 4 tokens Llama
         (amostrador_lm.py, cópia da R3); p̂_k = acertos_k / n_válidas, piso 1/(2·2000). Duas sementes (A = 4242, B = 4343).
Teste de código: inclinação de (log p_marg − log p_cond) do GPT-2 na grade do próprio GPT-2, RB por MC (lógica de
rodada3/r3_B-grade-ids-verdadeiros/_saida_teste/ctrl_marg_gpt2.py), S = 500 e 200 (16 blocos × 32 textos); deve cair em [−1,10; −0,88].
Uso: $PY rodada4/B-intrabloco/rodar.py --saida X.json [--rapido] [--n 2000] [--modelo gpt2]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

AQUI = Path(__file__).resolve().parent
EXP = AQUI.parents[2]
os.environ.setdefault("HF_HOME", str(EXP.parent / "_dados" / "hf"))
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, str(AQUI))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from amostrador_lm import AmostradorLM, preparar_cauda, retokenizar  # noqa: E402

FILA = EXP / "_spark" / "calm-fila"
K = 4


def incl(v):
    return float(np.polyfit(np.arange(1, K + 1), v, 1)[0])


def boot(M, fn, B=5000, semente=0):
    """M (n_textos, ...) -> IC 95% de fn(M[amostra]) por bootstrap de textos."""
    rng = np.random.default_rng(semente)
    n = len(M)
    est = np.array([fn(M[rng.integers(0, n, n)]) for _ in range(B)])
    return np.percentile(est, [2.5, 97.5], axis=0).tolist()


def deltas(lG, lC):
    """lG, lC (n_textos, 4) -> Δ_k (k = 2..4) e dif. de inclinação, média nos textos."""
    g = lG.mean(0); c = lC.mean(0)
    d = (g[1:] - g[0]) - (c[1:] - c[0])
    return np.concatenate([d, [incl(g) - incl(c)]])


@torch.no_grad()
def teste_codigo(tc, textos, S_lista, dev, pedaco=1000):
    """Reproduz o controle da validação da R3 (ctrl_marg_gpt2.py): GPT-2 marginal (RB por MC) − condicional, na grade GPT-2.
    Mesma conta, com o prefixo compartilhado (gpt2_prefixo.py, fp32) em vez de copiar o cache KV por amostra."""
    from gpt2_prefixo import GPT2Prefixo
    gp = GPT2Prefixo("gpt2", dev, torch.float32)
    tl, lm = gp.tok, gp.modelo
    dec = lambda ids: tc.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    out = {"validacao_prefixo_fp32": gp.validar(dec(textos[0]["prompt_ids"]))}
    for S in S_lista:
        g = torch.Generator(device=dev).manual_seed(0)
        D = []
        t0 = time.time()
        for t in textos:
            pt = dec(t["prompt_ids"]); full = dec(list(t["prompt_ids"]) + t["continuacoes"]["humano"]["tokens"])
            pi = tl(pt).input_ids; ci = tl(full[len(pt):]).input_ids[:64]
            ids = [tl.eos_token_id] + pi + ci; L0 = 1 + len(pi)
            lp = torch.log_softmax(lm(torch.tensor([ids], device=dev)).logits[0].float(), -1)
            rows = []
            for b in range(0, len(ci) - len(ci) % 4, 4):
                st = L0 + b; true = ids[st:st + 4]
                cond = [lp[st - 1 + k, true[k]].item() for k in range(4)]
                pref, lg, L = gp.prefill(ids[:st])
                soma = np.zeros(4)
                for i in range(0, S, pedaco):
                    c = min(pedaco, S - i)
                    logits = lg[-1].expand(c, -1)
                    novos = [None] * len(lm.transformer.h)
                    for k in range(1, 4):
                        s = torch.multinomial(torch.softmax(logits, -1), 1, generator=g)[:, 0]
                        logits = gp.passo(s, pref, novos, L + k - 1)
                        soma[k] += torch.softmax(logits, -1)[:, true[k]].sum().item()
                marg = [cond[0]] + [math.log(soma[k] / S + 1e-30) for k in range(1, 4)]
                rows.append(np.array(marg) - np.array(cond))
            D.append(np.array(rows).mean(0))
        Mx = np.array(D)
        m = Mx.mean(0)
        ic = boot(Mx, lambda A: incl(A.mean(0)))
        out[f"S{S}"] = {"marg_menos_cond_por_k": m.tolist(), "inclinacao": incl(m), "ic95_textos": ic, "textos": len(D),
                        "reproduz_intervalo_validacao": bool(-1.10 <= incl(m) <= -0.88), "segundos": time.time() - t0}
        print(f"teste de código S={S}: {out[f'S{S}']}", flush=True)
    del gp, lm
    if dev == "cuda":
        torch.cuda.empty_cache()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--saida", required=True)
    ap.add_argument("--rapido", action="store_true", help="3 textos, 4 blocos, N = 200, teste de código com S = 200 em 2 textos")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--g", type=int, default=6, help="tokens GPT-2 por continuação (6 bastam para 4 tokens Llama; a validade é reportada)")
    ap.add_argument("--passo-blocos", type=int, default=2, help="usa os blocos b = 0, passo, 2·passo, ... de cada texto (2: 8 por texto)")
    ap.add_argument("--s-teste", type=int, nargs="+", default=[500, 200])
    ap.add_argument("--modelo", default="gpt2", help="LM de referência (gpt2; pythia410m também funciona)")
    ap.add_argument("--pedaco", type=int, default=1000)
    ap.add_argument("--sem-teste-codigo", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    from calm_t6.registro import metadados, salvar_json
    from calm_t6.upstream import carregar_tokenizer
    tc = carregar_tokenizer("m")
    dados = {e: json.loads((FILA / f"r2_G-busca-x-modelo-v2_{e}.json").read_text()) for e in ("m", "l", "xl")}
    textos = dados["m"]["textos"]
    nbl = 16
    if args.rapido:
        textos, nbl, args.n = textos[:3], 4, 200
    piso = math.log(1 / (2 * 2000))
    hf = {"gpt2": "gpt2", "pythia410m": "EleutherAI/pythia-410m"}[args.modelo]
    ctx_max = {"gpt2": 256, "pythia410m": 512}[args.modelo]

    # ---- teste de código primeiro (se falhar, o item é inválido de qualquer jeito)
    tcod = None
    if not args.sem_teste_codigo:
        tcod = teste_codigo(tc, textos[:2] if args.rapido else textos, [200] if args.rapido else args.s_teste, dev,
                            pedaco=args.pedaco)

    # ---- posições e consistência
    pos = []
    for ti, t in enumerate(textos):
        P = list(t["prompt_ids"]); Hm = list(t["continuacoes"]["humano"]["tokens"])
        if t["prompt_id"] != dados["l"]["textos"][ti]["prompt_id"] or t["prompt_id"] != dados["xl"]["textos"][ti]["prompt_id"]:
            raise RuntimeError("prompts desalinhados entre M, L e XL")
        for b in range(0, nbl, 1 if args.rapido else args.passo_blocos):
            ids_ctx = P + Hm[:4 * b]
            dec = lambda k, ids=ids_ctx + Hm[4 * b:4 * b + 8]: tc.decode(ids[:k], skip_special_tokens=True, clean_up_tokenization_spaces=False)
            cauda, ids_cauda = preparar_cauda(tc, ids_ctx, dec)
            verdadeiro = tuple(Hm[4 * b:4 * b + 4])
            prox = dec(len(ids_ctx) + 8)[len(dec(len(ids_ctx))):]
            consistente = cauda is not None and retokenizar(tc, cauda, ids_cauda, [prox])[0] == verdadeiro
            pos.append({"t": ti, "b": b, "ctx": dec(len(ids_ctx)), "cauda": cauda, "ids_cauda": ids_cauda,
                        "verdadeiro": verdadeiro, "consistente": bool(consistente)})
    print(f"{len(pos)} posições; consistentes {sum(p['consistente'] for p in pos)} ({time.time() - t0:.0f}s)", flush=True)

    # ---- amostragem do LM (duas sementes, mesmo prefill por semente)
    if args.modelo == "gpt2":
        from gpt2_prefixo import GPT2Prefixo
        lm = GPT2Prefixo(hf, dev)
        validacao = lm.validar(pos[0]["ctx"])
        amostrar = lambda ctx, g: lm.amostrar_textos(ctx, args.n, args.g, ctx_max, args.pedaco, g)
    else:
        lm = AmostradorLM(hf, dev)
        validacao = None
        amostrar = lambda ctx, g: lm.amostrar(ctx, args.n, args.g, ctx_max, args.pedaco, g)[None]
    print(f"validação do prefixo compartilhado: {validacao}", flush=True)
    gens = {"A": torch.Generator(device=dev).manual_seed(4242), "B": torch.Generator(device=dev).manual_seed(4343)}
    t1 = time.time()
    for i, p in enumerate(pos):
        for s, g in gens.items():
            if p["cauda"] is None:
                p[s] = {"n_validas": 0}
                continue
            conts = amostrar(p["ctx"], g)
            bl = [b for b in retokenizar(tc, p["cauda"], p["ids_cauda"], conts) if b is not None]
            nv = len(bl)
            ac = [sum(b[k] == p["verdadeiro"][k] for b in bl) for k in range(K)]
            p[s] = {"n_validas": nv, "acertos": ac,
                    "logp": [math.log(max(a / nv, 1 / (2 * 2000))) if nv else None for a in ac]}
        if i % 32 == 0:
            print(f"  {i}/{len(pos)} ({time.time() - t1:.0f}s)", flush=True)
    t_amostra = time.time() - t1
    del lm
    if dev == "cuda":
        torch.cuda.empty_cache()

    # ---- montagem por texto: ℓ_X(k) = média nos blocos consistentes com n_v ≥ 1000 (rápido: ≥ 100)
    nmin = 100 if args.rapido else 1000
    ok = lambda p: p["consistente"] and p["A"]["n_validas"] >= nmin and p["B"]["n_validas"] >= nmin
    lados = {}
    for s in ("A", "B"):
        lados[f"{args.modelo}_{s}"] = lambda p, s=s: p[s]["logp"]
    for e in ("m", "l", "xl"):
        for v in ("humano", "humano_S2"):
            lados[f"calm_{e}_{v}"] = (lambda p, e=e, v=v: dados[e]["textos"][p["t"]]["continuacoes"][v]["logp_freq_por_token"][4 * p["b"]:4 * p["b"] + 4])
    L, piso_frac, nblocos = {}, {}, []
    tis = sorted({p["t"] for p in pos})
    for nome, f in lados.items():
        rows, fl = [], []
        for ti in tis:
            ps = [p for p in pos if p["t"] == ti and ok(p)]
            if not ps:
                rows.append([np.nan] * K); continue
            arr = np.array([f(p) for p in ps], dtype=float)
            rows.append(arr.mean(0)); fl.append(arr <= piso + 1e-5)
        L[nome] = np.array(rows)
        piso_frac[nome] = np.concatenate(fl).mean(0).tolist() if fl else None
    nblocos = [sum(1 for p in pos if p["t"] == ti and ok(p)) for ti in tis]
    validos = np.array([n > 0 for n in nblocos])
    G = f"{args.modelo}_A"
    comps = {f"calm_{e}": (G, f"calm_{e}_humano") for e in ("m", "l", "xl")}
    comps["nulo_lm_A_vs_B"] = (G, f"{args.modelo}_B")
    comps["nulo_calm_m_S1_vs_S2"] = ("calm_m_humano_S2", "calm_m_humano")
    res = {}
    for nome, (g, c) in comps.items():
        lG, lC = L[g][validos], L[c][validos]
        pt = deltas(lG, lC)
        ic = boot(np.stack([lG, lC], 1), lambda A: deltas(A[:, 0], A[:, 1]))
        res[nome] = {"delta_k2_k3_k4": pt[:3].tolist(), "dif_inclinacao_G_menos_C": float(pt[3]),
                     "ic95_textos": {"delta_k2": [ic[0][0], ic[1][0]], "delta_k3": [ic[0][1], ic[1][1]],
                                     "delta_k4": [ic[0][2], ic[1][2]], "dif_inclinacao": [ic[0][3], ic[1][3]]},
                     "l_ref_por_k": np.nanmean(lG, 0).tolist(), "l_comp_por_k": np.nanmean(lC, 0).tolist()}
    m = res["calm_m"]
    prev = {"delta_crescente_k2_k3_k4": bool(m["delta_k2_k3_k4"][0] < m["delta_k2_k3_k4"][1] < m["delta_k2_k3_k4"][2]),
            "delta4_ge_0_2_ic_exclui_0": bool(m["delta_k2_k3_k4"][2] >= 0.2 and m["ic95_textos"]["delta_k4"][0] > 0),
            "nulo_lm_ic_contem_0_k4": bool(res["nulo_lm_A_vs_B"]["ic95_textos"]["delta_k4"][0] <= 0 <= res["nulo_lm_A_vs_B"]["ic95_textos"]["delta_k4"][1]),
            "teste_codigo_reproduz": (None if not tcod else all(v["reproduz_intervalo_validacao"] for k, v in tcod.items() if k.startswith("S"))),
            "teste_codigo_reproduz_algum_S": (None if not tcod else any(v["reproduz_intervalo_validacao"] for k, v in tcod.items() if k.startswith("S")))}
    valido = prev["teste_codigo_reproduz_algum_S"] is not False
    vered = ("INVALIDO_teste_codigo" if not valido else
             "condicao_N3a_satisfeita" if (prev["delta_crescente_k2_k3_k4"] and prev["delta4_ge_0_2_ic_exclui_0"] and prev["nulo_lm_ic_contem_0_k4"]) else
             "cabeca_AR_sai_do_N3a" if m["ic95_textos"]["delta_k4"][0] <= 0 <= m["ic95_textos"]["delta_k4"][1] else "intermediario")
    nv = [p["A"]["n_validas"] for p in pos if p["cauda"] is not None]
    guardas = {"posicoes": len(pos), "consistentes": int(sum(p["consistente"] for p in pos)), "usadas": int(sum(ok(p) for p in pos)),
               "textos_validos": int(validos.sum()), "n_validas_mediana": float(np.median(nv)) if nv else None,
               "frac_validas_media": float(np.mean(nv) / args.n) if nv else None, "frac_no_piso_por_k": piso_frac,
               "validacao_prefixo_compartilhado_fp16": validacao,
               "nota": "piso 1/(2·2000) = %.3f nat nos dois lados" % piso}
    print(json.dumps({"res": res, "prev": prev, "veredito": vered, "guardas": guardas}, indent=1, default=float), flush=True)
    salvar_json(Path(args.saida), {
        "meta": metadados(f"r4 B-intrabloco (a): déficit AR intra-bloco CALM × {args.modelo} marginal, mesmo estimador (freq., N=2000)",
                          dispositivo=dev, segundos_total=time.time() - t0, segundos_amostragem=t_amostra,
                          pico_memoria_gpu_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2) if dev == "cuda" else None),
        "config": {**vars(args), "fonte_calm": "r2_G-busca-x-modelo-v2_{m,l,xl}.json logp_freq_por_token (humano, humano_S2)",
                   "estimador": "frequência, piso 1/(2·2000), grade Llama", "sementes_lm": {"A": 4242, "B": 4343},
                   "n_min_validas": nmin, "ctx_max": ctx_max, "blocos_por_texto": nbl,
                   "consistencia": "retokenizar(cauda + texto dos 8 tokens Llama seguintes) == bloco verdadeiro"},
        "teste_codigo": tcod, "resultados": res, "previsoes": prev, "veredito_mecanico": vered, "guardas": guardas,
        "por_posicao": [{k: (list(v) if isinstance(v, tuple) else v) for k, v in p.items() if k not in ("ctx", "cauda")} for p in pos]})
    print("salvo em", args.saida, f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
