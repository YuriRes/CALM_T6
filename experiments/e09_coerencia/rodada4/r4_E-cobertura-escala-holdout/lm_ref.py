"""r4_E-cobertura-escala-holdout — referência LM (RTX 3050): Pythia-410m e GPT-2-medium nas 610 posições holdout.

Cópia adaptada de rodada3/E-escala-cabeca-XL/lm_ref.py: posições de posicoes_holdout.py (hash conferido), N = 128
continuações T = 1 de 8 tokens do próprio LM, retokenizadas em 4 tokens Llama (amostrador_lm.py da R3, inalterado).
Por posição: n_validas, c4, c_k, c4 embaralhado, p̂(bloco verdadeiro), p̂ por token k (acertos do token k entre as válidas).
Uso: $PY rodada4/r4_E-cobertura-escala-holdout/lm_ref.py --saida X.json [--rapido] [--n 128]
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
from posicoes_holdout import carregar_conferido  # noqa: E402

LMS = {"pythia410m": ("EleutherAI/pythia-410m", 64, 512), "gpt2medium": ("gpt2-medium", 32, 256)}


def colisao(blocos, cols=None):
    from collections import Counter
    if cols is not None:
        blocos = [tuple(b[c] for c in cols) for b in blocos]
    n = len(blocos)
    if n < 2:
        return float("nan")
    cont = np.asarray(list(Counter(blocos).values()), dtype=np.float64)
    return float((cont * (cont - 1)).sum() / (n * (n - 1)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--saida", required=True)
    ap.add_argument("--rapido", action="store_true", help="2 documentos, N = 32")
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--g", type=int, default=8)
    ap.add_argument("--lms", nargs="+", default=list(LMS))
    args = ap.parse_args()
    if args.rapido:
        args.n = 32
    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    from calm_t6.registro import metadados, salvar_json
    from calm_t6.upstream import carregar_tokenizer
    tl = carregar_tokenizer("m")
    itens, hash_pos = carregar_conferido(tl)
    if args.rapido:
        itens = itens[:2]
    pos = []
    for it in itens:
        ids = it["ids"]
        dec = lambda k, ids=ids: tl.decode(ids[:k], skip_special_tokens=True, clean_up_tokenization_spaces=False)
        for j in it["posicoes"]:
            cauda, ids_cauda = preparar_cauda(tl, ids[:4 * j], dec)
            pos.append({"doc": it["doc"], "j": j, "ctx": dec(4 * j), "cauda": cauda, "ids_cauda": ids_cauda,
                        "bloco": tuple(ids[4 * j:4 * j + 4])})
    print(f"{len(pos)} posições; sem cauda reprodutível: {sum(p['cauda'] is None for p in pos)} ({time.time() - t0:.0f}s)", flush=True)
    linhas = [{"doc": p["doc"], "j": p["j"]} for p in pos]
    tempos = {}
    for nome in args.lms:
        t1 = time.time()
        hf, pedaco, ctx_max = LMS[nome]
        lm = AmostradorLM(hf, dev)
        g = torch.Generator(device=dev).manual_seed(4242)
        rng = np.random.default_rng(4242)
        for p, l in zip(pos, linhas):
            if p["cauda"] is None:
                l[nome] = {"n_validas": 0}
                continue
            conts = lm.amostrar(p["ctx"], args.n, args.g, ctx_max, pedaco, g)[None]
            bl = [b for b in retokenizar(tl, p["cauda"], p["ids_cauda"], conts) if b is not None]
            emb = list(zip(*[rng.permutation([b[k] for b in bl]).tolist() for k in range(4)])) if bl else []
            l[nome] = {"n_validas": len(bl), "c4": colisao(bl), "ck": [colisao(bl, [k]) for k in range(4)],
                       "c4_embaralhado": colisao(emb),
                       "p_hat_bloco_verdadeiro": float(np.mean([b == p["bloco"] for b in bl])) if bl else float("nan"),
                       "p_hat_tok_k": [float(np.mean([b[k] == p["bloco"][k] for b in bl])) if bl else float("nan") for k in range(4)],
                       "exemplos": [list(b) for b in bl[:4]]}
        del lm
        if dev == "cuda":
            torch.cuda.empty_cache()
        tempos[nome] = time.time() - t1
        print(f"{nome}: {tempos[nome]:.0f}s", flush=True)
    res = {"posicoes": len(linhas)}
    for nome in args.lms:
        ok = [l[nome] for l in linhas if l[nome]["n_validas"] >= 2]
        res[nome] = {"frac_validas": float(sum(l[nome]["n_validas"] for l in linhas) / (args.n * len(linhas))),
                     "posicoes_com_2_validas": len(ok),
                     "p_true_medio": float(np.mean([o["p_hat_bloco_verdadeiro"] for o in ok])) if ok else None,
                     "cobertura_n_proprio": float(np.mean([o["p_hat_bloco_verdadeiro"] > 0 for o in ok])) if ok else None}
    print(json.dumps(res, indent=1), flush=True)
    salvar_json(Path(args.saida), {
        "meta": metadados("r4 E-cobertura-escala-holdout: referência LM (Pythia-410m, GPT-2-medium → 4 tokens Llama)",
                          dispositivo=dev, segundos_total=time.time() - t0, segundos_por_lm=tempos,
                          pico_memoria_gpu_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2) if dev == "cuda" else None),
        "config": {**vars(args), "sha256_posicoes": hash_pos, "lms_hf_pedaco_ctx": {k: LMS[k] for k in args.lms},
                   "amostragem": "T = 1 puro, fp16, semente 4242",
                   "retokenizacao": "amostrador_lm.retokenizar (cauda de ≥8 tokens Llama do contexto + continuação)"},
        "resumo": res, "por_posicao": linhas})
    print("salvo em", args.saida, f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
