"""r4_D-pares-e-voto (b): votação por tupla de ids × por texto canônico (bytes), CALM-M fp32 na CPU. Ver PLANO.md.

100 posições do WikiText-103 teste (posicoes_wikitext, por_doc=2, as 100 primeiras); N=2000 amostras da cabeça oficial por
posição (calm_t6.temperatura.sortear_blocos), decodificadas por argmax. As MESMAS amostras são contadas por tupla de 4 ids
(regra oficial) e por bytes do texto do bloco (tokenizador ByteLevel). Fallback T=1/2 com N=200: 10 subconjuntos disjuntos.
Uso: CALM_T6/.venv/bin/python voto_canonico.py [--rapido] [--threads 8] [--saida X.json]
"""
from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
from posicoes import posicoes_wikitext  # noqa: E402

from calm_t6.brier import estados_ocultos  # noqa: E402
from calm_t6.registro import metadados, salvar_json  # noqa: E402
from calm_t6.temperatura import sortear_blocos  # noqa: E402
from calm_t6.upstream import carregar_calm, carregar_tokenizer, revisao_checkpoint  # noqa: E402


def fabrica_bytes(tok):
    from transformers.models.gpt2.tokenization_gpt2 import bytes_to_unicode
    inv = {v: k for k, v in bytes_to_unicode().items()}
    cache = {}

    def tb(i):
        if i not in cache:
            s = tok.convert_ids_to_tokens(int(i))
            if s is None:
                cache[i] = b"<none%d>" % i
            elif all(c in inv for c in s):
                cache[i] = bytes(inv[c] for c in s)
            else:  # token especial
                cache[i] = b"\x00" + s.encode("utf-8") + b"\x00"
        return cache[i]
    return lambda bloco: b"".join(tb(i) for i in bloco)


def boot(x, f, n=5000, semente=0):
    rng = np.random.default_rng(semente)
    x = np.asarray(x, dtype=float)
    idx = rng.integers(0, len(x), size=(n, len(x)))
    v = np.array([f(x[i]) for i in idx])
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rapido", action="store_true")
    ap.add_argument("--n-posicoes", type=int, default=100)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--n-fallback", type=int, default=200)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--modelo", default="m")
    ap.add_argument("--saida", default=None)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    if args.rapido:
        args.n_posicoes, args.n = 4, 400
    t0 = time.time()
    tok = carregar_tokenizer(args.modelo)
    chave_bytes = fabrica_bytes(tok)
    modelo = carregar_calm(args.modelo, device="cpu", dtype=torch.float32)
    docs = posicoes_wikitext(tok, por_doc=2)
    pos = [(d["doc"], d["ids"], j) for d in docs for j in d["posicoes"]][: args.n_posicoes]
    torch.manual_seed(0)
    registros, exemplos = [], []
    por_doc = {}
    for doc, ids, j in pos:
        por_doc.setdefault(doc, (ids, []))[1].append(j)
    for doc, (ids, js) in por_doc.items():
        h_all = estados_ocultos(modelo, torch.tensor([ids]))[0]          # (nb-1, H); h[j-1] prevê o bloco j
        h = h_all[[j - 1 for j in js]]
        blocos = sortear_blocos(modelo, h, args.n, pedaco_cabeca=500, pedaco_decodificacao=256).tolist()
        for j, linha in zip(js, blocos):
            tup = [tuple(b) for b in linha]
            can = [chave_bytes(b) for b in tup]
            ct, cc = Counter(tup), Counter(can)
            # tuplas distintas por chave canônica
            grupos = {}
            for t_ in ct:
                grupos.setdefault(chave_bytes(t_), set()).add(t_)
            fundidas = {k: v for k, v in grupos.items() if len(v) > 1}
            nf = args.n_fallback
            sub = [(tup[i:i + nf], can[i:i + nf]) for i in range(0, args.n - nf + 1, nf)]
            fb_t = [max(Counter(a).values()) < 2 for a, _ in sub]
            fb_c = [max(Counter(b).values()) < 2 for _, b in sub]
            verdadeiro = tuple(ids[4 * j:4 * j + 4])
            r = {"doc": doc, "posicao": j, "f_tupla": max(ct.values()) / args.n, "f_canonica": max(cc.values()) / args.n,
                 "distintos_tupla": len(ct), "distintos_canonica": len(cc), "chaves_com_fusao": len(fundidas),
                 "amostras_em_fusao": sum(ct[t_] for v in fundidas.values() for t_ in v) / args.n,
                 "fallback_tupla_N200": float(np.mean(fb_t)), "fallback_canonica_N200": float(np.mean(fb_c)),
                 "n_subconjuntos": len(sub), "fallback_tupla_N2000": max(ct.values()) < 2, "fallback_canonica_N2000": max(cc.values()) < 2,
                 "topo_mudou": cc.most_common(1)[0][0] != chave_bytes(ct.most_common(1)[0][0]),
                 "freq_verdadeiro_tupla": ct.get(verdadeiro, 0) / args.n, "freq_verdadeiro_canonica": cc.get(chave_bytes(verdadeiro), 0) / args.n}
            registros.append(r)
            for k, v in list(fundidas.items())[:3]:
                if len(exemplos) < 25:
                    texto = k.decode("utf-8", errors="replace")
                    exemplos.append({"doc": doc, "posicao": j, "texto": texto, "tuplas": [list(t_) for t_ in v],
                                     "contagens": [ct[t_] for t_ in v],
                                     "pecas": [[tok.convert_ids_to_tokens(i) for i in t_] for t_ in v],
                                     "retokenizacao_canonica": tok(texto, add_special_tokens=False).input_ids})
        print(f"doc {doc}: {len(registros)}/{len(pos)} posições ({time.time() - t0:.0f}s)", flush=True)
    ft = np.array([r["f_tupla"] for r in registros]); fc = np.array([r["f_canonica"] for r in registros])
    razao = fc / ft
    dfb = np.array([r["fallback_canonica_N200"] - r["fallback_tupla_N200"] for r in registros])
    res = {"n_posicoes": len(registros),
           "razao_mediana": float(np.median(razao)), "razao_mediana_ic95": boot(razao, np.median),
           "razao_media": float(razao.mean()), "razao_media_ic95": boot(razao, np.mean),
           "razao_max": float(razao.max()), "frac_posicoes_razao_maior_1": float((razao > 1).mean()),
           "f_tupla_media": float(ft.mean()), "f_canonica_media": float(fc.mean()),
           "fallback_tupla_N200": float(np.mean([r["fallback_tupla_N200"] for r in registros])),
           "fallback_canonica_N200": float(np.mean([r["fallback_canonica_N200"] for r in registros])),
           "dif_fallback_pp": float(100 * dfb.mean()), "dif_fallback_pp_ic95": [100 * x for x in boot(dfb, np.mean)],
           "frac_posicoes_com_fusao": float(np.mean([r["chaves_com_fusao"] > 0 for r in registros])),
           "amostras_em_fusao_media": float(np.mean([r["amostras_em_fusao"] for r in registros])),
           "topo_mudou_frac": float(np.mean([r["topo_mudou"] for r in registros])),
           "previsao_nula_mantida": bool(np.median(razao) <= 1.05 and abs(100 * dfb.mean()) <= 1.0),
           "criterio_reabre_D": bool(np.median(razao) >= 1.15 or 100 * dfb.mean() <= -5.0)}
    saida = Path(args.saida) if args.saida else AQUI / ("_saida_teste/voto_teste.json" if args.rapido else "resultado_voto_canonico.json")
    saida.parent.mkdir(parents=True, exist_ok=True)
    salvar_json(saida, {"meta": metadados("r4_D-pares-e-voto (b): voto por tupla × texto canônico, CALM-M CPU",
                                          id="r4_D-pares-e-voto", modelo=args.modelo, revisao=revisao_checkpoint(args.modelo),
                                          segundos=time.time() - t0),
                        "config": {"n_posicoes": args.n_posicoes, "n_amostras": args.n, "n_fallback": args.n_fallback,
                                   "posicoes": "posicoes_wikitext(por_doc=2), 100 primeiras na ordem dos documentos; contexto ≤1024 tokens",
                                   "semente": "torch.manual_seed(0) uma vez", "dtype": "fp32 CPU", "pedaco_cabeca": 500,
                                   "chave_canonica": "bytes do texto do bloco (ByteLevel inverso; especiais marcados)",
                                   "fallback": "T=1/2: nenhuma chave com contagem >= 2 em subconjuntos disjuntos de N=200"},
                        "resumo": res, "exemplos_fusao": exemplos, "por_posicao": registros})
    print(res)


if __name__ == "__main__":
    main()
