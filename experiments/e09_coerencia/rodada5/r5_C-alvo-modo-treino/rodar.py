"""r5_C-alvo-modo-treino (N0, CPU): encoder do AE em modo treino (cast bf16 + autocast) contra o fp32/eval.

Ver PLANO.md. Uso: python rodar.py --saida X.json [--rapido] [--cuda]
"""
from __future__ import annotations

import argparse
import contextlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

AQUI = Path(__file__).resolve().parent
LACO = AQUI.parents[1]
sys.path.insert(0, str(AQUI))
from dados import documentos_teste, hash_texto, ler_paginas  # noqa: E402  (cópia de rodada2/H-sonda-cabeca)

from calm_t6.brier import decodificar_argmax  # noqa: E402
from calm_t6.registro import metadados, salvar_json  # noqa: E402
from calm_t6.upstream import carregar_calm, carregar_tokenizer  # noqa: E402

PARQUET = (LACO / "rodada2/H-sonda-cabeca/_saida_dados/hf/datasets--EleutherAI--wikitext_document_level/snapshots/"
           "647234772b9554e208af6c826f23b99e3cac88c8/wikitext-103-raw-v1/wikitext-103-raw-v1-train.parquet")


def blocos_train(tok, n_docs, por_doc, semente=2026):
    paginas = ler_paginas(str(PARQUET))
    hteste = {hash_texto(t) for t in documentos_teste()}
    rng = np.random.default_rng(semente)
    X, D = [], []
    nd = 0
    for p in paginas:
        if nd >= n_docs:
            break
        if hash_texto(p) in hteste:
            continue
        ids = tok(p)["input_ids"][:1024]
        if len(ids) < 64:
            continue
        ids = ids[: len(ids) - len(ids) % 4]
        arr = np.asarray(ids).reshape(-1, 4)[1:]
        sel = rng.choice(len(arr), size=min(por_doc, len(arr)), replace=False)
        X.append(arr[np.sort(sel)])
        D += [nd] * len(sel)
        nd += 1
    return np.concatenate(X), np.asarray(D), nd


@torch.no_grad()
def codificar(enc, x, modo, dev, pedaco=500):
    """modo: eval | treino_cast | treino_autocast | eval_autocast -> (mu, log_sigma) fp32 em CPU, dtype de saída."""
    enc.train(modo.startswith("treino"))
    ctx = (torch.autocast(device_type=dev, dtype=torch.bfloat16) if modo.endswith("autocast")
           else contextlib.nullcontext())
    mus, lss, dts = [], [], set()
    with ctx:
        for i in range(0, len(x), pedaco):
            lat = enc(input_ids=torch.tensor(x[i:i + pedaco], device=dev).reshape(1, -1))[0]
            dts.add(str(lat.dtype))
            lat = lat.float().cpu()
            m, ls = torch.chunk(lat, 2, dim=-1)
            mus.append(m)
            lss.append(ls)
    treinando = enc.training
    enc.eval()
    return torch.cat(mus), torch.cat(lss), sorted(dts), treinando


def boot_mediana(v, docs, B=2000, semente=0):
    ud = np.unique(docs)
    idx = {d: np.where(docs == d)[0] for d in ud}
    rng = np.random.default_rng(semente)
    reps = [np.median(v[np.concatenate([idx[d] for d in rng.choice(ud, len(ud))])]) for _ in range(B)]
    return [float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--saida", required=True)
    ap.add_argument("--rapido", action="store_true")
    ap.add_argument("--docs", type=int, default=400)
    ap.add_argument("--por-doc", type=int, default=5)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--cuda", action="store_true", help="conferência do braço oficial em cuda (só o encoder do AE)")
    args = ap.parse_args()
    if args.rapido:
        args.docs = 20
    torch.set_num_threads(args.threads)
    t0 = time.time()
    tok = carregar_tokenizer("m")
    x, docs, nd = blocos_train(tok, args.docs, args.por_doc)
    print(f"{len(x)} blocos de {nd} documentos ({time.time() - t0:.0f}s)", flush=True)
    modelo = carregar_calm("m", device="cpu")
    ae = modelo.ae_model
    enc = ae.encoder
    n_dropout = sum(isinstance(m, torch.nn.Dropout) for m in enc.modules())
    n_dropout_ae = sum(isinstance(m, torch.nn.Dropout) and m.p > 0 for m in ae.modules())
    del modelo.transformer
    print(f"CALM-M carregado ({time.time() - t0:.0f}s); Dropout no encoder: {n_dropout}", flush=True)

    bracos = {}
    for nome, modo in (("E0", "eval"), ("piso", "eval"), ("T_cast", "treino_cast"), ("T_oficial", "treino_autocast"),
                       ("E_autocast", "eval_autocast")):
        t1 = time.time()
        mu, ls, dts, tr = codificar(enc, x, modo, "cpu")
        bracos[nome] = {"mu": mu, "ls": ls, "dtypes": dts, "training": tr, "segundos": time.time() - t1}
        print(f"{nome}: {dts} training={tr} ({time.time() - t1:.1f}s)", flush=True)
    cuda_info = None
    if args.cuda and torch.cuda.is_available():
        import copy
        enc_c = copy.deepcopy(enc).to("cuda")
        mu, ls, dts, tr = codificar(enc_c, x, "treino_autocast", "cuda")
        bracos["T_oficial_cuda"] = {"mu": mu, "ls": ls, "dtypes": dts, "training": tr, "segundos": None}
        mu, ls, dts, tr = codificar(enc_c, x, "eval", "cuda")
        bracos["E0_cuda"] = {"mu": mu, "ls": ls, "dtypes": dts, "training": tr, "segundos": None}
        cuda_info = {"gpu": torch.cuda.get_device_name(0), "pico_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3)}
        del enc_c
        torch.cuda.empty_cache()

    ref = bracos["E0"]
    sig = ref["ls"].exp()
    dec_ref = decodificar_argmax(ae, ref["mu"], 500)
    y = torch.tensor(x)
    res = {"sanidade_dec_mu_E0_reproduz_bloco": float((dec_ref == y).all(1).float().mean())}
    for nome, b in bracos.items():
        if nome == "E0":
            continue
        dmu = b["mu"] - ref["mu"]
        r = (dmu.norm(dim=1) / sig.norm(dim=1)).numpy()
        rms_sig = ((dmu / sig) ** 2).mean(1).sqrt().numpy()
        dls = (b["ls"] - ref["ls"]).abs().mean(1).numpy()
        dec_b = decodificar_argmax(ae, b["mu"], 500)
        muda = (dec_b != dec_ref).any(1).float().numpy()
        res[nome] = {
            "mediana_r": float(np.median(r)), "ic95_doc_mediana_r": boot_mediana(r, docs),
            "p95_r": float(np.percentile(r, 95)), "max_r": float(r.max()), "media_r": float(r.mean()),
            "mediana_rms_dmu_sobre_sigma": float(np.median(rms_sig)),
            "mediana_abs_dlogsigma": float(np.median(dls)), "ic95_doc_mediana_abs_dlogsigma": boot_mediana(dls, docs),
            "p95_abs_dlogsigma": float(np.percentile(dls, 95)),
            "frac_argmax_dec_mu_muda": float(muda.mean()),
            "frac_dec_mu_reproduz_bloco": float((dec_b == y).all(1).float().mean()),
            "max_abs_dmu": float(dmu.abs().max()), "exatamente_zero": bool((dmu == 0).all() and (b["ls"] == ref["ls"]).all()),
            "dtypes_saida": b["dtypes"], "encoder_training_no_forward": b["training"]}
        print(nome, json.dumps({k: res[nome][k] for k in ("mediana_r", "ic95_doc_mediana_r", "mediana_abs_dlogsigma",
                                                          "frac_argmax_dec_mu_muda", "exatamente_zero")}), flush=True)
    if "T_oficial_cuda" in bracos:
        d = bracos["T_oficial_cuda"]["mu"] - bracos["T_oficial"]["mu"]
        res["cuda_vs_cpu_T_oficial_mediana_r"] = float(np.median((d.norm(dim=1) / sig.norm(dim=1)).numpy()))
        d = bracos["E0_cuda"]["mu"] - ref["mu"]
        res["cuda_vs_cpu_E0_mediana_r"] = float(np.median((d.norm(dim=1) / sig.norm(dim=1)).numpy()))

    of = res["T_oficial"]
    piso_ok = res["piso"]["exatamente_zero"]
    if not piso_ok:
        vered = "invalido_piso_nao_zero"
    elif of["mediana_r"] >= 0.2 and of["ic95_doc_mediana_r"][0] > 0.1:
        vered = "correcao_obrigatoria_alvo_do_treino"
    elif of["mediana_r"] < 0.05 and of["mediana_abs_dlogsigma"] < 0.02:
        vered = "nulo_confirmado_alvo_identico"
    else:
        vered = "diferenca_pequena_ressalva"
    res["veredito"] = vered
    print("veredito:", vered, flush=True)
    salvar_json(Path(args.saida), {
        "meta": metadados("r5 C-alvo-modo-treino: encoder do AE em modo treino (bf16) × eval fp32 (CALM-M, CPU)",
                          dispositivo="cpu", segundos_total=time.time() - t0, threads=args.threads, cuda=cuda_info),
        "config": {**vars(args), "blocos": int(len(x)), "documentos": int(nd), "semente_blocos": 2026,
                   "parquet": str(PARQUET), "dropout_modulos_encoder": n_dropout, "dropout_p_gt_0_no_ae": n_dropout_ae,
                   "bracos": {"E0": "eval fp32", "piso": "eval fp32 (2º forward)", "T_cast": "train() sem autocast",
                              "T_oficial": "train() + autocast bf16 (código oficial)", "E_autocast": "eval + autocast bf16"},
                   "leitura_codigo": "trainer.py:3311 model.train(); modeling_autoencoder.py:70-71 cast bf16; "
                                     "modeling_energy.py:226 alvo = ae_model.encoder(labels); train_energy.sh --bf16 True"},
        "resultado": res,
        "por_bloco_amostra": [{"doc": int(docs[i]), "ids": x[i].tolist()} for i in range(0, len(x), 100)]})
    print("salvo em", args.saida, f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
