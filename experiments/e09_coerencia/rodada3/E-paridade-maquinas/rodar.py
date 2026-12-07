"""r3_E-paridade-maquinas (N1): mesmos números do CALM-M em Spark e Linux/3050? Ver PLANO.md.

Uso: python rodar.py --maquina spark|3050 --saida X.json [--rapido] [--sem-brier]
Grava X.json (resumo) e X.tensores.pt (h, blocos) para o comparar.py.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import torch

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
from posicoes import posicoes_wikitext  # noqa: E402

from calm_t6.brier import brier_bloco, brierlm, decodificar_argmax, estados_ocultos  # noqa: E402
from calm_t6.data import blocos_wikitext  # noqa: E402
from calm_t6.registro import metadados, salvar_json  # noqa: E402
from calm_t6.upstream import caminho_checkpoint, carregar_calm, carregar_tokenizer, revisao_checkpoint  # noqa: E402

N_DOCS, N_AMOSTRAS, RUIDO = 4, 16, AQUI / "ruido.pt"


def sha_arquivo(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for bloco in iter(lambda: f.read(1 << 24), b""):
            h.update(bloco)
    return h.hexdigest()


@torch.no_grad()
def amostrar_cabeca(cabeca, h, ruido):
    ne = cabeca.norm_noise(cabeca.noise_embd(ruido))
    hs = cabeca.norm_hidden(cabeca.hidden_embd(h)).unsqueeze(1).expand(-1, ruido.shape[1], -1)
    for b in cabeca.mlp_blocks:
        ne = b(ne, hs)
    return cabeca.final_layer(ne)


@torch.no_grad()
def passada(modelo, ids, ruido, dev):
    h = estados_ocultos(modelo, ids)                         # (B, P, H)
    hf = h.reshape(-1, h.shape[-1])
    z = amostrar_cabeca(modelo.generative_head, hf, ruido.to(dev))
    bl = decodificar_argmax(modelo.ae_model, z.reshape(-1, z.shape[-1]), 64).reshape(hf.shape[0], ruido.shape[1], -1)
    return h.float().cpu(), bl.cpu()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--maquina", required=True)
    ap.add_argument("--saida", required=True)
    ap.add_argument("--sementes-brier", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--sem-brier", action="store_true")
    ap.add_argument("--sem-hash", action="store_true")
    ap.add_argument("--rapido", action="store_true", help="1 doc de 256 tokens, 1 semente de Brier em 2 blocos")
    a = ap.parse_args()
    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    flags = {"matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32, "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
             "float32_matmul_precision": torch.get_float32_matmul_precision(),
             "sdp_flash": torch.backends.cuda.flash_sdp_enabled(), "sdp_mem_efficient": torch.backends.cuda.mem_efficient_sdp_enabled(),
             "sdp_math": torch.backends.cuda.math_sdp_enabled()}
    tok = carregar_tokenizer("m")
    modelo = carregar_calm("m", dtype=torch.float32, device=dev)
    sha = None if (a.sem_hash or a.rapido) else sha_arquivo(caminho_checkpoint("m") / "pytorch_model.bin")
    docs = [d for d in posicoes_wikitext(tok, 1) if len(d["ids"]) == 1024][:N_DOCS]
    ids = torch.tensor([d["ids"] for d in docs], device=dev)
    if a.rapido:
        ids = ids[:1, :256]
    ruido = torch.load(RUIDO)["ruido"]
    ruido = ruido[: ids.shape[0] * (ids.shape[1] // 4 - 1)]
    h1, b1 = passada(modelo, ids, ruido, dev)
    h2, b2 = passada(modelo, ids, ruido, dev)
    base = {"h_max_abs_rep": float((h1 - h2).abs().max()), "h_rel_max_rep": float(((h1 - h2).norm(dim=-1) / h1.norm(dim=-1)).max()),
            "blocos_identicos_rep": float((b1 == b2).all(-1).float().mean())}
    print(a.maquina, "linha de base:", base, flush=True)
    brier = None
    if not a.sem_brier:
        blocos = blocos_wikitext(tok, block_size=8192)
        if a.rapido:
            blocos = blocos[:2]
        brier = {"por_semente": {}}
        for s in (a.sementes_brier[:1] if a.rapido else a.sementes_brier):
            torch.manual_seed(s)
            if dev == "cuda":
                torch.cuda.manual_seed_all(s)
            v = torch.stack([brier_bloco(modelo, blocos[i:i + 1].to(dev), pedaco=128).float().cpu() for i in range(len(blocos))])
            brier["por_semente"][s] = {"brierlm": brierlm(v.mean(0).numpy()), "brier_1a4": v.mean(0).tolist()}
            print(a.maquina, "BrierLM semente", s, brier["por_semente"][s]["brierlm"], flush=True)
        vals = [x["brierlm"] for x in brier["por_semente"].values()]
        brier["media"] = float(np.mean(vals)); brier["n_blocos"] = len(blocos)
    tens = Path(a.saida).with_suffix(".tensores.pt")
    tens.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"h": h1, "blocos": b1.to(torch.int32), "ids": ids.cpu()}, tens)
    res = {"meta": metadados("r3_E-paridade-maquinas (N1)", id=f"r3_E-paridade-maquinas_{a.maquina}",
                             revisao_hf={"m": revisao_checkpoint("m"), "autoencoder": revisao_checkpoint("autoencoder")},
                             dispositivo=dev, segundos_total=time.time() - t0),
           "config": {**vars(a), "n_docs": int(ids.shape[0]), "tokens": int(ids.shape[1]), "n_amostras": int(ruido.shape[1]),
                      "ruido": "ruido.pt (U(−½,½) gerado em CPU, torch.Generator semente 20261207)", "dtype": "fp32 sem autocast",
                      "flags": flags, "docs": [d["doc"] for d in docs][: ids.shape[0]]},
           "sha256_pytorch_model_bin": sha, "linha_de_base_mesma_maquina": base, "brier": brier,
           "h_norma_media": float(h1.norm(dim=-1).mean()), "n_blocos_decodificados": int(b1.shape[0] * b1.shape[1]),
           "arquivo_tensores": tens.name}
    salvar_json(Path(a.saida), res)
    print("salvo em", a.saida, tens, f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
