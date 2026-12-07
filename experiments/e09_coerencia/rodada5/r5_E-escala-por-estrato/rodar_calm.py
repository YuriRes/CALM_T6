"""r4_C-vazamento-reverso — etapa Spark: 64 amostras da cabeça do CALM-M e do CALM-XL nas 500 posições (fp32), decodificadas.

Ruído uniforme do gerador cuda semeado em 7000 + doc (igual para M e XL); argmax do decoder do AE → 4 ids Llama por amostra.
Grava os blocos (sem pontuar: a pontuação Pythia-1b é feita na 3050 por pontuar.py).
Uso: python3 rodar_calm.py --saida X.json [--modelos m xl] [--n 64] [--rapido]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
from posicoes_c import carregar_conferido  # noqa: E402

from calm_t6.brier import decodificar_argmax, estados_ocultos  # noqa: E402
from calm_t6.registro import metadados, salvar_json  # noqa: E402
from calm_t6.upstream import carregar_calm, carregar_tokenizer, revisao_checkpoint  # noqa: E402


@torch.no_grad()
def amostrar_cabeca(cabeca, h, ruido, pedaco=8):
    """Igual a MLPGenerator.sample, com ruído dado (cópia do r3_C)."""
    saidas = []
    for i in range(0, h.shape[0], pedaco):
        ne = cabeca.norm_noise(cabeca.noise_embd(ruido[i:i + pedaco]))
        hs = cabeca.norm_hidden(cabeca.hidden_embd(h[i:i + pedaco])).unsqueeze(1).expand(-1, ruido.shape[1], -1)
        for bloco in cabeca.mlp_blocks:
            ne = bloco(ne, hs)
        saidas.append(cabeca.final_layer(ne))
    return torch.cat(saidas)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--saida", required=True)
    ap.add_argument("--modelos", nargs="+", default=["m", "xl"])
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--rapido", action="store_true", help="2 documentos, só M")
    args = ap.parse_args()
    if args.rapido and args.modelos == ["m", "xl"]:
        args.modelos = ["m"]
    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = carregar_tokenizer("m")
    itens, h_pos = carregar_conferido(tok)
    if args.rapido:
        itens = itens[:2]
    res, meta_mod = {}, {}
    for nome in args.modelos:
        t1 = time.time()
        modelo = carregar_calm(nome, device=dev)
        cab, ae = modelo.generative_head, modelo.ae_model
        D = modelo.config.latent_size
        t_carga = time.time() - t1
        linhas = []
        for item in itens:
            ids = torch.tensor([item["ids"]], device=dev)
            h = estados_ocultos(modelo, ids)[0].float()
            js = item["posicoes"]
            g = torch.Generator(device=dev).manual_seed(7000 + item["doc"])
            ruido = torch.rand((len(js), args.n, cab.noise_size), generator=g, device=dev) - 0.5
            X = amostrar_cabeca(cab, h[[j - 1 for j in js]], ruido).float()
            T = decodificar_argmax(ae, X.reshape(-1, D), 2000).reshape(len(js), args.n, 4).cpu().tolist()
            for j, est, t in zip(js, item["estratos"], T):
                linhas.append({"doc": item["doc"], "j": j, "estrato": est, "blocos": t})
        meta_mod[nome] = {"segundos_carga": t_carga, "segundos": time.time() - t1, "revisao": revisao_checkpoint(nome)}
        res[nome] = linhas
        print(f"{nome}: {len(linhas)} posições ({time.time() - t1:.0f}s)", flush=True)
        del modelo, cab, ae
        if dev == "cuda":
            torch.cuda.empty_cache()
    salvar_json(Path(args.saida), {
        "meta": metadados("r4 C-vazamento-reverso: amostras decodificadas do CALM (M, XL) nas 500 posições",
                          dispositivo=dev, segundos_total=time.time() - t0, por_modelo=meta_mod,
                          revisao_hf={"autoencoder": revisao_checkpoint("autoencoder")},
                          pico_memoria_gpu_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2) if dev == "cuda" else None),
        "config": {**vars(args), "precisao": "fp32", "sha256_posicoes": h_pos,
                   "ruido": "gerador cuda semeado em 7000 + doc: rand(P,n,noise)−0,5; igual para M e XL"},
        "resultado": res})
    print("salvo em", args.saida, f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
