"""[backlog bk_cobertura-escala-3000] Cópia de rodada4/r4_E-cobertura-escala-holdout/rodar.py. Mudanças: posições =
3000 de posicoes_bk_cob.json (posicoes_bk.carregar, sha256 conferido; disjuntas das 610 do holdout, da R3 e do pool do
bk_vazamento), documentos do teste E da validação; curva de cobertura empírica por prefixo das N=2000 amostras
(cob_prefixo, n ∈ NS) gravada por posição; timebox padrão 100 min; os docs são ordenados
alternando teste/validação para um eventual corte por timebox não tirar só a validação.

r4_E-cobertura-escala-holdout (rodada 4, N1, Spark): CALM M/L/XL nas 610 posições holdout, N = 2000 amostras da cabeça, fp32.

Por posição e modelo: acc_bloco (p_true), acc_tok por k, colisão conjunta c4, marginais c_k, c4 do produto de marginais
(colunas embaralhadas), nº de blocos distintos. Ruído uniforme do gerador cuda semeado em `doc` (igual entre M, L e XL);
permutação do braço embaralhado semeada em 500000 + doc. Posições de posicoes_holdout.py (hash conferido).
Timebox: cada modelo tem (timebox − cargas estimadas)/nº de modelos para as posições; se estourar, corta POSIÇÕES (docs em
ordem fixa), nunca modelos. Grava o JSON depois de cada modelo.
Uso: python3 rodar.py --saida X.json [--modelos m l xl] [--rapido] [--n 2000] [--timebox-min 10]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
from posicoes_bk import carregar  # noqa: E402

from calm_t6.brier import decodificar_argmax, estados_ocultos  # noqa: E402
from calm_t6.registro import metadados, salvar_json  # noqa: E402
from calm_t6.upstream import carregar_calm, carregar_tokenizer, revisao_checkpoint  # noqa: E402

CARGA_EST = {"m": 30, "l": 45, "xl": 70}
NS = (2, 8, 32, 64, 128, 512, 2000)


@torch.no_grad()
def amostrar_cabeca(cabeca, h, ruido, pedaco=8):
    """Igual a MLPGenerator.sample, com ruído dado (cópia do r3_C). h (P, H), ruido (P, N, r) -> (P, N, D)."""
    saidas = []
    for i in range(0, h.shape[0], pedaco):
        ne = cabeca.norm_noise(cabeca.noise_embd(ruido[i:i + pedaco]))
        hs = cabeca.norm_hidden(cabeca.hidden_embd(h[i:i + pedaco])).unsqueeze(1).expand(-1, ruido.shape[1], -1)
        for bloco in cabeca.mlp_blocks:
            ne = bloco(ne, hs)
        saidas.append(cabeca.final_layer(ne))
    return torch.cat(saidas)


def colisao_linhas(t):
    n = t.shape[0]
    _, cont = torch.unique(t, dim=0, return_counts=True)
    cont = cont.double()
    return float((cont * (cont - 1)).sum() / (n * (n - 1)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--saida", required=True)
    ap.add_argument("--modelos", nargs="+", default=["m", "l", "xl"])
    ap.add_argument("--rapido", action="store_true", help="teste: 2 documentos, N = 200, só M")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--timebox-min", type=float, default=100.0)
    ap.add_argument("--pedaco-dec", type=int, default=2000)
    args = ap.parse_args()
    if args.rapido:
        args.n = 200
        args.timebox_min = 10
        if args.modelos == ["m", "l", "xl"]:
            args.modelos = ["m"]
    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = carregar_tokenizer("m")
    itens, hash_pos = carregar(tok, "cob")
    itens = [it for it in itens if it["posicoes"]]
    te, va = [it for it in itens if it["doc"] < 1000], [it for it in itens if it["doc"] >= 1000]
    itens = [x for par in zip(te, va) for x in par] + te[len(va):] + va[len(te):]   # intercala teste/validação
    if args.rapido:
        itens = itens[:2]
    N = args.n
    orc_pos = None
    res = {"modelos": {}}
    meta_mod = {}
    for nome in args.modelos:
        t1 = time.time()
        modelo = carregar_calm(nome, device=dev)          # fp32
        cab, ae = modelo.generative_head, modelo.ae_model
        D = modelo.config.latent_size
        t_carga = time.time() - t1
        # revisor: orçamento dinâmico — o que sobrar de um modelo passa para os seguintes (timebox total inalterado)
        restantes = args.modelos[args.modelos.index(nome):]
        orc_pos = max(30.0, (args.timebox_min * 60 - (time.time() - t0) - sum(CARGA_EST[m] for m in restantes[1:])) / len(restantes))
        t2 = time.time()
        linhas, cortado = [], False
        for item in itens:
            if time.time() - t2 > orc_pos:
                cortado = True
                break
            ids = torch.tensor([item["ids"]], device=dev)
            h = estados_ocultos(modelo, ids)[0].float()
            js = item["posicoes"]
            P = len(js)
            hsel = h[[j - 1 for j in js]]
            y = torch.tensor(np.asarray(item["ids"]).reshape(-1, 4)[js], device=dev)
            g = torch.Generator(device=dev).manual_seed(item["doc"])
            ruido = torch.rand((P, N, cab.noise_size), generator=g, device=dev) - 0.5
            gperm = torch.Generator(device=dev).manual_seed(500000 + item["doc"])
            X = amostrar_cabeca(cab, hsel, ruido).float()
            T = decodificar_argmax(ae, X.reshape(-1, D), args.pedaco_dec).reshape(P, N, 4)
            for i, j in enumerate(js):
                t = T[i]
                ac = t == y[i][None]
                temb = torch.stack([t[torch.randperm(N, generator=gperm, device=dev), k] for k in range(4)], 1)
                linhas.append({"doc": item["doc"], "j": j, "acc_bloco": float(ac.all(-1).float().mean()),
                               "acc_tok_k": [float(v) for v in ac.float().mean(0)],
                               "c4": colisao_linhas(t), "ck": [colisao_linhas(t[:, k:k + 1]) for k in range(4)],
                               "c4_embaralhado": colisao_linhas(temb), "n_blocos_distintos": int(torch.unique(t, dim=0).shape[0]),
                               "cob_prefixo": {str(n): bool(ac[:n].all(-1).any()) for n in NS if n <= N},
                               "bloco_verdadeiro": y[i].tolist()})
        seg = time.time() - t2
        print(f"{nome}: {len(linhas)} posições em {seg:.0f}s (carga {t_carga:.0f}s){' CORTADO' if cortado else ''}", flush=True)
        res["modelos"][nome] = {"por_posicao": linhas, "cortado_timebox": cortado,
                                "resumo": {"posicoes": len(linhas), "acc_bloco": float(np.mean([l["acc_bloco"] for l in linhas])),
                                           "frac_p_zero": float(np.mean([l["acc_bloco"] == 0 for l in linhas]))}}
        meta_mod[nome] = {"segundos_carga": t_carga, "segundos_posicoes": seg, "orcamento_s": orc_pos, "revisao": revisao_checkpoint(nome),
                          "noise_size": cab.noise_size}
        del modelo, cab, ae
        if dev == "cuda":
            torch.cuda.empty_cache()
        salvar_json(Path(args.saida), {
            "meta": metadados("bk_cobertura-escala-3000: CALM M/L/XL em 3000 posições novas (cobertura, c4, c_k, embaralhado)",
                              id="bk_cobertura-escala-3000",
                              revisao_hf={"autoencoder": revisao_checkpoint("autoencoder")}, dispositivo=dev,
                              segundos_total=time.time() - t0, por_modelo=meta_mod,
                              pico_memoria_gpu_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2) if dev == "cuda" else None),
            "config": {**vars(args), "precisao": "fp32", "sha256_posicoes": hash_pos, "orcamento_s_por_modelo": orc_pos,
                       "ruido": "gerador cuda semeado em doc: rand(P,N,noise)−0,5; igual para M, L e XL",
                       "permutacao_produto_marginais": "randperm por coluna, gerador semeado em 500000 + doc",
                       "colisao": "estimador U: Σ n_b(n_b−1) / (N(N−1))",
                       "cob_prefixo": "bloco verdadeiro entre as n primeiras das N amostras (mesmo ruído), n em NS",
                       "ordem_docs": "teste e validação intercalados (corte por timebox corta docs do fim)"},
            "resultado": res})
    print("salvo em", args.saida, f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
