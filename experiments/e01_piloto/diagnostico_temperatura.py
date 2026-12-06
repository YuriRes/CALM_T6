"""E1d: a temperatura do CALM funciona com o checkpoint real?

O generate() oficial usa uma aproximação em lote da amostragem por rejeição
(models/modeling_calm.py::temperature_sampling): sorteia N = 200 vetores, decodifica cada
um num bloco de 4 tokens e, para T = 1/n, escolhe entre os blocos que apareceram >= n vezes
(peso C(contagem, n)). Se nenhum bloco aparece n vezes, tenta n−1, n−2, … até n = 1, que é
escolher uma das N amostras ao acaso: na prática, T = 1.

Este diagnóstico mede, em posições do WikiText-103 (teste) com o contexto verdadeiro:
  * quantos blocos distintos aparecem em N amostras;
  * a maior contagem de um mesmo bloco (>= 2 permite T = 1/2; >= 3 permite T = 1/3);
  * se o bloco verdadeiro aparece entre as amostras, e o acerto do 1º token.
Ligação com a teoria: E0.3 (custo n / Σ p^n da rejeição) e Bishop §14.1.3.

Uso: python experiments/e01_piloto/diagnostico_temperatura.py [--posicoes 512] [--n-amostras 200]
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import torch
from transformers import set_seed

from calm_t6.brier import decodificar_argmax, estados_ocultos
from calm_t6.data import blocos_wikitext
from calm_t6.paths import RESULTADOS
from calm_t6.registro import metadados, salvar_json
from calm_t6.upstream import carregar_calm, carregar_tokenizer, revisao_checkpoint

BLOCK_SIZE = 8192


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--modelo", default="m")
    parser.add_argument("--posicoes", type=int, default=512, help="posições sorteadas no conjunto de teste")
    parser.add_argument("--n-amostras", type=int, nargs="+", default=[200, 1000])
    parser.add_argument("--semente", type=int, default=0)
    args = parser.parse_args()
    inicio = time.time()
    set_seed(args.semente)

    tokenizer = carregar_tokenizer(args.modelo)
    blocos = blocos_wikitext(tokenizer, BLOCK_SIZE)
    modelo = carregar_calm(args.modelo)
    k = modelo.patch_size
    ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16)

    # Estados ocultos com o contexto verdadeiro (como na avaliação) e posições sorteadas.
    rng = np.random.default_rng(args.semente)
    por_bloco = int(np.ceil(args.posicoes / blocos.shape[0]))
    hs, alvos = [], []
    with torch.no_grad(), ctx:
        for b in range(blocos.shape[0]):
            ids = blocos[b:b + 1].cuda()
            h = estados_ocultos(modelo, ids)[0]                         # (2047, H)
            pos = rng.choice(h.shape[0], size=por_bloco, replace=False)
            hs.append(h[pos].float())
            alvos.append(ids[0, k:].reshape(-1, k)[pos])
    hs, alvos = torch.cat(hs)[:args.posicoes], torch.cat(alvos)[:args.posicoes]

    resultado = {}
    for n_amostras in args.n_amostras:
        distintos, maior, verdadeiro_aparece, acerto_1o = [], [], [], []
        with torch.no_grad(), ctx:
            for i in range(hs.shape[0]):
                z = modelo.generative_head.sample(hs[i:i + 1].expand(n_amostras, -1).contiguous())
                blocos_amostrados = decodificar_argmax(modelo.ae_model, z)          # (N, 4)
                unicos, contagens = torch.unique(blocos_amostrados, dim=0, return_counts=True)
                distintos.append(unicos.shape[0])
                maior.append(int(contagens.max()))
                verdadeiro_aparece.append(bool((blocos_amostrados == alvos[i]).all(dim=-1).any()))
                acerto_1o.append(float((blocos_amostrados[:, 0] == alvos[i, 0]).float().mean()))
        maior = np.array(maior)
        resumo = {
            "blocos_distintos_media": float(np.mean(distintos)),
            "fracao_todos_distintos": float(np.mean(np.array(distintos) == n_amostras)),
            "fracao_posicoes_com_repeticao>=2 (T=1/2 possivel)": float(np.mean(maior >= 2)),
            "fracao_posicoes_com_repeticao>=3 (T=1/3 possivel)": float(np.mean(maior >= 3)),
            "maior_contagem_mediana": float(np.median(maior)),
            "fracao_bloco_verdadeiro_entre_as_amostras": float(np.mean(verdadeiro_aparece)),
            "acerto_medio_1o_token": float(np.mean(acerto_1o)),
        }
        resultado[f"N={n_amostras}"] = resumo
        print(f"N = {n_amostras}:")
        for chave, valor in resumo.items():
            print(f"   {chave}: {valor:.3f}")

    meta = metadados("E1d: a temperatura do CALM funciona com o checkpoint real?",
                     revisao_hf={"modelo": revisao_checkpoint(args.modelo),
                                 "autoencoder": revisao_checkpoint("autoencoder")},
                     dispositivo="cuda", segundos_total=time.time() - inicio)
    config = {
        **vars(args),
        "posicoes_usadas": int(hs.shape[0]),
        "sorteio_das_posicoes": f"{por_bloco} posições por bloco de teste, sem reposição, numpy "
                                f"default_rng(semente); depois corta nas primeiras --posicoes",
        "dados": f"WikiText-103 teste, blocos de {BLOCK_SIZE} tokens como no E1, com o contexto verdadeiro",
        "pesos": "fp32", "calculo": "autocast bf16",
        "amostragem": "N vetores da cabeça geradora para o mesmo h (T = 1), decodificados por argmax em "
                      "blocos de 4 tokens",
        "leitura": "T = 1/n só é possível numa posição se algum bloco aparece >= n vezes entre as N amostras; "
                   "senão o temperature_sampling oficial cai para n menor (ver E0.3)",
    }
    saida = RESULTADOS / "e01_piloto" / f"diagnostico_temperatura_{args.modelo}.json"
    salvar_json(saida, {"meta": meta, "config": config, "resultado": resultado})
    print(f"salvo em {saida}")


if __name__ == "__main__":
    main()
