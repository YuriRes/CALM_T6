"""E5 (diagnóstico): quanto da saída da cabeça vem do contexto e quanto vem do ruído?

A cabeça do CALM é uma rede geradora implícita, z = g(h, ε), com ε ~ U(−0,5; 0,5)^64 (como o
gerador de uma GAN, Bishop §17.1, mas treinada com o energy score). No E1c, com a mesma
semente, prompts diferentes começaram a continuação com as mesmas palavras ("consolidated to…").
Hipótese: parte do efeito do ruído é a MESMA para todo contexto.

Desenho: P contextos verdadeiros (estados ocultos h do WikiText-103, teste) × S ruídos fixos ε,
todas as combinações: z[p, s] = g(h_p, ε_s).
- Latente: decomposição da soma de quadrados de uma ANOVA de dois fatores sem repetição,
  z[p, s] = μ + a_p + b_s + e_ps. a_p é o efeito do contexto, b_s o efeito do ruído igual para
  todos os contextos, e_ps a interação (o ruído agindo de modo diferente em cada contexto).
- Escala: a variância por vetor de cada parte, ao lado de E[Σ σ²] do posterior do VAE nos blocos
  verdadeiros. O alvo da cabeça é z = μ + σ·ε, e esse σ·ε é quase igual em todo contexto; a parte
  do ruído "igual para todos" que couber nele é inofensiva (o decoder ignora ruído desse tamanho,
  E1b).
- Tokens: probabilidade de o 1º token (e o bloco inteiro) coincidir entre duas células com
  (i) o mesmo contexto e ruídos diferentes, (ii) o mesmo ruído e contextos diferentes, e
  (iii) contexto e ruído diferentes (linha de base).

Uso: python experiments/e05_amostragem/diagnostico_ruido.py [--contextos 64] [--ruidos 64]
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import torch

from calm_t6.amostragem import cabeca_com_ruido
from calm_t6.brier import decodificar_argmax, estados_ocultos
from calm_t6.data import blocos_wikitext
from calm_t6.paths import RESULTADOS
from calm_t6.registro import metadados, salvar_json
from calm_t6.upstream import carregar_calm, carregar_tokenizer, revisao_checkpoint

BLOCK_SIZE = 8192
N_BLOCOS = 8            # contextos tirados dos primeiros N_BLOCOS blocos, o mesmo número de cada


def concordancia(t: np.ndarray) -> dict:
    """t: (P, S) rótulos (inteiros). Probabilidade de coincidência entre pares de células."""
    p, s = t.shape
    mesmo_contexto = np.mean([(t[i][:, None] == t[i][None, :]).sum() - s for i in range(p)]) / (s * (s - 1))
    mesmo_ruido = np.mean([(t[:, j][:, None] == t[:, j][None, :]).sum() - p for j in range(s)]) / (p * (p - 1))
    plano = t.reshape(-1)
    iguais = (plano[:, None] == plano[None, :])
    total_iguais = iguais.sum() - plano.size
    iguais_linha = sum((t[i][:, None] == t[i][None, :]).sum() - s for i in range(p))
    iguais_coluna = sum((t[:, j][:, None] == t[:, j][None, :]).sum() - p for j in range(s))
    n_pares_base = p * s * (p - 1) * (s - 1)
    base = (total_iguais - iguais_linha - iguais_coluna) / n_pares_base
    return {"mesmo_contexto_ruidos_diferentes": float(mesmo_contexto),
            "mesmo_ruido_contextos_diferentes": float(mesmo_ruido),
            "contexto_e_ruido_diferentes": float(base)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--modelo", default="m")
    parser.add_argument("--contextos", type=int, default=64)
    parser.add_argument("--ruidos", type=int, default=64)
    parser.add_argument("--semente", type=int, default=0)
    args = parser.parse_args()
    inicio = time.time()
    if args.contextos % N_BLOCOS:
        raise SystemExit(f"--contextos precisa ser múltiplo de {N_BLOCOS}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if device == "cuda" else torch.no_grad()
    tokenizer = carregar_tokenizer(args.modelo)
    modelo = carregar_calm(args.modelo, device=device)
    cabeca, ae = modelo.generative_head, modelo.ae_model
    blocos = blocos_wikitext(tokenizer, BLOCK_SIZE)
    rng = np.random.default_rng(args.semente)

    hs, alvos = [], []
    k = modelo.patch_size
    for b in range(N_BLOCOS):
        with ctx, torch.no_grad():
            h = estados_ocultos(modelo, blocos[b:b + 1].to(device))[0]          # (L/K − 1, H)
        posicoes = np.sort(rng.choice(h.shape[0], size=args.contextos // N_BLOCOS, replace=False))
        hs.append(h[torch.as_tensor(posicoes, device=device)])
        alvos += [blocos[b, (j + 1) * k:(j + 2) * k] for j in posicoes]   # o bloco que h_j prevê
    h = torch.cat(hs)                                                        # (P, H)
    with torch.no_grad():
        log_dp = ae.encoder(input_ids=torch.stack(alvos).to(device)).float()[:, 0].chunk(2, dim=-1)[1]
    variancia_posterior = float((2 * log_dp).exp().sum(dim=-1).mean())      # E Σ_d σ_d² dos alvos

    gerador = torch.Generator(device=device).manual_seed(args.semente)
    ruido = torch.rand((args.ruidos, cabeca.noise_size), generator=gerador, device=device, dtype=h.dtype) - 0.5
    p, s = h.shape[0], ruido.shape[0]
    with ctx, torch.no_grad():
        z = cabeca_com_ruido(cabeca, h.repeat_interleave(s, dim=0), ruido.repeat(p, 1))  # (P·S, latente)
        tokens = decodificar_argmax(ae, z).view(p, s, -1).cpu().numpy()
    z = z.float().view(p, s, -1).cpu().numpy()

    mu = z.mean(axis=(0, 1))
    a = z.mean(axis=1) - mu                                                  # (P, d) efeito do contexto
    b = z.mean(axis=0) - mu                                                  # (S, d) efeito do ruído
    e = z - mu - a[:, None, :] - b[None, :, :]
    ss = {"contexto": float(s * (a ** 2).sum()), "ruido_igual_para_todos": float(p * (b ** 2).sum()),
          "interacao": float((e ** 2).sum())}
    total = float(((z - mu) ** 2).sum())
    fracoes = {chave: v / total for chave, v in ss.items()}
    por_vetor = {"total": total / (p * s), **{chave: v / (p * s) for chave, v in ss.items()},
                 "posterior_do_vae_nos_alvos": variancia_posterior}

    primeiro = tokens[:, :, 0]
    _, bloco_id = np.unique(tokens.reshape(p * s, -1), axis=0, return_inverse=True)
    resultado = {
        "latente_fracao_da_variancia": fracoes,
        "latente_variancia_por_vetor": por_vetor,
        "concordancia_1o_token": concordancia(primeiro),
        "concordancia_bloco": concordancia(bloco_id.reshape(p, s)),
        "exemplos_mesmo_ruido": {
            f"ruido_{j}": [tokenizer.decode(tokens[i, j]) for i in range(min(p, 8))] for j in range(3)},
    }
    for chave in ("latente_fracao_da_variancia", "latente_variancia_por_vetor", "concordancia_1o_token",
                  "concordancia_bloco"):
        print(chave, {k: round(v, 4) for k, v in resultado[chave].items()})

    meta = metadados("E5: diagnóstico ruído × contexto da cabeça geradora",
                     revisao_hf={"modelo": revisao_checkpoint(args.modelo),
                                 "autoencoder": revisao_checkpoint("autoencoder")},
                     dispositivo=device, segundos_total=time.time() - inicio)
    config = {**vars(args), "block_size": BLOCK_SIZE, "n_blocos": N_BLOCOS,
              "contextos": f"{args.contextos // N_BLOCOS} posições por bloco nos {N_BLOCOS} primeiros blocos, "
                           f"sem reposição, numpy.default_rng(semente), estados ocultos com o contexto verdadeiro",
              "ruidos": "torch.Generator(semente), U(−0,5; 0,5)^noise_size, os mesmos para todos os contextos",
              "decodificacao": "argmax do decoder do autoencoder", "pesos": "fp32",
              "calculo": "autocast bf16" if device == "cuda" else "fp32"}
    salvar_json(RESULTADOS / "e05_amostragem" / "diagnostico_ruido.json",
                {"meta": meta, "config": config, "resultado": resultado})
    print(f"salvo ({time.time() - inicio:.0f} s)")


if __name__ == "__main__":
    main()
