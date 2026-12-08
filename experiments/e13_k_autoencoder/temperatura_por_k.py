"""E13b: mesmo com um modelo perfeito, a temperatura em lote do CALM funcionaria para cada K?

A temperatura T = 1/n do CALM (código oficial) precisa que n das N amostras do próximo bloco de K
tokens sejam IGUAIS (rejeição, Bishop §14.1.3; E0.3). A chance de duas amostras coincidirem é a
probabilidade de colisão Σ_x p(x)², e ela cai depressa quando o bloco cresce. No E1d, com o CALM-M
(K = 4), 67% das posições não tinham nenhuma repetição entre 200 amostras. Parte disso é do modelo,
parte é do próprio K. Aqui separamos as duas partes.

Um LM discreto (Pythia-410M, treinado no mesmo corpus do CALM) faz o papel da distribuição
"verdadeira" dos blocos: suas amostras dos K tokens seguintes são amostras exatas de
p(x_1, …, x_K | contexto). Os prefixos de uma amostra de 16 tokens servem para todo K ≤ 16.

Medidas por K, em posições do WikiText-103 (teste):
- fração das posições em que algum bloco aparece ≥ 2 vezes entre N = 200 amostras (T = 1/2
  possível) e ≥ 3 vezes (T = 1/3);
- blocos distintos entre as N amostras;
- probabilidade de colisão estimada sem viés com N = 1000: Σ c(c − 1) / (N(N − 1)). É a taxa de
  aceitação de um par na rejeição exata para T = 1/2;
- o bloco verdadeiro aparece entre as 200 amostras? acerto médio do 1º token (comparáveis ao E1d).

Uso: python experiments/e13_k_autoencoder/temperatura_por_k.py
"""

from __future__ import annotations

import json
import time
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from calm_t6.paths import RESULTADOS, WIKITEXT_TESTE
from calm_t6.plot_style import CORES, TINTA, TINTA_2, aplicar_estilo
from calm_t6.registro import metadados, salvar_json
from calm_t6.upstream import caminho_checkpoint, revisao_checkpoint

KS = [1, 2, 3, 4, 6, 8, 12, 16]
CONTEXTO = 128
N_POSICOES = 256
N_AMOSTRAS = 1000
N_PEQUENO = 200            # o padrão do código oficial
LOTE = 50                  # com 100, o cache de K/V passou da VRAM de 6 GB e vazou para a RAM (12× mais lento)
FRACAO_VRAM = 0.8          # acima disso o PyTorch dá OOM em vez de vazar para a memória compartilhada
SEMENTE = 0
SAIDA = RESULTADOS / "e13_k_autoencoder"
E1D = RESULTADOS / "e01_piloto" / "diagnostico_temperatura_m.json"


@torch.no_grad()
def amostrar(lm, contexto: torch.Tensor, n: int, passos: int, gerador) -> torch.Tensor:
    """n amostras de `passos` tokens depois do contexto (1, C), com o cache do contexto reaproveitado."""
    saida = lm(contexto, use_cache=True)
    cache, logits0 = saida.past_key_values, saida.logits[0, -1].float()
    blocos = []
    for i in range(0, n, LOTE):
        b = min(LOTE, n - i)
        cache_b = tuple((k.expand(b, -1, -1, -1), v.expand(b, -1, -1, -1)) for k, v in cache)
        tok = torch.multinomial(logits0.softmax(-1), b, replacement=True, generator=gerador)[:, None]
        seq = [tok]
        for _ in range(passos - 1):
            out = lm(tok, past_key_values=cache_b, use_cache=True)
            cache_b = out.past_key_values
            tok = torch.multinomial(out.logits[:, -1].float().softmax(-1), 1, generator=gerador)
            seq.append(tok)
        blocos.append(torch.cat(seq, dim=1))
    return torch.cat(blocos).cpu()


def medidas(amostras: np.ndarray, verdade: np.ndarray, k: int) -> dict:
    blocos = [tuple(a[:k]) for a in amostras]
    pequeno = Counter(blocos[:N_PEQUENO])
    grande = Counter(blocos)
    n = len(blocos)
    return {"max_200": max(pequeno.values()), "distintos_200": len(pequeno),
            "max_1000": max(grande.values()), "distintos_1000": len(grande),
            "colisao": sum(c * (c - 1) for c in grande.values()) / (n * (n - 1)),
            "verdadeiro_entre_200": tuple(verdade[:k]) in pequeno}


def figura(resumo: dict, calm: dict | None, caminho) -> None:
    aplicar_estilo()
    ks = [int(k) for k in resumo]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
    a1.plot(ks, [100 * resumo[str(k)]["t2_possivel_200"] for k in ks], "o-", color=CORES["azul"],
            label="T = 1/2 possível (≥ 2 iguais)")
    a1.plot(ks, [100 * resumo[str(k)]["t3_possivel_200"] for k in ks], "o-", color=CORES["laranja"],
            label="T = 1/3 possível (≥ 3 iguais)")
    a1.plot(ks, [100 * resumo[str(k)]["t2_possivel_1000"] for k in ks], "o--", color=CORES["azul"], alpha=0.45,
            mfc="white", label="T = 1/2 com N = 1000")
    if calm:
        a1.plot([4], [100 * calm["t2"]], "D", color=TINTA, ms=8, label="CALM-M real, K = 4, T = 1/2 (E1d)")
        a1.plot([4], [100 * calm["t3"]], "D", color=TINTA, ms=8, mfc="white", label="CALM-M real, K = 4, T = 1/3")
    a1.set_xscale("log", base=2)
    a1.set_xticks(ks, [str(k) for k in ks])
    a1.set_ylim(0, 102)
    a1.set_xlabel("K (tokens por bloco)")
    a1.set_ylabel("posições (%)")
    a1.set_title("Com N = 200 amostras, a temperatura atua em…", loc="left")
    a1.legend(loc="lower left", fontsize=8)
    a2.plot(ks, [resumo[str(k)]["colisao_media"] for k in ks], "o-", color=CORES["azul"])
    a2.set_xscale("log", base=2)
    a2.set_yscale("log")
    a2.set_xticks(ks, [str(k) for k in ks])
    a2.set_xlabel("K (tokens por bloco)")
    a2.set_ylabel("P(duas amostras iguais), média das posições")
    a2.set_title("Probabilidade de colisão Σ p(x)²", loc="left")
    fig.suptitle("E13b: o K e a temperatura do CALM, com o Pythia-410M como modelo \"perfeito\" dos blocos",
                 x=0.02, ha="left", fontsize=11, fontweight="bold")
    fig.text(0.02, -0.03, f"{N_POSICOES} posições do WikiText-103 (teste), contexto de {CONTEXTO} tokens; "
             f"colisão estimada com N = {N_AMOSTRAS}.", color=TINTA_2, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(caminho)
    plt.close(fig)


def main() -> None:
    inicio = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(FRACAO_VRAM)
    pasta = caminho_checkpoint("pythia")
    tok = AutoTokenizer.from_pretrained(str(pasta))
    lm = AutoModelForCausalLM.from_pretrained(str(pasta), torch_dtype=dtype).to(device).eval()

    documentos = [json.loads(l)["text"] for l in WIKITEXT_TESTE.read_text(encoding="utf-8").splitlines()]
    tokens = np.concatenate([np.asarray(tok(d).input_ids + [tok.eos_token_id]) for d in documentos])
    rng = np.random.default_rng(SEMENTE)
    posicoes = np.sort(rng.choice(np.arange(CONTEXTO, len(tokens) - max(KS)), size=N_POSICOES, replace=False))
    gerador = torch.Generator(device=device).manual_seed(SEMENTE)

    por_posicao = {k: [] for k in KS}
    acerto_1o = []
    for i, p in enumerate(posicoes):
        contexto = torch.as_tensor(tokens[p - CONTEXTO:p], device=device)[None]
        amostras = amostrar(lm, contexto, N_AMOSTRAS, max(KS), gerador).numpy()
        verdade = tokens[p:p + max(KS)]
        acerto_1o.append(float((amostras[:, 0] == verdade[0]).mean()))
        for k in KS:
            por_posicao[k].append(medidas(amostras, verdade, k))
        if (i + 1) % 32 == 0:
            print(f"  {i + 1}/{N_POSICOES} posições ({(time.time() - inicio) / 60:.1f} min)", flush=True)

    resumo = {}
    for k in KS:
        m = por_posicao[k]
        resumo[str(k)] = {
            "t2_possivel_200": float(np.mean([x["max_200"] >= 2 for x in m])),
            "t3_possivel_200": float(np.mean([x["max_200"] >= 3 for x in m])),
            "t2_possivel_1000": float(np.mean([x["max_1000"] >= 2 for x in m])),
            "todas_diferentes_200": float(np.mean([x["max_200"] == 1 for x in m])),
            "distintos_200_media": float(np.mean([x["distintos_200"] for x in m])),
            "distintos_1000_media": float(np.mean([x["distintos_1000"] for x in m])),
            "colisao_media": float(np.mean([x["colisao"] for x in m])),
            "colisao_mediana": float(np.median([x["colisao"] for x in m])),
            "verdadeiro_entre_200": float(np.mean([x["verdadeiro_entre_200"] for x in m])),
        }
        print(f"K = {k:>2}: T = 1/2 possível em {100 * resumo[str(k)]['t2_possivel_200']:.1f}% | "
              f"T = 1/3 em {100 * resumo[str(k)]['t3_possivel_200']:.1f}% | colisão {resumo[str(k)]['colisao_media']:.4f}")
    calm = None
    if E1D.exists():
        r = json.loads(E1D.read_text(encoding="utf-8"))["resultado"]["N=200"]
        calm = {"t2": r["fracao_posicoes_com_repeticao>=2 (T=1/2 possivel)"],
                "t3": r["fracao_posicoes_com_repeticao>=3 (T=1/3 possivel)"],
                "blocos_distintos_media": r["blocos_distintos_media"],
                "verdadeiro_entre_200": r["fracao_bloco_verdadeiro_entre_as_amostras"],
                "acerto_1o_token": r["acerto_medio_1o_token"]}

    meta = metadados("E13b: K e a temperatura em lote, com um LM discreto como distribuição dos blocos",
                     revisao_hf={"pythia": revisao_checkpoint("pythia")}, dispositivo=device,
                     segundos_total=time.time() - inicio)
    config = {"ks": KS, "contexto": CONTEXTO, "n_posicoes": N_POSICOES, "n_amostras": N_AMOSTRAS,
              "n_pequeno": N_PEQUENO, "semente": SEMENTE, "lote": LOTE,
              "dados": "WikiText-103 teste, documentos tokenizados pelo Pythia e concatenados com <|endoftext|>; "
                       "posições sorteadas sem reposição com numpy.default_rng(semente)",
              "amostragem": "softmax com T = 1, sem top-k/top-p; cache do contexto reaproveitado; prefixos de uma "
                            f"amostra de {max(KS)} tokens dão as amostras de cada K",
              "pesos_e_calculo": str(dtype).replace("torch.", ""), "softmax": "fp32",
              "comparacao": "CALM-M (K = 4) do E1d, com contexto completo (não é o mesmo contexto)"}
    salvar_json(SAIDA / "temperatura_por_k.json",
                {"meta": meta, "config": config, "por_k": resumo, "acerto_1o_token": float(np.mean(acerto_1o)),
                 "calm_m_e1d": calm})
    figura(resumo, calm, SAIDA / "temperatura_por_k.png")
    print(f"acerto médio do 1º token: {100 * np.mean(acerto_1o):.1f}%; salvo ({(time.time() - inicio) / 60:.1f} min)")


if __name__ == "__main__":
    main()
