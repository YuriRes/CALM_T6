"""E1b: o autoencoder reconstrói os blocos de 4 tokens? Quão robusto é o espaço latente?

Bishop §19.1 (autoencoders); §19.1.4 (denoising: zerar entradas ao acaso, que é o que o
CALM faz com 15% dos tokens no treino); §19.2 (VAE: z = μ + σ·ε, reparametrização §19.2.2,
termo KL com o prior N(0, I)). O paper relata > 99,9% de acerto por token e argumenta que o
espaço latente precisa tolerar pequenos erros de previsão, porque o modelo de linguagem
nunca acerta o vetor exato.

Mede no WikiText-103 (teste), com o autoencoder publicado:
  * decodificar μ (determinístico) e z = μ + σ·ε (o alvo que o CALM aprende a prever);
  * decodificar μ + s·ε, ε ~ N(0, I), para vários s: curva de robustez;
  * estatísticas de σ e de μ, para dar escala ao ruído.

Uso: python experiments/e01_piloto/reconstrucao_ae.py
"""

from __future__ import annotations

import time

import matplotlib.pyplot as plt
import torch
from transformers import set_seed

from calm_t6.brier import decodificar_argmax
from calm_t6.data import blocos_wikitext
from calm_t6.paths import RESULTADOS
from calm_t6.plot_style import CORES, TINTA_2, aplicar_estilo
from calm_t6.registro import metadados, salvar_json
from calm_t6.upstream import carregar_autoencoder, carregar_tokenizer, revisao_checkpoint

RUIDOS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0, 1.5]
SEMENTE = 0
BLOCK_SIZE = 8192


@torch.no_grad()
def acuracias(ae, z: torch.Tensor, alvo: torch.Tensor) -> tuple[float, float]:
    pred = decodificar_argmax(ae, z)
    certos = pred == alvo
    return float(certos.float().mean()), float(certos.all(dim=-1).float().mean())


def main() -> None:
    inicio = time.time()
    set_seed(SEMENTE)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = carregar_tokenizer("m")
    blocos = blocos_wikitext(tokenizer, BLOCK_SIZE)
    ae = carregar_autoencoder(device=device)
    k = ae.patch_size
    amarrado = ae.decoder.lm_head_weight is ae.encoder.embed_tokens.weight
    iguais = bool(torch.equal(ae.decoder.lm_head_weight, ae.encoder.embed_tokens.weight))

    medias, log_dps = [], []
    with torch.no_grad():
        for i in range(blocos.shape[0]):
            latente = ae.encoder(input_ids=blocos[i:i + 1].to(device))[0]  # (2048, 2·128)
            media, log_dp = torch.chunk(latente, 2, dim=-1)
            medias.append(media)
            log_dps.append(log_dp)
    mu = torch.cat(medias)
    sigma = torch.cat(log_dps).exp()
    alvo = blocos.reshape(-1, k).to(device)

    resultados = {"posterior_z=mu+sigma*eps": acuracias(ae, mu + sigma * torch.randn_like(mu), alvo)}
    curva = []
    for s in RUIDOS:
        token, bloco = acuracias(ae, mu + s * torch.randn_like(mu), alvo)
        curva.append({"ruido": s, "acuracia_token": token, "acuracia_bloco": bloco})
        print(f"ruído s = {s:<4}: acerto por token {100 * token:.3f}% | bloco inteiro {100 * bloco:.3f}%")
    token_post, bloco_post = resultados["posterior_z=mu+sigma*eps"]
    print(f"z = μ + σ·ε (posterior): token {100 * token_post:.3f}% | bloco {100 * bloco_post:.3f}%")

    estatisticas = {
        "n_blocos_de_4_tokens": int(alvo.shape[0]),
        "sigma_media": float(sigma.mean()), "sigma_mediana": float(sigma.median()),
        "mu_dp_por_dimensao_media": float(mu.std(dim=0).mean()),
        "norma_mu_media": float(mu.norm(dim=-1).mean()),
        "lm_head_amarrado_ao_embedding": amarrado, "lm_head_igual_ao_embedding": iguais,
        "parametros_unicos": sum(p.numel() for p in ae.parameters()),
    }
    print(estatisticas)

    saida = RESULTADOS / "e01_piloto"
    meta = metadados("E1b: reconstrução e robustez do autoencoder do CALM",
                     revisao_hf={"autoencoder": revisao_checkpoint("autoencoder")}, dispositivo=device,
                     segundos_total=time.time() - inicio)
    config = {
        "semente": SEMENTE,
        "dados": f"WikiText-103 teste, mesmos blocos de {BLOCK_SIZE} tokens do E1 ({blocos.shape[0]} blocos), "
                 "cortados em blocos de K = 4 tokens",
        "pesos": "fp32 (sem autocast)",
        "encoder": "devolve (μ, log σ) para cada bloco de 4 tokens; sem máscara de tokens nem dropout (modo eval)",
        "decodificacao": "argmax do decoder, em pedaços de 512 vetores",
        "posterior": "z = μ + σ·ε, ε ~ N(0, I): o alvo que o CALM aprende a prever",
        "ruidos_s": RUIDOS,
        "curva": "z = μ + s·ε, ε ~ N(0, I), um sorteio por bloco para cada s",
        "metricas": "acerto por token e acerto do bloco de 4 tokens inteiro",
    }
    salvar_json(saida / "reconstrucao_ae.json",
                {"meta": meta, "config": config,
                 "posterior": {"acuracia_token": token_post, "acuracia_bloco": bloco_post}, "curva_ruido": curva,
                 "estatisticas": estatisticas})

    aplicar_estilo()
    fig, ax = plt.subplots(figsize=(7, 4.2))
    x = [c["ruido"] for c in curva]
    ax.plot(x, [100 * c["acuracia_token"] for c in curva], color=CORES["azul"], marker="o", markersize=5,
            label="acerto por token")
    ax.plot(x, [100 * c["acuracia_bloco"] for c in curva], color=CORES["laranja"], marker="o", markersize=5,
            label="bloco de 4 tokens inteiro")
    ax.axvline(estatisticas["sigma_media"], color=TINTA_2, linestyle=":", linewidth=1.2)
    ax.text(estatisticas["sigma_media"] + 0.02, 5, f"σ médio do\nposterior = {estatisticas['sigma_media']:.2f}",
            color=TINTA_2, fontsize=9)
    ax.set_xlabel("desvio-padrão s do ruído somado a μ (z = μ + s·ε)")
    ax.set_ylabel("acurácia de reconstrução (%)")
    ax.set_ylim(0, 102)
    ax.set_title("Autoencoder do CALM: reconstrução sob ruído no latente (WikiText-103, teste)", loc="left")
    ax.legend(loc="lower left")
    fig.savefig(saida / "reconstrucao_ae.png")
    plt.close(fig)
    print(f"salvo em {saida}")


if __name__ == "__main__":
    main()
