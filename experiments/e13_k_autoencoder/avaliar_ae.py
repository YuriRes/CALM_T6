"""E13: avalia os autoencoders treinados com K diferentes (e o oficial, K = 4) no WikiText-103 (teste).

Para cada K, com os mesmos 35 blocos de 8192 tokens do E1, cortados em blocos de K tokens:
- reconstrução: acerto por token e do bloco inteiro, decodificando μ e z = μ + σ·ε (o alvo que o
  CALM aprende a prever);
- robustez: z = μ + s·ε para vários s, como no E1b. É o que importa para o CALM: a cabeça nunca
  acerta o vetor exato (Bishop §19.2);
- o latente: σ médio, KL por dimensão (sem corte), dimensões ativas (variância de μ entre os
  dados > 0,01);
- os dados: fração de blocos de K tokens que aparecem uma única vez no conjunto de teste (quanto
  maior, mais espalhada a distribuição que a cabeça precisa aprender).

Uso: python experiments/e13_k_autoencoder/avaliar_ae.py
"""

from __future__ import annotations

import json
import re
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
from transformers import set_seed

from calm_t6.data import blocos_wikitext
from calm_t6.paths import CHECKPOINTS, RESULTADOS
from matplotlib.lines import Line2D

from calm_t6.plot_style import CORES, TINTA, TINTA_2, aplicar_estilo
from calm_t6.registro import metadados, salvar_json, salvar_texto
from calm_t6.upstream import carregar_autoencoder, carregar_tokenizer, garantir_upstream, revisao_checkpoint

RUIDOS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0, 1.5]
SEMENTE = 0
BLOCK_SIZE = 8192
LIMIAR_ATIVA = 0.01
PEDACO_TOKENS = 2048
FRACAO_VRAM = 0.8          # acima disso o PyTorch dá OOM em vez de vazar para a RAM
PASTA_E13 = CHECKPOINTS / "e13"
# A cor segue o K (nunca a ordem da lista); rodadas extras do mesmo K usam a mesma cor, pontilhada.
CORES_K = {1: CORES["azul"], 2: CORES["laranja"], 3: CORES["agua"], 4: CORES["amarelo"],
           8: CORES["magenta"], 16: CORES["verde"], 6: CORES["violeta"], 12: CORES["vermelho"]}
# Níveis de ruído da figura-resumo: rampa de um só tom, do escuro (sem ruído) ao claro.
NIVEIS_RESUMO = [(0.0, "sem ruído (μ)", "#0b4a8f"), (0.5, "ruído s = 0,5", "#257de0"),
                 (1.0, "ruído s = 1,0", "#8dbcf0")]
SAIDA = RESULTADOS / "e13_k_autoencoder"


def carregar_treinado(pasta, device):
    garantir_upstream()
    from models.configuration_autoencoder import AutoencoderConfig
    from models.modeling_autoencoder import Autoencoder

    config = AutoencoderConfig.from_pretrained(str(pasta))
    ae = Autoencoder(config)
    ae.load_state_dict(torch.load(pasta / "pesos.pt", map_location="cpu", weights_only=True))
    ae.decoder.lm_head_weight = ae.encoder.embed_tokens.weight
    return ae.to(device).eval()


@torch.no_grad()
def codificar(ae, blocos: torch.Tensor, device) -> tuple[torch.Tensor, torch.Tensor]:
    passo = PEDACO_TOKENS // blocos.shape[1]
    medias, log_dps = [], []
    for i in range(0, len(blocos), passo):
        lat = ae.encoder(input_ids=blocos[i:i + passo].to(device))[:, 0]           # (n, 2·latente)
        m, l = lat.chunk(2, dim=-1)
        medias.append(m)
        log_dps.append(l)
    return torch.cat(medias), torch.cat(log_dps)


@torch.no_grad()
def acertos(ae, z: torch.Tensor, blocos: torch.Tensor, device) -> tuple[float, float]:
    passo = PEDACO_TOKENS // blocos.shape[1]
    token, bloco = 0, 0
    for i in range(0, len(z), passo):
        alvo = blocos[i:i + passo].to(device)
        pred = ae.decoder(latent_states=z[i:i + passo].unsqueeze(1)).argmax(dim=-1).view_as(alvo)
        token += int((pred == alvo).sum())
        bloco += int((pred == alvo).all(dim=-1).sum())
    return token / blocos.numel(), bloco / len(blocos)


def avaliar(nome: str, ae, tokens: torch.Tensor, device) -> dict:
    k = ae.patch_size
    blocos = tokens[: len(tokens) // k * k].view(-1, k)
    set_seed(SEMENTE)
    mu, log_dp = codificar(ae, blocos, device)
    sigma = log_dp.exp()
    token_mu, bloco_mu = acertos(ae, mu, blocos, device)
    token_post, bloco_post = acertos(ae, mu + sigma * torch.randn_like(mu), blocos, device)
    curva = []
    for s in RUIDOS:
        t, b = acertos(ae, mu + s * torch.randn_like(mu), blocos, device)
        curva.append({"ruido": s, "acuracia_token": t, "acuracia_bloco": b})
    kl = 0.5 * (mu ** 2 + sigma ** 2 - 1 - 2 * log_dp)
    _, contagens = np.unique(blocos.numpy(), axis=0, return_counts=True)
    r = {"k": k, "n_blocos": len(blocos),
         "mu": {"acuracia_token": token_mu, "acuracia_bloco": bloco_mu},
         "posterior": {"acuracia_token": token_post, "acuracia_bloco": bloco_post},
         "curva_ruido": curva,
         "sigma_media": float(sigma.mean()),
         "kl_por_dimensao": float(kl.mean()),
         "dimensoes_ativas": int((mu.var(dim=0) > LIMIAR_ATIVA).sum()),
         "blocos_unicos_no_teste": float((contagens == 1).sum() / len(blocos)),
         "blocos_distintos_no_teste": float(len(contagens) / len(blocos))}
    print(f"{nome}: K = {k}, μ {100 * token_mu:.3f}% | posterior {100 * token_post:.3f}% | "
          f"s = 0,5: {100 * curva[RUIDOS.index(0.5)]['acuracia_token']:.2f}% | σ {r['sigma_media']:.3f} | "
          f"ativas {r['dimensoes_ativas']}")
    return r


def rotulo(nome: str, r: dict) -> str:
    if nome == "oficial":
        return "oficial (K = 4, ~900× mais tokens)"
    extra = nome.removeprefix(f"ae_k{r['k']}").strip("_")
    return f"K = {r['k']}" + (f" ({extra})" if extra else "")


def e_extra(nome: str, r: dict) -> bool:
    return nome != "oficial" and nome != f"ae_k{r['k']}"


def figura(resultados: dict, caminho) -> None:
    aplicar_estilo()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 4.2), sharey=True)
    for nome, r in resultados.items():
        x = [c["ruido"] for c in r["curva_ruido"]]
        cor = TINTA if nome == "oficial" else CORES_K.get(r["k"], TINTA_2)
        estilo = dict(color=cor, marker="o", markersize=4.5,
                      ls="--" if nome == "oficial" else (":" if e_extra(nome, r) else "-"))
        rotulo_ = rotulo(nome, r)
        a1.plot(x, [100 * c["acuracia_token"] for c in r["curva_ruido"]], label=rotulo_, **estilo)
        a2.plot(x, [100 * c["acuracia_bloco"] for c in r["curva_ruido"]], label=rotulo_, **estilo)
    a1.set_title("acerto por token", loc="left")
    a2.set_title("acerto do bloco inteiro", loc="left")
    for a in (a1, a2):
        a.set_xlabel("desvio-padrão s do ruído somado a μ (z = μ + s·ε)")
    a1.set_ylabel("acurácia de reconstrução (%)")
    a1.set_ylim(0, 102)
    a2.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=8.5)
    fig.suptitle("E13: autoencoders com K tokens por vetor, latente de 128 dimensões (WikiText-103, teste)",
                 x=0.02, ha="left", fontsize=11, fontweight="bold")
    fig.text(0.02, -0.03, "Mesmo orçamento de treino para todo K (16 M tokens); o oficial (tracejado) é a referência; "
             "pontilhado = rodada extra do mesmo K.", color=TINTA_2, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(caminho)
    plt.close(fig)


def figura_resumo(resultados: dict, caminho) -> None:
    """Acerto em função de K, para três níveis de ruído no latente."""
    aplicar_estilo()
    base = {r["k"]: r for nome, r in resultados.items() if nome != "oficial" and not e_extra(nome, r)}
    extras = {nome: r for nome, r in resultados.items() if e_extra(nome, r)}
    ks = sorted(base)
    fig, eixos = plt.subplots(1, 2, figsize=(11, 4.2))
    for eixo, chave, titulo in ((eixos[0], "acuracia_token", "acerto por token"),
                                (eixos[1], "acuracia_bloco", "acerto do bloco inteiro")):
        for s, nome_nivel, cor in NIVEIS_RESUMO:
            def y(r):
                return 100 * {c["ruido"]: c for c in r["curva_ruido"]}[s][chave]
            eixo.plot(ks, [y(base[k]) for k in ks], "o-", color=cor, label=nome_nivel)
            if "oficial" in resultados:
                eixo.plot([4], [y(resultados["oficial"])], "D", color=cor, mfc="white", ms=7, mew=1.5)
            for r in extras.values():
                eixo.plot([r["k"]], [y(r)], "s", color=cor, mfc="white", ms=7, mew=1.5)
        eixo.set_xscale("log", base=2)
        eixo.set_xticks(ks, [str(k) for k in ks])
        eixo.minorticks_off()
        eixo.set_xlabel("K (tokens por vetor de 128 dimensões)")
        eixo.set_title(titulo, loc="left")
    eixos[0].set_ylabel("acurácia de reconstrução (%)")
    alca, rot = eixos[0].get_legend_handles_labels()
    if "oficial" in resultados:
        alca.append(Line2D([], [], ls="", marker="D", color=TINTA_2, mfc="white", mew=1.5))
        rot.append("oficial, K = 4 (~900× mais tokens)")
    for nome, r in extras.items():
        alca.append(Line2D([], [], ls="", marker="s", color=TINTA_2, mfc="white", mew=1.5))
        rot.append(rotulo(nome, r))
    eixos[0].legend(alca, rot, loc="lower left", fontsize=8.5)
    fig.suptitle("E13: o que acontece com o autoencoder quando cada vetor guarda K tokens",
                 x=0.02, ha="left", fontsize=11, fontweight="bold")
    fig.text(0.02, -0.03, "WikiText-103 (teste). Mesmo orçamento de treino para todo K (1000 passos, 16 M tokens). "
             "Ruído: z = μ + s·ε, como o erro da cabeça geradora.", color=TINTA_2, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(caminho)
    plt.close(fig)


def main() -> None:
    inicio = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(FRACAO_VRAM)
    tokenizer = carregar_tokenizer("m")
    tokens = blocos_wikitext(tokenizer, BLOCK_SIZE).reshape(-1)
    resultados = {"oficial": avaliar("oficial", carregar_autoencoder(device=device), tokens, device)}
    pastas = sorted(PASTA_E13.glob("ae_k*"), key=lambda p: int(re.search(r"\d+", p.name).group()))
    treinos = {}
    for pasta in pastas:
        resultados[pasta.name] = avaliar(pasta.name, carregar_treinado(pasta, device), tokens, device)
        registro = SAIDA / f"treino_{pasta.name.removeprefix('ae_')}.json"
        if registro.exists():
            dados = json.loads(registro.read_text(encoding="utf-8"))
            treinos[pasta.name] = {"commit": dados["meta"].get("commit_repositorio"),
                                   "repositorio_modificado": dados["meta"].get("repositorio_modificado"),
                                   "tokens_vistos": dados["config"]["tokens_vistos"],
                                   "minutos": dados["meta"]["segundos_total"] / 60}
        torch.cuda.empty_cache()

    linhas = ["| autoencoder | K | acerto/token (μ) | acerto/token (posterior) | bloco inteiro (posterior) | "
              "acerto/token com s = 0,5 | s = 1,0 | σ médio | dimensões ativas | blocos únicos no teste |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for nome, r in resultados.items():
        c = {x["ruido"]: x for x in r["curva_ruido"]}
        linhas.append(f"| {nome} | {r['k']} | {100 * r['mu']['acuracia_token']:.3f}% | "
                      f"{100 * r['posterior']['acuracia_token']:.3f}% | {100 * r['posterior']['acuracia_bloco']:.2f}% | "
                      f"{100 * c[0.5]['acuracia_token']:.2f}% | {100 * c[1.0]['acuracia_token']:.2f}% | "
                      f"{r['sigma_media']:.3f} | {r['dimensoes_ativas']} | {100 * r['blocos_unicos_no_teste']:.0f}% |")
    tabela = "\n".join(linhas)
    print(tabela)

    meta = metadados("E13: autoencoders com K diferentes (avaliação)",
                     revisao_hf={"autoencoder": revisao_checkpoint("autoencoder")}, dispositivo=device,
                     treinos=treinos, segundos_total=time.time() - inicio)
    config = {"semente": SEMENTE, "ruidos_s": RUIDOS, "limiar_dimensao_ativa": LIMIAR_ATIVA,
              "dados": f"WikiText-103 teste, os {BLOCK_SIZE}-blocos do E1 concatenados e cortados em blocos de K "
                       "(o resto final descartado)",
              "pesos": "fp32 (sem autocast)", "decodificacao": "argmax"}
    SAIDA.mkdir(parents=True, exist_ok=True)
    salvar_json(SAIDA / "avaliacao.json", {"meta": meta, "config": config, "resultados": resultados})
    salvar_texto(SAIDA / "avaliacao.md", "# E13: autoencoders com K diferentes\n\n" + tabela + "\n")
    figura(resultados, SAIDA / "reconstrucao_por_k.png")
    figura_resumo(resultados, SAIDA / "resumo_por_k.png")
    print(f"salvo em {SAIDA} ({time.time() - inicio:.0f} s)")


if __name__ == "__main__":
    main()
