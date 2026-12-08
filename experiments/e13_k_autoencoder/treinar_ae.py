"""E13: treina um autoencoder do CALM com K tokens por vetor (K = 1, 2, 3, 4, 8, 16…).

O K só aparece em duas camadas do autoencoder: `squeeze_layer` no encoder (K·512 → 512, junta os K
tokens num vetor) e `expand_layer` no decoder (512 → K·512, separa de novo). Todo o resto age em
um token ou em um vetor por vez e não depende de K: embeddings e lm_head (128k × 512), as camadas
MLP por token e as projeções de/para o latente de 128 dimensões.

Receita (igual para todo K, inclusive o controle K = 4):
- partida quente: copia do autoencoder oficial (K = 4) todas as camadas que não dependem de K;
  `squeeze_layer` e `expand_layer` começam do zero (init padrão do código oficial);
- a matriz de vocabulário (embedding = lm_head, 66M parâmetros) fica congelada; o resto treina;
- perda oficial: K·CE + 0,001·KL (com corte em 0,5 por dimensão), 15% dos tokens de entrada
  zerados e dropout de 15% no latente (Bishop §19.1.4 e §19.2);
- AdamW (lr 3e-4 constante após aquecimento, β = (0,9; 0,95), weight decay 0,1, clip 1,0), como
  em external/calm/train/train_autoencoder.sh, mas com um orçamento muito menor de tokens;
- mesmo número de TOKENS por passo para todo K (então K = 8 vê metade dos blocos de K = 4); com
  K que não divide 2048 (ex.: 3), ⌊2048/K⌋ blocos por microlote.

Dados: WikiText-103 (treino, raw, por documento), tokenizado com o tokenizador do CALM; blocos de K
tokens começando em posições sorteadas. O teste do WikiText fica para avaliar.py.

Uso: python experiments/e13_k_autoencoder/treinar_ae.py --k 8 [--passos 1000] [--rotulo _longo]
(o rótulo separa rodadas extras do mesmo K: checkpoints/e13/ae_k8_longo, treino_k8_longo.json)
"""

from __future__ import annotations

import argparse
import math
import time

import numpy as np
import torch

from calm_t6.data import tokens_wikitext_treino
from calm_t6.paths import CHECKPOINTS, RESULTADOS
from calm_t6.registro import metadados, salvar_json
from calm_t6.upstream import (caminho_checkpoint, carregar_autoencoder, carregar_tokenizer, garantir_upstream,
                              revisao_checkpoint)

TOKENS_POR_PASSO = 16384
TOKENS_POR_MICROLOTE = 2048
LR = 3e-4
AQUECIMENTO = 100
BETAS = (0.9, 0.95)
WEIGHT_DECAY = 0.1
CLIP = 1.0
AVALIAR_A_CADA = 250
TOKENS_VALIDACAO = 65536
CAMADAS_DE_K = ("encoder.squeeze_layer", "decoder.expand_layer")
FRACAO_VRAM = 0.8          # acima disso o PyTorch dá OOM em vez de vazar para a RAM (fica ~10× mais lento)


def montar_autoencoder(k: int, device: str):
    garantir_upstream()
    from models.configuration_autoencoder import AutoencoderConfig
    from models.modeling_autoencoder import Autoencoder

    pasta = caminho_checkpoint("autoencoder")
    config = AutoencoderConfig.from_pretrained(str(pasta))
    config.patch_size = k
    oficial = carregar_autoencoder(device="cpu").state_dict()
    ae = Autoencoder(config)
    copiar = {n: t for n, t in oficial.items() if not n.startswith(CAMADAS_DE_K)}
    faltando, inesperado = ae.load_state_dict(copiar, strict=False)
    reiniciadas = sorted(faltando)
    if inesperado or any(not n.startswith(CAMADAS_DE_K) for n in faltando):
        raise RuntimeError(f"cópia inesperada: faltando={faltando}, inesperado={inesperado}")
    ae.decoder.lm_head_weight = ae.encoder.embed_tokens.weight            # mantém o lm_head amarrado
    ae.encoder.embed_tokens.weight.requires_grad_(False)                   # vocabulário congelado
    return ae.to(device), config, reiniciadas


def amostrar_blocos(tokens: np.ndarray, n: int, k: int, rng) -> torch.Tensor:
    inicios = rng.integers(0, len(tokens) - k, size=n)
    return torch.from_numpy(tokens[inicios[:, None] + np.arange(k)].astype(np.int64))


@torch.no_grad()
def validar(ae, blocos: torch.Tensor, device: str) -> dict:
    ae.eval()
    acertos, acertos_bloco = 0, 0
    for i in range(0, len(blocos), TOKENS_POR_MICROLOTE // blocos.shape[1]):
        b = blocos[i:i + TOKENS_POR_MICROLOTE // blocos.shape[1]].to(device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            media = ae.encoder(input_ids=b).chunk(2, dim=-1)[0]
            pred = ae.decoder(latent_states=media).argmax(dim=-1).view_as(b)
        acertos += int((pred == b).sum())
        acertos_bloco += int((pred == b).all(dim=-1).sum())
    ae.train()
    return {"acuracia_token": acertos / blocos.numel(), "acuracia_bloco": acertos_bloco / len(blocos)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--k", type=int, required=True)
    parser.add_argument("--passos", type=int, default=1000)
    parser.add_argument("--rotulo", default="", help="sufixo do nome da rodada, ex.: _longo")
    parser.add_argument("--semente", type=int, default=0)
    args = parser.parse_args()
    inicio = time.time()
    torch.manual_seed(args.semente)
    rng = np.random.default_rng(args.semente)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(FRACAO_VRAM)

    tokenizer = carregar_tokenizer("m")
    treino, validacao = tokens_wikitext_treino(tokenizer)
    blocos_validacao = amostrar_blocos(validacao, TOKENS_VALIDACAO // args.k, args.k, np.random.default_rng(1234))
    ae, config, reiniciadas = montar_autoencoder(args.k, device)
    treinaveis = [p for p in ae.parameters() if p.requires_grad]
    decaem = [p for p in treinaveis if p.ndim >= 2]
    nao_decaem = [p for p in treinaveis if p.ndim < 2]
    otim = torch.optim.AdamW([{"params": decaem, "weight_decay": WEIGHT_DECAY},
                              {"params": nao_decaem, "weight_decay": 0.0}], lr=LR, betas=BETAS)
    agenda = torch.optim.lr_scheduler.LambdaLR(otim, lambda p: min(1.0, (p + 1) / AQUECIMENTO))
    microlotes = TOKENS_POR_PASSO // TOKENS_POR_MICROLOTE
    blocos_por_microlote = TOKENS_POR_MICROLOTE // args.k

    historico = [{"passo": 0, **validar(ae, blocos_validacao, device)}]
    print(f"K = {args.k}: {sum(p.numel() for p in treinaveis) / 1e6:.1f}M parâmetros treináveis; "
          f"passo 0: {historico[-1]}")
    ae.train()
    t0 = time.time()
    for passo in range(1, args.passos + 1):
        soma = 0.0
        for _ in range(microlotes):
            b = amostrar_blocos(treino, blocos_por_microlote, args.k, rng).to(device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                perda = ae(input_ids=b, labels=b).loss / microlotes
            perda.backward()
            soma += float(perda)
        torch.nn.utils.clip_grad_norm_(treinaveis, CLIP)
        otim.step()
        agenda.step()
        otim.zero_grad(set_to_none=True)
        if passo % AVALIAR_A_CADA == 0 or passo == args.passos:
            historico.append({"passo": passo, "perda_treino": soma, **validar(ae, blocos_validacao, device)})
            ritmo = passo * TOKENS_POR_PASSO / (time.time() - t0)
            print(f"  passo {passo}: perda {soma:.4f}, acerto {100 * historico[-1]['acuracia_token']:.3f}% "
                  f"({ritmo / 1e3:.0f}k tokens/s)", flush=True)
            if not math.isfinite(soma):
                raise SystemExit("perda não finita")

    destino = CHECKPOINTS / "e13" / f"ae_k{args.k}{args.rotulo}"
    destino.mkdir(parents=True, exist_ok=True)
    config.save_pretrained(str(destino))
    torch.save(ae.state_dict(), destino / "pesos.pt")
    meta = metadados(f"E13: autoencoder com K = {args.k} (treino)",
                     revisao_hf={"autoencoder_de_partida": revisao_checkpoint("autoencoder")},
                     dispositivo=device, segundos_total=time.time() - inicio,
                     memoria_pico_gb=torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else None)
    config_exp = {
        **vars(args), "tokens_por_passo": TOKENS_POR_PASSO, "tokens_por_microlote": TOKENS_POR_MICROLOTE,
        "tokens_vistos": args.passos * microlotes * blocos_por_microlote * args.k,
        "lr": LR, "aquecimento": AQUECIMENTO,
        "agenda": "linear até lr no aquecimento, depois constante (como o oficial)",
        "betas": BETAS, "weight_decay": WEIGHT_DECAY, "clip": CLIP,
        "partida": "pesos do autoencoder oficial, exceto as camadas que dependem de K",
        "reiniciadas": reiniciadas, "congeladas": ["encoder.embed_tokens.weight (= decoder.lm_head_weight)"],
        "arquitetura": {"patch_size": config.patch_size, "latent_size": config.latent_size,
                        "hidden_size": config.hidden_size, "kl_weight": config.kl_weight,
                        "kl_clamp": config.kl_clamp, "ae_dropout": config.ae_dropout},
        "dados": "WikiText-103 raw (treino), EleutherAI/wikitext_document_level, blocos em posições sorteadas",
        "validacao": f"{TOKENS_VALIDACAO} tokens do WikiText-103 (validação), decodificando μ",
        "calculo": "autocast bf16, pesos fp32",
        "checkpoint": str(destino.relative_to(CHECKPOINTS.parent)),
    }
    salvar_json(RESULTADOS / "e13_k_autoencoder" / f"treino_k{args.k}{args.rotulo}.json",
                {"meta": meta, "config": config_exp, "historico": historico})
    print(f"salvo em {destino} ({(time.time() - inicio) / 60:.1f} min)")


if __name__ == "__main__":
    main()
