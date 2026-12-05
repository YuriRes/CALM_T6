"""E1/E2: BrierLM do CALM no WikiText-103 (protocolo oficial), com barras de erro.

Reproduz train/eval_energy.sh (paper: CALM-M 5,72; CALM-L 6,58; CALM-XL 8,53) e acrescenta
a incerteza que o revisor Wiky cobrou no ICLR 2026:
  * várias sementes: ruído de Monte Carlo do estimador (Bishop §14.1.1, eq. 14.4);
  * bootstrap sobre os blocos: incerteza por termos poucos blocos de teste.

Uso:
    python experiments/e01_piloto/avaliar_brierlm.py --modelo m --sementes 1 2 3
    python experiments/e01_piloto/avaliar_brierlm.py --modelo m --block-size 1024   # issue #20
    python experiments/e01_piloto/avaliar_brierlm.py --verificar --max-blocos 1     # confere com o código oficial
"""

from __future__ import annotations

import argparse
import contextlib
import json
import platform
import subprocess
import time

import numpy as np
import torch
import transformers
from transformers import set_seed

from calm_t6.brier import bootstrap_brierlm, brier_bloco, brier_de_amostras, brierlm, estados_ocultos
from calm_t6.data import blocos_wikitext
from calm_t6.paths import RESULTADOS, UPSTREAM
from calm_t6.upstream import caminho_checkpoint, carregar_calm, carregar_tokenizer, contar_parametros


def revisao_checkpoint(modelo: str) -> str | None:
    """Commit do Hugging Face gravado pelo huggingface_hub ao baixar."""
    meta = caminho_checkpoint(modelo) / ".cache" / "huggingface" / "download" / "config.json.metadata"
    return meta.read_text().splitlines()[0].strip() if meta.exists() else None


def commit_upstream() -> str | None:
    try:
        return subprocess.run(["git", "-C", str(UPSTREAM), "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def verificar_contra_oficial(modelo, blocos, device, ctx) -> dict:
    """Mesmas amostras z: nosso Brier vs CALM.eval_brier (código oficial) num trecho de 1024 tokens."""
    ids = blocos[:1, :1024].to(device)
    with ctx:
        h = estados_ocultos(modelo, ids)
        z = modelo.generative_head.sample(h.reshape(1, -1, h.shape[-1]).expand(2, -1, -1).contiguous())
        nosso = brier_de_amostras(modelo, z, ids).float()
        saida = modelo.eval_brier(z, ids[:, modelo.patch_size:], None, None)
    oficial = torch.stack([saida.brier1, saida.brier2, saida.brier3, saida.brier4]).float()
    return {"nosso": nosso.tolist(), "oficial": oficial.tolist(),
            "diferenca_maxima": float((nosso - oficial).abs().max())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--modelo", default="m", help="m, l, xl ou caminho")
    parser.add_argument("--sementes", type=int, nargs="+", default=[1])
    parser.add_argument("--block-size", type=int, default=8192)
    parser.add_argument("--max-blocos", type=int, default=None, help="só para testes rápidos")
    parser.add_argument("--precisao", choices=["bf16", "fp32"], default="bf16",
                        help="bf16 = pesos fp32 + autocast bf16, como o --bf16 True do script oficial")
    parser.add_argument("--attn", choices=["sdpa", "eager"], default="sdpa")
    parser.add_argument("--pedaco", type=int, default=512, help="blocos decodificados por vez (memória)")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--verificar", action="store_true", help="compara com CALM.eval_brier oficial")
    parser.add_argument("--saida", default=None)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    ctx = (torch.autocast(device_type="cuda", dtype=torch.bfloat16)
           if args.precisao == "bf16" and device == "cuda" else contextlib.nullcontext())

    tokenizer = carregar_tokenizer(args.modelo)
    blocos = blocos_wikitext(tokenizer, args.block_size)
    if args.max_blocos:
        blocos = blocos[:args.max_blocos]
    n_blocos = blocos.shape[0]
    print(f"{n_blocos} blocos de {args.block_size} tokens ({n_blocos * args.block_size:,} tokens)")

    t0 = time.time()
    modelo = carregar_calm(args.modelo, device=device, attn=args.attn)
    print(f"modelo carregado em {time.time() - t0:.0f}s em {device}")
    parametros = contar_parametros(modelo)
    print("parâmetros:", {k: f"{v / 1e6:.1f}M" for k, v in parametros.items()})

    verificacao = None
    if args.verificar:
        set_seed(0)
        verificacao = verificar_contra_oficial(modelo, blocos, device, ctx)
        print("verificação contra o código oficial:", verificacao)

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    por_semente = []
    for semente in args.sementes:
        set_seed(semente)
        t0 = time.time()
        valores = []
        for i in range(n_blocos):
            with ctx:
                valores.append(brier_bloco(modelo, blocos[i:i + 1].to(device), pedaco=args.pedaco).float().cpu().numpy())
        por_bloco = np.stack(valores)
        medias = por_bloco.mean(axis=0)
        resultado = {"semente": semente, "brier_n": medias.tolist(), "brierlm": brierlm(medias),
                     "segundos": time.time() - t0, "por_bloco": por_bloco.tolist()}
        por_semente.append(resultado)
        print(f"semente {semente}: BrierLM = {resultado['brierlm']:.3f}  "
              f"Brier-1..4 = {np.round(medias, 4).tolist()}  ({resultado['segundos']:.0f}s)")

    brierlms = np.array([r["brierlm"] for r in por_semente])
    media_blocos = np.mean([np.array(r["por_bloco"]) for r in por_semente], axis=0)
    resumo = {
        "brierlm_media_sementes": float(brierlms.mean()),
        "brierlm_dp_sementes": float(brierlms.std(ddof=1)) if len(brierlms) > 1 else None,
        "brierlm_agregado": brierlm(media_blocos.mean(axis=0)),
        "brier_n_agregado": media_blocos.mean(axis=0).tolist(),
        "bootstrap_blocos": bootstrap_brierlm(media_blocos),
    }
    print(f"\nBrierLM = {resumo['brierlm_media_sementes']:.3f}"
          + (f" ± {resumo['brierlm_dp_sementes']:.3f} (dp entre {len(brierlms)} sementes)" if len(brierlms) > 1 else "")
          + f" | IC95% bootstrap dos blocos: [{resumo['bootstrap_blocos']['ic95'][0]:.2f}, "
            f"{resumo['bootstrap_blocos']['ic95'][1]:.2f}]")

    meta = {
        "modelo": args.modelo, "revisao_hf": revisao_checkpoint(args.modelo), "commit_upstream": commit_upstream(),
        "block_size": args.block_size, "n_blocos": n_blocos, "precisao": args.precisao, "attn": args.attn,
        "device": torch.cuda.get_device_name(0) if device == "cuda" else platform.processor(),
        "memoria_pico_gb": torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else None,
        "torch": torch.__version__, "transformers": transformers.__version__,
    }
    saida = args.saida or RESULTADOS / "e01_piloto" / f"brierlm_{args.modelo}_bs{args.block_size}_{args.precisao}.json"
    saida = type(RESULTADOS)(saida)
    saida.parent.mkdir(parents=True, exist_ok=True)
    saida.write_text(json.dumps({"meta": meta, "parametros": parametros, "verificacao": verificacao,
                                 "resumo": resumo, "por_semente": por_semente}, indent=2, ensure_ascii=False),
                     encoding="utf-8")
    print(f"salvo em {saida}")


if __name__ == "__main__":
    main()
