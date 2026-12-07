"""G-ancora-pythia (rodada 2): gerações oficiais do CALM (T=1/2, N=2000) nos 16 prompts da âncora.

Lê prompts16.json (feito por preparar.py no Linux). Para cada modelo (padrão: M e XL) e semente (0, 1), roda o
generate() oficial com temperature_sampling = calm_t6.temperatura (inv_temp=2, N=2000; igual ao E8 e à rodada 1),
em lotes de prompts com o mesmo comprimento. 160 tokens novos (>= 96 palavras com folga).
Uso: python3 rodar.py --saida X.json [--modelos m xl] [--rapido]
"""
from __future__ import annotations

import argparse
import json
import time
import types
from pathlib import Path

import torch
from transformers import set_seed

from calm_t6.registro import metadados, salvar_json
from calm_t6.temperatura import temperatura_em_lote
from calm_t6.upstream import carregar_calm, carregar_tokenizer, revisao_checkpoint

AQUI = Path(__file__).resolve().parent


@torch.no_grad()
def gerar(modelo, ids, inv_temp, n_amostras, novos, semente, autocast, diag):
    def amostragem(self, h, temperature=None, num_samples=None):
        blocos, infos = temperatura_em_lote(self, h, inv_temp, n_amostras, 1250, 256)
        diag.extend(infos)
        return blocos
    original = modelo.temperature_sampling
    modelo.temperature_sampling = types.MethodType(amostragem, modelo)
    set_seed(semente)
    with autocast:
        saida = modelo.generate(ids, max_length=ids.shape[1] + novos, temperature=0.5)
    modelo.temperature_sampling = original
    return saida[:, ids.shape[1]:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--saida", required=True)
    ap.add_argument("--modelos", nargs="+", default=["m", "xl"])
    ap.add_argument("--prompts-arquivo", default=str(AQUI / "prompts16.json"))
    ap.add_argument("--novos", type=int, default=160)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--inv-temp", type=int, default=2)
    ap.add_argument("--sementes", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--calculo", choices=["bf16", "fp32"], default="bf16", help="fp32 para teste em CPU")
    ap.add_argument("--rapido", action="store_true", help="teste: 2 prompts, N=64, 16 tokens, 1 semente, só M")
    args = ap.parse_args()
    if args.rapido:
        args.n, args.novos, args.sementes, args.modelos = 64, 16, [0], ["m"]
    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    autocast = (torch.autocast(device_type=dev, dtype=torch.bfloat16) if args.calculo == "bf16"
                else torch.autocast(device_type=dev, enabled=False))
    itens = json.loads(Path(args.prompts_arquivo).read_text(encoding="utf-8"))["itens"]
    if args.rapido:
        itens = itens[:2]
    grupos = {}
    for x in itens:
        grupos.setdefault(len(x["prompt_ids"]), []).append(x)
    geracoes, tempos, revisoes, diag_resumo = [], {}, {}, {}
    for nome in args.modelos:
        t1 = time.time()
        tok = carregar_tokenizer(nome)
        modelo = carregar_calm(nome, device=dev)
        pad, eos = modelo.padding_idx, tok.eos_token_id
        revisoes[nome] = revisao_checkpoint(nome)
        diag = []
        for s in args.sementes:
            for lp, xs in grupos.items():
                ids = torch.tensor([x["prompt_ids"] for x in xs], device=dev)
                novos = gerar(modelo, ids, args.inv_temp, args.n, args.novos, s, autocast, diag).tolist()
                for x, t in zip(xs, novos):
                    t = [v for v in t if v != pad]
                    corte = t[:t.index(eos)] if eos in t else t
                    texto = tok.decode(corte, skip_special_tokens=True)
                    geracoes.append({"prompt_id": x["prompt_id"], "documento": x["documento"],
                                     "condicao": f"calm_{nome}", "modelo": f"CALM-{nome.upper()}", "semente": s,
                                     "regra": f"oficial T=1/{args.inv_temp} N={args.n}", "novos_tokens": args.novos,
                                     "tokens": t, "texto": texto, "n_palavras": len(texto.split())})
                print(f"{nome} s{s} lp={lp}: {len(xs)} prompts ({time.time() - t0:.0f}s) | {geracoes[-1]['texto'][:70]!r}",
                      flush=True)
        fb = [d["fallback_total"] for d in diag if d and "fallback_total" in d]
        fr = sorted(d["fracao_bloco_mais_votado"] for d in diag if d and "fracao_bloco_mais_votado" in d)
        diag_resumo[nome] = {"fallback_medio": sum(fb) / len(fb) if fb else None,
                             "fracao_bloco_mais_votado_mediana": fr[len(fr) // 2] if fr else None}
        tempos[nome] = time.time() - t1
        del modelo
        if dev == "cuda":
            torch.cuda.empty_cache()
    salvar_json(Path(args.saida), {
        "meta": metadados("r2 G-ancora-pythia: CALM oficial T=1/2 N=2000 nos 16 prompts da âncora",
                          id="r2_G-ancora-pythia", revisao_hf={**revisoes, "autoencoder": revisao_checkpoint("autoencoder")},
                          dispositivo=dev, segundos_total=time.time() - t0, tempos_por_modelo_s=tempos,
                          pico_memoria_gpu_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2) if dev == "cuda" else None),
        "config": {**vars(args), "geracao": "generate() oficial + calm_t6.temperatura.temperatura_em_lote; set_seed(semente) por lote de mesmo comprimento",
                   "pesos": "fp32"},
        "diagnostico": diag_resumo, "geracoes": geracoes})
    print("salvo em", args.saida, f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
