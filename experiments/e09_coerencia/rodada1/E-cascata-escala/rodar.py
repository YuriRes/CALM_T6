"""E-cascata-escala (rodada 1, N1): a cabeça se espalha mais no contexto que ela mesma gerou? E menos no XL?

10 prompts do WikiText-103 (teste) (documentos 0, 3, 6, ...; 128 tokens com BOS; os 10 primeiros do
G-busca-x-modelo). Para cada modelo (padrão: M e XL): gera 64 tokens com o generate() oficial, T = 1/2,
N = 2000 (calm_t6.temperatura, autocast bf16, sementes 0 e 1). Em cada passo t = 1..16 mede, com N = 1000
amostras da cabeça e o MESMO ruído, a taxa de colisão Σ_b p(b)² (pares iguais / N(N−1)) em dois contextos:
humano (prompt + blocos humanos 1..t−1) e gerado (prompt + blocos gerados 1..t−1). Ver PLANO.md.
Uso: python3 rodar.py --saida X.json [--modelos m xl] [--rapido]
"""
from __future__ import annotations

import argparse
import json
import time
import types
from pathlib import Path

import numpy as np
import torch
from transformers import set_seed

from calm_t6.brier import decodificar_argmax, estados_ocultos
from calm_t6.paths import WIKITEXT_TESTE
from calm_t6.registro import metadados, salvar_json
from calm_t6.temperatura import temperatura_em_lote
from calm_t6.upstream import carregar_calm, carregar_tokenizer, revisao_checkpoint

K = 4
LIMIAR_LOOP = 0.25


@torch.no_grad()
def amostrar_cabeca(cabeca, h, ruido):
    ne = cabeca.norm_noise(cabeca.noise_embd(ruido))
    hs = cabeca.norm_hidden(cabeca.hidden_embd(h)).unsqueeze(1).expand(-1, ruido.shape[1], -1)
    for bloco in cabeca.mlp_blocks:
        ne = bloco(ne, hs)
    return cabeca.final_layer(ne)


def colisao_e_diag(blocos):
    """blocos (N, 4) -> (colisão sem viés, fração do mais votado, distintos)."""
    _, c = torch.unique(blocos, dim=0, return_counts=True)
    n = blocos.shape[0]
    c = c.double()
    return float((c * (c - 1)).sum() / (n * (n - 1))), float(c.max() / n), int(len(c))


def repeticao_4gramas(t):
    vistos, rep, tot = set(), 0, 0
    for i in range(len(t) - 3):
        g = tuple(t[i:i + 4]); rep += g in vistos; vistos.add(g); tot += 1
    return rep / max(tot, 1)


def bootstrap_media(x, n=10000, semente=0):
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return [None, None]
    m = x[np.random.default_rng(semente).integers(0, len(x), size=(n, len(x)))].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelos", nargs="+", default=["m", "xl"])
    ap.add_argument("--modelo", default=None, help="atalho para um modelo só (compatível com a fila)")
    ap.add_argument("--saida", required=True)
    ap.add_argument("--rapido", action="store_true", help="teste: 1 modelo, 2 prompts, 1 semente, N pequeno, 16 tokens")
    ap.add_argument("--prompts", type=int, default=10)
    ap.add_argument("--comprimento-prompt", type=int, default=128)
    ap.add_argument("--novos", type=int, default=64)
    ap.add_argument("--n-geracao", type=int, default=2000)
    ap.add_argument("--inv-temp", type=int, default=2)
    ap.add_argument("--n-medida", type=int, default=1000)
    ap.add_argument("--sementes", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--pedaco-cabeca", type=int, default=1000)
    ap.add_argument("--pedaco-dec", type=int, default=1024)
    ap.add_argument("--sem-autocast", action="store_true", help="só teste em CPU: desliga o autocast bf16")
    args = ap.parse_args()
    if args.modelo:
        args.modelos = [args.modelo]
    if args.rapido:
        args.modelos, args.prompts, args.sementes = args.modelos[:1], 2, [0]
        args.n_geracao, args.n_medida, args.novos, args.pedaco_dec, args.pedaco_cabeca = 100, 100, 16, 128, 100
    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    autocast = torch.autocast(device_type=dev, dtype=torch.bfloat16, enabled=not args.sem_autocast)
    Lp, L = args.comprimento_prompt, args.novos
    passos = L // K
    tok = carregar_tokenizer(args.modelos[0])
    docs = [json.loads(l)["text"] for l in WIKITEXT_TESTE.read_text(encoding="utf-8").splitlines()]
    escolhidos = []
    for d in range(0, len(docs), 3):
        ids = tok(docs[d])["input_ids"]
        if len(ids) >= Lp + L:
            escolhidos.append((d, ids[:Lp], ids[Lp:Lp + L]))
        if len(escolhidos) == args.prompts:
            break
    B = len(escolhidos)

    linhas, textos, resumo, tempos = [], [], {}, {}
    for nome in args.modelos:
        t_m = time.time()
        modelo = carregar_calm(nome, device=dev)
        cab, ae = modelo.generative_head, modelo.ae_model
        tempos[f"carga_{nome}"] = time.time() - t_m
        P = torch.tensor([e[1] for e in escolhidos], device=dev)
        H = torch.tensor([e[2] for e in escolhidos], device=dev)
        g = torch.Generator(device=dev).manual_seed(777)
        ruido = torch.rand((passos, args.n_medida, cab.noise_size), generator=g, device=dev) - 0.5
        # contexto humano: um forward só por prompt (o h do passo t vê prompt + humano 1..t-1)
        with torch.no_grad(), autocast:
            h_hum = estados_ocultos(modelo, torch.cat([P, H], 1))[:, Lp // K - 1: Lp // K - 1 + passos]   # (B, 16, H)
        for s in args.sementes:
            diag = []

            def amostragem(self, h, temperature=None, num_samples=None, _d=diag):
                blocos, infos = temperatura_em_lote(self, h, args.inv_temp, args.n_geracao, args.pedaco_cabeca, args.pedaco_dec)
                _d.extend(infos)
                return blocos

            original = modelo.temperature_sampling
            modelo.temperature_sampling = types.MethodType(amostragem, modelo)
            set_seed(s)
            t_g = time.time()
            with torch.no_grad(), autocast:
                saida = modelo.generate(P, max_length=Lp + L, temperature=0.5)
            modelo.temperature_sampling = original
            tempos[f"geracao_{nome}_s{s}"] = time.time() - t_g
            gen = saida[:, Lp:Lp + L]
            if gen.shape[1] < L:
                gen = torch.cat([gen, torch.full((B, L - gen.shape[1]), modelo.padding_idx, device=dev)], 1)
            with torch.no_grad(), autocast:
                h_gen = estados_ocultos(modelo, torch.cat([P, gen], 1))[:, Lp // K - 1: Lp // K - 1 + passos]
            for b in range(B):
                toks = gen[b].tolist()
                valida = all(t != modelo.padding_idx for t in toks)
                rep = repeticao_4gramas([t for t in toks if t != modelo.padding_idx])
                textos.append({"modelo": nome, "semente": s, "prompt_id": b, "documento": escolhidos[b][0],
                               "prompt": tok.decode(escolhidos[b][1], skip_special_tokens=True),
                               "texto_gerado": tok.decode([t for t in toks if t != modelo.padding_idx], skip_special_tokens=True),
                               "texto_humano": tok.decode(escolhidos[b][2], skip_special_tokens=True) if s == args.sementes[0] else None,
                               "tokens": toks, "valida": valida, "repeticao_4gramas": rep, "loop": rep >= LIMIAR_LOOP})
                for t in range(passos):
                    reg = {"modelo": nome, "semente": s, "prompt_id": b, "passo": t + 1, "loop": rep >= LIMIAR_LOOP, "valida": valida}
                    for rot, hh in (("humano", h_hum), ("gerado", h_gen)):
                        with torch.no_grad(), autocast:
                            z = amostrar_cabeca(cab, hh[b, t][None], ruido[t][None])[0]
                            bl = decodificar_argmax(ae, z, args.pedaco_dec)
                        col, top, dist = colisao_e_diag(bl)
                        reg[f"colisao_{rot}"], reg[f"frac_top_{rot}"], reg[f"distintos_{rot}"] = col, top, dist
                    linhas.append(reg)
            print(f"{nome} semente {s}: {time.time() - t0:.0f}s", flush=True)
        del modelo
        if dev == "cuda":
            torch.cuda.empty_cache()

        # análise do modelo
        piso = 1 / (args.n_medida * (args.n_medida - 1))
        lm = [l for l in linhas if l["modelo"] == nome and l["valida"]]
        def dif_por_prompt(t, excluir_loop=False):
            por = {}
            for l in lm:
                if l["passo"] == t and not (excluir_loop and l["loop"]):
                    por.setdefault(l["prompt_id"], []).append(np.log(max(l["colisao_gerado"], piso)) - np.log(max(l["colisao_humano"], piso)))
            return np.array([np.mean(v) for v in por.values()])
        curva = []
        for t in range(1, passos + 1):
            d = dif_por_prompt(t)
            lt = [l for l in lm if l["passo"] == t]
            curva.append({"passo": t, "dif_log_colisao": float(d.mean()) if len(d) else None, "ic95": bootstrap_media(d),
                          "razao_colisao_geo": float(np.exp(d.mean())) if len(d) else None,
                          "colisao_humano_media": float(np.mean([l["colisao_humano"] for l in lt])),
                          "colisao_gerado_media": float(np.mean([l["colisao_gerado"] for l in lt])),
                          "frac_top_humano_mediana": float(np.median([l["frac_top_humano"] for l in lt])),
                          "frac_top_gerado_mediana": float(np.median([l["frac_top_gerado"] for l in lt]))})
        y = np.array([c["dif_log_colisao"] for c in curva], dtype=float)
        d_fim = dif_por_prompt(passos)
        d_fim_sl = dif_por_prompt(passos, excluir_loop=True)
        d_ini = dif_por_prompt(1)
        resumo[nome] = {"curva": curva, "inclinacao_dif_log_por_passo": float(np.polyfit(np.arange(1, passos + 1), y, 1)[0]),
                        "passo_final": {"dif_log": float(d_fim.mean()), "ic95": bootstrap_media(d_fim),
                                        "razao_colisao_geo": float(np.exp(d_fim.mean())), "prompts": int(len(d_fim))},
                        "passo_final_sem_loop": {"dif_log": float(d_fim_sl.mean()) if len(d_fim_sl) else None,
                                                 "ic95": bootstrap_media(d_fim_sl), "prompts": int(len(d_fim_sl))},
                        "passo_1": {"dif_log": float(d_ini.mean()), "ic95": bootstrap_media(d_ini),
                                    "nota": "contextos idênticos e mesmo ruído: 0 por construção (verificação do pareamento)"},
                        "geracoes_com_loop": int(sum(t["loop"] for t in textos if t["modelo"] == nome)),
                        "geracoes": int(sum(1 for t in textos if t["modelo"] == nome))}
    if "m" in resumo:
        pf = resumo["m"]["passo_final"]
        sl = resumo["m"]["passo_final_sem_loop"]
        resumo["promove"] = bool(pf["ic95"][1] is not None and pf["ic95"][1] < 0 and sl["ic95"][1] is not None and sl["ic95"][1] < 0)
    resumo["tempos_s"] = {**tempos, "total": time.time() - t0}
    print(json.dumps({k: ({a: b for a, b in v.items() if a != "curva"} if isinstance(v, dict) and "curva" in v else v)
                      for k, v in resumo.items()}, indent=1), flush=True)
    salvar_json(Path(args.saida), {
        "meta": metadados("r1 E-cascata-escala: colisão da cabeça no contexto gerado vs humano, M e XL",
                          revisao_hf={m: revisao_checkpoint(m) for m in args.modelos + ["autoencoder"]},
                          dispositivo=dev, segundos_total=time.time() - t0,
                          pico_memoria_gpu_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2) if dev == "cuda" else None),
        "config": {**vars(args), "prompts_desc": "documentos 0, 3, 6, ... do WikiText-103 teste; 128 primeiros tokens (com BOS); humano = 64 seguintes",
                   "colisao": "Σ c_b(c_b − 1) / (N(N − 1)) sobre N amostras decodificadas; piso 1/(N(N − 1)) antes do log",
                   "ruido_medida": "torch.rand(16, N, 64) − 0.5, semente 777, o mesmo nos dois contextos e nos dois modelos",
                   "loop": f"repetição de 4-gramas >= {LIMIAR_LOOP} na continuação gerada (critério provisório)",
                   "calculo": "pesos fp32, autocast bf16 (como o E8)"},
        "resumo": resumo, "por_passo": linhas, "textos": textos})
    print("salvo em", args.saida, f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
