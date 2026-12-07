"""r1 D-densidade-sigma: temperatura por densidade em z (KDE, banda = sigma do posterior; issue #2).

Por passo e linha: N amostras z da cabeça; banda por dimensão h_d = c·sigma_d (sigma_d = média de sigma_enc em 4000
blocos humanos, calibrada no início do run); log densidade leave-one-out
  log dens_i = logsumexp_{j≠i}( −||(z_i − z_j)/h||² / 2 ) − log(N − 1);
peso_i ∝ exp((1/T − 1)·log dens_i); sorteia uma amostra pelo peso e decodifica (argmax).
Condições (M, T=1/2, 4 prompts x sementes 0/1 x 4 continuações x 64 tokens):
  oficial2000, oficial20000 (regra oficial), kde2000 (c = 1), kde2000_med (banda pela heurística da mediana,
  emenda do PLANO.md);
  ablação só no 1º prompt: kde2000_c0.5, kde2000_c2.
Plano: PLANO.md.

Uso: python rodar.py --saida r1_D-densidade-sigma.json [--modelo m] [--rapido] [--sem-ppl]
"""

from __future__ import annotations

import argparse
import math
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from transformers import set_seed

import g3_comum as G
from calm_t6.registro import metadados, salvar_json
from calm_t6.upstream import carregar_calm, carregar_tokenizer, revisao_checkpoint

# (nome, regra, N, c, só_1º_prompt)
CONDICOES = [("oficial2000", "oficial", 2000, None, False), ("kde2000", "kde", 2000, 1.0, False),
             ("oficial20000", "oficial", 20000, None, False),
             ("kde2000_med", "kde", 2000, "med", False),
             ("kde2000_c0.5", "kde", 2000, 0.5, True), ("kde2000_c2", "kde", 2000, 2.0, True)]


@torch.no_grad()
def log_densidade(z: torch.Tensor, banda: torch.Tensor, pedaco: int = 4096) -> torch.Tensor:
    """z (N, D) float32, banda (D,) -> log densidade leave-one-out (N,) (sem a constante gaussiana)."""
    u = z / banda
    sq = (u * u).sum(-1)
    n = u.shape[0]
    saida = []
    for i in range(0, n, pedaco):
        ui = u[i:i + pedaco]
        d2 = (sq[i:i + pedaco, None] + sq[None, :] - 2 * ui @ u.T).clamp_min(0)
        logk = -0.5 * d2
        idx = torch.arange(i, min(i + pedaco, n), device=z.device)
        logk[idx - i, idx] = float("-inf")
        saida.append(torch.logsumexp(logk, dim=-1) - math.log(n - 1))
    return torch.cat(saida)


def fazer_passo(modelo, regra, n, c, sigma, inv_temp, pedaco_cabeca, pedaco_dec):
    def passo(h, ids, p):
        z = G.amostrar_z(modelo, h, n, pedaco_cabeca)
        b, k = z.shape[0], modelo.patch_size
        blocos = G.decodificar(modelo.ae_model, z.reshape(b * n, -1), pedaco_dec)["argmax"].reshape(b, n, k)
        lista = blocos.tolist()
        escolhidos, infos = [], []
        for i in range(b):
            tuplas = [tuple(x) for x in lista[i]]
            if regra == "oficial":
                bloco, info = G.escolher_oficial(tuplas, inv_temp)
            else:
                with torch.autocast(device_type=z.device.type, enabled=False):
                    zi = z[i].float()
                    if c == "med":      # heurística da mediana, em unidades de sigma
                        u = zi[:512] / sigma
                        d2 = ((u[:, None, :] - u[None, :, :]) ** 2).sum(-1)
                        med = d2[torch.triu(torch.ones_like(d2, dtype=torch.bool), 1)].median()
                        fator = float(torch.sqrt(med / (2 * math.log(n))))
                    else:
                        fator = c
                    ld = log_densidade(zi, fator * sigma)
                logw = (inv_temp - 1) * ld
                w = torch.softmax(logw, dim=0)
                j = int(torch.multinomial(w, 1))
                bloco = tuplas[j]
                ess = float(1.0 / (w * w).sum())
                cont = Counter(tuplas)
                top_bloco, top_c = cont.most_common(1)[0]
                info = {"ess_sobre_n": ess / n, "fator_banda": fator, "peso_max": float(w.max()),
                        "log_dens_amplitude": float(ld.max() - ld.min()),
                        "escolhido_e_o_mais_votado": bloco == top_bloco, **G.resumo_contagem(tuplas),
                        "fallback_total": False}
            info["fracao_do_bloco_escolhido"] = sum(t == bloco for t in tuplas) / len(tuplas)
            info["bloco"] = list(bloco)
            escolhidos.append(bloco)
            infos.append(info)
        return torch.tensor(escolhidos), infos
    return passo


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modelo", default="m")
    ap.add_argument("--saida", required=True)
    ap.add_argument("--sementes", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--continuacoes", type=int, default=4)
    ap.add_argument("--novos-tokens", type=int, default=64)
    ap.add_argument("--inv-temp", type=int, default=2)
    ap.add_argument("--n-calibracao", type=int, default=4000)
    ap.add_argument("--sem-n20000", action="store_true", help="pula o oficial N=20.000 (economia de GPU)")
    ap.add_argument("--dtype-pesos", choices=["fp32", "bf16"], default="fp32")
    ap.add_argument("--pedaco-cabeca", type=int, default=1250)
    ap.add_argument("--pedaco-decodificacao", type=int, default=256)
    ap.add_argument("--rapido", action="store_true", help="teste: 1 prompt, 1 semente, 2 contin., 16 tokens, N/10")
    ap.add_argument("--sem-ppl", action="store_true")
    args = ap.parse_args()
    condicoes = [c for c in CONDICOES if not (args.sem_n20000 and c[2] == 20000)]
    if args.rapido:
        args.sementes, args.continuacoes, args.novos_tokens = [0], 2, 16
        condicoes = [(a, r, n // 10, c, s) for a, r, n, c, s in condicoes]
    inicio = time.time()
    device = G.dispositivo()
    tokenizer = carregar_tokenizer(args.modelo)
    modelo = carregar_calm(args.modelo, dtype={"fp32": torch.float32, "bf16": torch.bfloat16}[args.dtype_pesos],
                           device=device)
    k = modelo.patch_size
    blocos_h = G.blocos_humanos(tokenizer, args.n_calibracao, k, excluir=tuple(G.indices_docs_e8())).to(device)
    _, sig = G.posterior(modelo.ae_model, blocos_h)
    sigma = sig.mean(0)                                                # (D,)
    print(f"sigma médio {float(sigma.mean()):.4f} (min {float(sigma.min()):.4f}, max {float(sigma.max()):.4f})", flush=True)
    prompts = G.prompts_4()[:1] if args.rapido else G.prompts_4()
    geracoes, passos = [], []
    for nome, regra, n, c, so1 in condicoes:
        for pi, (origem, texto) in enumerate(prompts):
            if so1 and pi > 0:
                continue
            p_ids = G.ids_cortados(tokenizer, texto, k)
            for s in args.sementes:
                set_seed(s)
                passo = fazer_passo(modelo, regra, n, c, sigma, args.inv_temp, args.pedaco_cabeca,
                                    args.pedaco_decodificacao)
                novos, regs, seg = G.gerar_lote(modelo, p_ids, args.continuacoes, args.novos_tokens, passo, device)
                base = {"condicao": nome, "regra": regra, "n_amostras": n, "banda_c": c, "prompt_id": f"p{pi}",
                        "origem": origem, "semente": s, "prompt_texto": tokenizer.decode(p_ids, skip_special_tokens=True)}
                G.registrar_geracoes(tokenizer, novos, regs, seg, base, p_ids, geracoes, passos, k)
                print(f"{nome:13s} p{pi} s{s}: {seg:6.1f}s | {geracoes[-1]['texto'][:70]!r}", flush=True)
    G.mediana_por_geracao(geracoes, passos)
    G.mediana_por_geracao(geracoes, passos, "fracao_do_bloco_escolhido")
    tempo_calm = time.time() - inicio
    pico = round(torch.cuda.max_memory_allocated() / 1e9, 2) if device == "cuda" else None
    del modelo
    if device == "cuda":
        torch.cuda.empty_cache()
    juiz_info = None if args.sem_ppl else G.preencher_ppl(geracoes, device)

    nomes = [c[0] for c in condicoes]
    resumo = {"sigma": {"media": float(sigma.mean()), "por_dim": sigma.tolist()},
              "geracao": G.resumir_condicoes(geracoes, passos, nomes), "kde": {}, "pareado": {}}
    for nome in nomes:
        ps = [p for p in passos if p["condicao"] == nome]
        r = {"fracao_do_bloco_escolhido_mediana": float(np.median([p["fracao_do_bloco_escolhido"] for p in ps])),
             "fracao_do_bloco_escolhido_media": float(np.mean([p["fracao_do_bloco_escolhido"] for p in ps]))}
        if ps and "ess_sobre_n" in ps[0]:
            r.update({"ess_sobre_n_mediana": float(np.median([p["ess_sobre_n"] for p in ps])),
                      "fator_banda_mediana": float(np.median([p["fator_banda"] for p in ps])),
                      "peso_max_mediana": float(np.median([p["peso_max"] for p in ps])),
                      "escolhido_e_o_mais_votado": float(np.mean([p["escolhido_e_o_mais_votado"] for p in ps])),
                      "log_dens_amplitude_mediana": float(np.median([p["log_dens_amplitude"] for p in ps]))})
        resumo["kde"][nome] = r
    metricas = ("the_the_por_100_palavras", "repeticao_4gramas", "ppl_gpt2", "segundos_por_token",
                "fracao_do_bloco_escolhido_mediana", "fracao_do_bloco_escolhido_media")
    for a, b in (("kde2000", "oficial2000"), ("kde2000", "oficial20000"), ("oficial20000", "oficial2000"),
                 ("kde2000_med", "oficial2000"), ("kde2000_med", "oficial20000")):
        if a in nomes and b in nomes:
            d = {m: G.diferencas_pareadas(geracoes, m, a, b) for m in metricas}
            ga = [g for g in geracoes if g["condicao"] == a]
            gb = [g for g in geracoes if g["condicao"] == b and g["prompt_id"] in {x["prompt_id"] for x in ga}]
            d["razao_tempo_por_token"] = float(np.mean([g["segundos_por_token"] for g in ga]) /
                                               np.mean([g["segundos_por_token"] for g in gb]))
            resumo["pareado"][f"{a}-{b}"] = d
    pares = {f"{a}_vs_{b}": G.pares_para_juiz(geracoes, a, b)
             for a, b in (("kde2000", "oficial20000"), ("kde2000", "oficial2000"), ("kde2000_med", "oficial20000"),
                          ("kde2000_med", "oficial2000")) if a in nomes and b in nomes}
    config = {**vars(args), "condicoes": [dict(zip(("nome", "regra", "n", "banda_c", "so_1o_prompt"), c)) for c in condicoes],
              "prompts": [t for _, t in prompts],
              "kde": "gaussiano diagonal, banda c·sigma_d (média de sigma_enc em blocos humanos), leave-one-out; "
                     "peso ∝ dens^(1/T − 1); sorteio por torch.multinomial",
              "calculo": "pesos fp32, autocast bf16 (KDE em fp32)"}
    meta = metadados("r1 D-densidade-sigma: temperatura por densidade em z (KDE)", id="r1_D-densidade-sigma",
                     revisao_hf={"modelo": revisao_checkpoint(args.modelo), "autoencoder": revisao_checkpoint("autoencoder")},
                     juiz_ppl=juiz_info, dispositivo=device, segundos_calm=tempo_calm,
                     segundos_total=time.time() - inicio, pico_memoria_gpu_gb=pico)
    salvar_json(Path(args.saida), {"meta": meta, "config": config, "resumo": resumo, "geracoes": geracoes,
                                   "passos": passos, "pares_juiz": pares})
    for nome in nomes:
        g = resumo["geracao"][nome]
        print(f"{nome:13s} the-the {g['the_the_por_100_palavras']:.2f} rep4 {g['repeticao_4gramas']:.3f} "
              f"s/token {g['segundos_por_token']:.3f} kde {resumo['kde'][nome]}")
    print("salvo em", args.saida, f"({time.time() - inicio:.0f}s)")


if __name__ == "__main__":
    main()
