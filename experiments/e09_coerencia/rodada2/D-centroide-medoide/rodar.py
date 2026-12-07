"""r2 D-centroide-medoide: decodificar o centróide ou o medoide das N amostras da cabeça, na geração.

Braços (CALM-M, 16 prompts de prompts_r2 (os do G-ancora-pythia) × sementes 0/1, 160 tokens, N = 2000, mesmo ruído):
  oficial    regra oficial T = 1/2 sobre os N blocos decodificados (calm_t6.temperatura; serve de CALM-M na âncora);
  centroide  decodifica (argmax) a média das N amostras z;
  medoide    decodifica a amostra z_i que minimiza a soma das distâncias L2 às outras (medoide em z).
Os três braços consomem o mesmo fluxo de ruído do torch (set_seed por semente). Em todos, os N candidatos são
decodificados para o diagnóstico (fallback contrafactual da regra oficial, contagem do bloco escolhido).
A métrica principal (escolha forçada pareada às cegas) é julgada depois: este script grava textos e pares.
Plano: PLANO.md.

Uso: python rodar.py --saida r2_D-centroide-medoide.json [--modelo m] [--rapido] [--sem-ppl]
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

import d_comum as D
import g3_comum as G
from calm_t6.registro import metadados, salvar_json
from calm_t6.upstream import carregar_calm, carregar_tokenizer, revisao_checkpoint
from prompts_r2 import prompts_r2

CONDICOES = ["oficial", "centroide", "medoide"]


def fazer_passo(modelo, cond, inv_temp, n, pedaco_cabeca, pedaco_dec):
    ae = modelo.ae_model

    def passo(h, ids, p):
        z = G.amostrar_z(modelo, h, n, pedaco_cabeca)                         # (B, n, D)
        b, k = z.shape[0], modelo.patch_size
        cand = G.decodificar(ae, z.reshape(b * n, -1), pedaco_dec)["argmax"].reshape(b, n, k)
        if cond == "centroide":
            zc = z.float().mean(1)
            esc = G.decodificar(ae, zc.to(z.dtype), pedaco_dec)["argmax"]       # (B, K)
            zf = z.float()
            extra = [{"norma_centroide_sobre_media": float(zc[i].norm() / zf[i].norm(dim=-1).mean())} for i in range(b)]
        elif cond == "medoide":
            idx, extra = [], []
            for i in range(b):
                zi = z[i].float()
                soma = torch.cdist(zi, zi).sum(1)
                j = int(soma.argmin())
                idx.append(j)
                extra.append({"medoide_indice": j, "medoide_dist_media": float(soma[j] / (n - 1)),
                              "dist_media_amostras": float(soma.mean() / (n - 1))})
            esc = cand[torch.arange(b, device=cand.device), torch.tensor(idx, device=cand.device)]
        escolhidos, infos = [], []
        lista = cand.tolist()
        for i in range(b):
            tuplas = [tuple(x) for x in lista[i]]
            if cond == "oficial":
                bloco, info = G.escolher_oficial(tuplas, inv_temp)
                info = {"m_usado": info.get("m_usado"), "fallback_total": info.get("fallback_total")}
            else:
                bloco, info = tuple(esc[i].tolist()), dict(extra[i])
            info.update(D.diag_candidatos(tuplas, bloco, inv_temp))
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
    ap.add_argument("--prompts", type=int, default=16)
    ap.add_argument("--novos-tokens", type=int, default=160)
    ap.add_argument("--n-amostras", type=int, default=2000)
    ap.add_argument("--inv-temp", type=int, default=2)
    ap.add_argument("--condicoes", nargs="+", default=CONDICOES)
    ap.add_argument("--dtype-pesos", choices=["fp32", "bf16"], default="fp32")
    ap.add_argument("--pedaco-cabeca", type=int, default=1250)
    ap.add_argument("--pedaco-decodificacao", type=int, default=4096)
    ap.add_argument("--rapido", action="store_true", help="teste: 3 prompts (2 comprimentos), 1 semente, 16 tokens, N = 200")
    ap.add_argument("--sem-ppl", action="store_true")
    args = ap.parse_args()
    if args.rapido:
        args.prompts, args.sementes, args.novos_tokens, args.n_amostras = 3, [0], 16, 200
    inicio = time.time()
    device = G.dispositivo()
    tokenizer = carregar_tokenizer(args.modelo)
    modelo = carregar_calm(args.modelo, dtype={"fp32": torch.float32, "bf16": torch.bfloat16}[args.dtype_pesos],
                           device=device)
    k = modelo.patch_size
    prompts = prompts_r2(tokenizer, args.prompts, args.novos_tokens)
    bracos = {c: (lambda c=c: fazer_passo(modelo, c, args.inv_temp, args.n_amostras, args.pedaco_cabeca,
                                          args.pedaco_decodificacao)) for c in args.condicoes}
    geracoes, passos, tempos = D.rodar_bracos(modelo, tokenizer, prompts, bracos, args.sementes, args.novos_tokens, device)
    tempo_calm = time.time() - inicio
    pico = round(torch.cuda.max_memory_allocated() / 1e9, 2) if device == "cuda" else None
    del modelo
    if device == "cuda":
        torch.cuda.empty_cache()
    humanos = D.humanos_como_geracoes(tokenizer, prompts, k)
    juiz_info = None if args.sem_ppl else G.preencher_ppl(geracoes + humanos, device)

    resumo = {"geracao": G.resumir_condicoes(geracoes, passos, args.condicoes), "decodificacao": {}, "pareado": {},
              "humano": {"repeticao_4gramas": float(np.mean([h["repeticao_4gramas"] for h in humanos])),
                         "diversidade_blocos": float(np.mean([h["diversidade_blocos"] for h in humanos]))}}
    if not args.sem_ppl:
        resumo["humano"]["ppl_gpt2_geometrica"] = float(np.exp(np.mean([np.log(h["ppl_gpt2"]) for h in humanos])))
    for cond in args.condicoes:
        ps = [p for p in passos if p["condicao"] == cond]
        r = {"fallback_oficial_contrafactual": D.taxa(passos, cond, "fallback_oficial_contrafactual"),
             "escolhido_entre_candidatos": D.taxa(passos, cond, "escolhido_entre_candidatos"),
             "escolhido_e_o_mais_votado": D.taxa(passos, cond, "escolhido_e_o_mais_votado"),
             "contagem_escolhido_mediana": float(np.median([p["contagem_escolhido"] for p in ps])),
             "diversidade_blocos_media": float(np.mean([g["diversidade_blocos"] for g in geracoes if g["condicao"] == cond]))}
        if cond == "oficial":
            r["fallback_total"] = D.taxa(passos, cond, "fallback_total")
        if cond == "centroide":
            r["norma_centroide_sobre_media_mediana"] = float(np.median([p["norma_centroide_sobre_media"] for p in ps]))
        if cond == "medoide":
            r["medoide_dist_sobre_media"] = float(np.median([p["medoide_dist_media"] / p["dist_media_amostras"] for p in ps]))
        resumo["decodificacao"][cond] = r
    for cond in [c for c in args.condicoes if c != "oficial"]:
        par = {m: G.diferencas_pareadas(geracoes, m, cond, "oficial")
               for m in ("repeticao_4gramas", "the_the_por_100_palavras", "ppl_gpt2", "diversidade_blocos",
                         "primeiro_4grama_repetido_bloco")}
        if not args.sem_ppl:
            par["razao_ppl_geometrica"] = D.razao_ppl(geracoes, cond, "oficial")
            par["razao_ppl_pareada"] = D.razao_ppl_pareada(geracoes, cond, "oficial")
        rep = par["repeticao_4gramas"]["por_prompt_cluster"]
        par["guardas"] = {
            "repeticao_le_oficial_mais_5pp": rep["media"] is not None and rep["media"] <= 0.05,
            "ppl_le_1_3x": None if args.sem_ppl else (par["razao_ppl_geometrica"] or 9e9) <= 1.3,
            "fallback": "relatado em decodificacao (contrafactual oficial e escolhido_entre_candidatos)"}
        resumo["pareado"][f"{cond}-oficial"] = par
    resumo["previsao_registrada"] = ("preferência centróide × oficial < 55% (nula); repetição de 4-gramas do centróide "
                                     "≥ oficial + 5 p.p.; medoide entre os dois. Promoção exige preferência ≥ 60% "
                                     "(IC de Wilson excluindo 50%) e guardas: rep ≤ oficial + 5 p.p., ppl ≤ 1,3×")
    resumo["previsao_rep_centroide_ge_5pp"] = (resumo["pareado"].get("centroide-oficial", {}).get("repeticao_4gramas", {})
                                               .get("por_prompt_cluster", {}).get("media"))
    pares = {f"{c}_vs_oficial": G.pares_para_juiz(geracoes, c, "oficial") for c in args.condicoes if c != "oficial"}
    textos, gab = D.textos_cegos(geracoes)
    config = {**vars(args), "prompts": [{k2: p[k2] for k2 in ("prompt_id", "documento", "prompt_texto")} for p in prompts],
              "prompts_desc": "prompts_r2.py: prompts16.json do G-ancora-pythia (WikiText-103 teste limpo, BOS + 76/80 tokens)",
              "regra_oficial": f"T=1/{args.inv_temp} N={args.n_amostras} (calm_t6.temperatura)",
              "centroide": "argmax do decoder na média das N amostras z (fp32)",
              "medoide": "amostra z_i com menor soma de distâncias L2 às outras (cdist fp32), decodificada por argmax",
              "ruido": "transformers.set_seed(semente) antes de cada braço; mesmo fluxo de ruído do torch nos braços",
              "calculo": "pesos fp32, autocast bf16 (como E8)"}
    meta = metadados("r2 D-centroide-medoide: decodificar centróide/medoide das N amostras na geração",
                     id="r2_D-centroide-medoide",
                     revisao_hf={"modelo": revisao_checkpoint(args.modelo), "autoencoder": revisao_checkpoint("autoencoder")},
                     juiz_ppl=juiz_info, dispositivo=device, segundos_calm=tempo_calm, segundos_por_braco=tempos,
                     segundos_total=time.time() - inicio, pico_memoria_gpu_gb=pico)
    salvar_json(Path(args.saida), {"meta": meta, "config": config, "resumo": resumo, "geracoes": geracoes,
                                   "humanos": humanos, "passos": passos, "pares_juiz": pares,
                                   "textos_para_nota": textos, "gabarito_textos_para_nota": gab})
    for cond in args.condicoes:
        r = resumo["geracao"][cond]
        print(f"{cond:10s} rep4 {r['repeticao_4gramas']:.3f} ppl {r.get('ppl_gpt2_geometrica', float('nan')):.1f} "
              f"div {resumo['decodificacao'][cond]['diversidade_blocos_media']:.2f} "
              f"fallback_cf {resumo['decodificacao'][cond]['fallback_oficial_contrafactual']:.2f}")
    print("salvo em", args.saida, f"({time.time() - inicio:.0f}s)")


if __name__ == "__main__":
    main()
