"""r1 D-filtro-candidatos: no-repeat no espaço dos N blocos candidatos, antes da regra oficial.

Condições (M, T=1/2, N=2000, 4 prompts x sementes 0/1 x 4 continuações x 64 tokens):
  oficial        regra oficial sobre os N candidatos;
  filtro         descarta candidatos que (a) criam 4-grama já presente no contexto (prompt + gerado) ou repetido
                 entre si, ou (b) têm token duplicado adjacente dentro do bloco;
  filtro_emenda  (a) + (b) + (c) 1º token igual ao último token do contexto.
Se nenhum candidato sobra, usa o lote sem filtro (registrado). A regra oficial é a de calm_t6.
Plano: PLANO.md. A métrica principal (nota de coerência) vem dos juízes Claude às cegas: este script grava os
textos e os pares.

Uso: python rodar.py --saida r1_D-filtro-candidatos.json [--modelo m] [--rapido] [--sem-ppl]
"""

from __future__ import annotations

import argparse
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from transformers import set_seed

import g3_comum as G
from calm_t6.registro import metadados, salvar_json
from calm_t6.upstream import carregar_calm, carregar_tokenizer, revisao_checkpoint

CONDICOES = ["oficial", "filtro", "filtro_emenda"]


def rejeita(bloco: tuple, ultimos3: tuple, quatro_gramas: set, emenda: bool) -> str | None:
    """Motivo da rejeição (ou None)."""
    if any(bloco[j] == bloco[j - 1] for j in range(1, len(bloco))):
        return "dup_intrabloco"
    if emenda and ultimos3 and bloco[0] == ultimos3[-1]:
        return "emenda"
    seq = ultimos3 + bloco
    novos = [seq[i:i + 4] for i in range(len(seq) - 3)]
    if any(g in quatro_gramas for g in novos) or len(set(novos)) < len(novos):
        return "4grama"
    return None


def fazer_passo(modelo, cond, inv_temp, n, pedaco_cabeca, pedaco_dec):
    def passo(h, ids, p):
        z = G.amostrar_z(modelo, h, n, pedaco_cabeca)
        b, k = z.shape[0], modelo.patch_size
        blocos = G.decodificar(modelo.ae_model, z.reshape(b * n, -1), pedaco_dec)["argmax"].reshape(b, n, k).tolist()
        escolhidos, infos = [], []
        for i, linha in enumerate(blocos):
            tuplas = [tuple(x) for x in linha]
            cont_all = Counter(tuplas)
            diag = {"fallback_sem_filtro": max(cont_all.values()) < inv_temp,
                    "fracao_top_sem_filtro": max(cont_all.values()) / len(tuplas)}
            if cond != "oficial":
                ctx = ids[i].tolist()
                quatro = {tuple(ctx[j:j + 4]) for j in range(len(ctx) - 3)}
                ultimos3 = tuple(ctx[-3:])
                motivo = {x: rejeita(x, ultimos3, quatro, cond == "filtro_emenda") for x in cont_all}
                restantes = [t for t in tuplas if motivo[t] is None]
                motivos = Counter()
                for x, c in cont_all.items():
                    if motivo[x]:
                        motivos[motivo[x]] += c
                diag.update({"fracao_removida": 1 - len(restantes) / len(tuplas),
                             "removidos_por_motivo": {m: c / len(tuplas) for m, c in motivos.items()},
                             "filtro_esgotado": not restantes})
                if restantes:
                    c_r = Counter(restantes)
                    diag["fallback_com_filtro_contrafactual"] = max(c_r.values()) < inv_temp
                    tuplas = restantes
            bloco, info = G.escolher_oficial(tuplas, inv_temp)
            info.update(diag)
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
    ap.add_argument("--n-amostras", type=int, default=2000)
    ap.add_argument("--inv-temp", type=int, default=2)
    ap.add_argument("--condicoes", nargs="+", default=CONDICOES)
    ap.add_argument("--dtype-pesos", choices=["fp32", "bf16"], default="fp32")
    ap.add_argument("--pedaco-cabeca", type=int, default=1250)
    ap.add_argument("--pedaco-decodificacao", type=int, default=256)
    ap.add_argument("--rapido", action="store_true", help="teste: 1 prompt, 1 semente, 2 contin., 16 tokens, N=200")
    ap.add_argument("--sem-ppl", action="store_true")
    args = ap.parse_args()
    if args.rapido:
        args.sementes, args.continuacoes, args.novos_tokens, args.n_amostras = [0], 2, 16, 200
    inicio = time.time()
    device = G.dispositivo()
    tokenizer = carregar_tokenizer(args.modelo)
    modelo = carregar_calm(args.modelo, dtype={"fp32": torch.float32, "bf16": torch.bfloat16}[args.dtype_pesos],
                           device=device)
    k = modelo.patch_size
    prompts = G.prompts_4()[:1] if args.rapido else G.prompts_4()
    geracoes, passos = [], []
    for cond in args.condicoes:
        for pi, (origem, texto) in enumerate(prompts):
            p_ids = G.ids_cortados(tokenizer, texto, k)
            for s in args.sementes:
                set_seed(s)
                passo = fazer_passo(modelo, cond, args.inv_temp, args.n_amostras, args.pedaco_cabeca,
                                    args.pedaco_decodificacao)
                novos, regs, seg = G.gerar_lote(modelo, p_ids, args.continuacoes, args.novos_tokens, passo, device)
                base = {"condicao": cond, "prompt_id": f"p{pi}", "origem": origem, "semente": s,
                        "prompt_texto": tokenizer.decode(p_ids, skip_special_tokens=True)}
                G.registrar_geracoes(tokenizer, novos, regs, seg, base, p_ids, geracoes, passos, k)
                print(f"{cond:14s} p{pi} s{s}: {seg:6.1f}s | {geracoes[-1]['texto'][:70]!r}", flush=True)
    G.mediana_por_geracao(geracoes, passos)
    tempo_calm = time.time() - inicio
    pico = round(torch.cuda.max_memory_allocated() / 1e9, 2) if device == "cuda" else None
    del modelo
    if device == "cuda":
        torch.cuda.empty_cache()
    juiz_info = None if args.sem_ppl else G.preencher_ppl(geracoes, device)

    resumo = {"geracao": G.resumir_condicoes(geracoes, passos, args.condicoes), "filtro": {}, "pareado": {}}
    for cond in args.condicoes:
        ps = [p for p in passos if p["condicao"] == cond]
        r = {"fallback_total": float(np.mean([bool(p.get("fallback_total")) for p in ps])),
             "fallback_sem_filtro_contrafactual": float(np.mean([p["fallback_sem_filtro"] for p in ps]))}
        if cond != "oficial":
            r["fracao_removida_media"] = float(np.mean([p["fracao_removida"] for p in ps]))
            r["filtro_esgotado"] = float(np.mean([p["filtro_esgotado"] for p in ps]))
            mot = Counter()
            for p in ps:
                mot.update(p["removidos_por_motivo"])
            r["removidos_por_motivo_media"] = {m: v / len(ps) for m, v in mot.items()}
        resumo["filtro"][cond] = r
    for cond in args.condicoes[1:]:
        resumo["pareado"][f"{cond}-oficial"] = {
            m: G.diferencas_pareadas(geracoes, m, cond, "oficial")
            for m in ("repeticao_4gramas", "the_the_por_100_palavras", "ppl_gpt2", "primeiro_4grama_repetido_bloco")}
        ga = [g for g in geracoes if g["condicao"] == cond]
        go = [g for g in geracoes if g["condicao"] == "oficial"]
        if all("ppl_gpt2" in g for g in ga + go) and ga and go:
            resumo["pareado"][f"{cond}-oficial"]["razao_ppl_geometrica"] = float(np.exp(
                np.nanmean([np.log(g["ppl_gpt2"]) for g in ga]) - np.nanmean([np.log(g["ppl_gpt2"]) for g in go])))
    pares = {f"{c}_vs_oficial": G.pares_para_juiz(geracoes, c, "oficial") for c in args.condicoes[1:]}
    rng = random.Random(99)
    textos = [{"id_cego": None, "prompt": g["prompt_texto"], "texto": g["texto"],
               "gabarito": {"condicao": g["condicao"], "prompt_id": g["prompt_id"], "semente": g["semente"],
                            "continuacao": g["continuacao"]}} for g in geracoes]
    rng.shuffle(textos)
    gabarito_textos = {}
    for i, t in enumerate(textos):
        t["id_cego"] = f"t{i:03d}"
        gabarito_textos[t["id_cego"]] = t.pop("gabarito")   # gabarito fora da lista que vai aos juízes
    config = {**vars(args), "prompts": [t for _, t in prompts],
              "filtro": "(a) 4-grama novo já no contexto ou repetido entre si; (b) duplicação adjacente no bloco; "
                        "(c, só filtro_emenda) 1º token == último do contexto; esgotado -> lote sem filtro",
              "regra": f"oficial T=1/{args.inv_temp} N={args.n_amostras} sobre os candidatos restantes",
              "calculo": "pesos fp32, autocast bf16 (como E8)"}
    meta = metadados("r1 D-filtro-candidatos: no-repeat no espaço dos N blocos", id="r1_D-filtro-candidatos",
                     revisao_hf={"modelo": revisao_checkpoint(args.modelo), "autoencoder": revisao_checkpoint("autoencoder")},
                     juiz_ppl=juiz_info, dispositivo=device, segundos_calm=tempo_calm,
                     segundos_total=time.time() - inicio, pico_memoria_gpu_gb=pico)
    salvar_json(Path(args.saida), {"meta": meta, "config": config, "resumo": resumo, "geracoes": geracoes,
                                   "passos": passos, "pares_juiz": pares, "textos_para_nota": textos,
                                   "gabarito_textos_para_nota": gabarito_textos})
    for cond in args.condicoes:
        r = resumo["geracao"][cond]
        print(f"{cond:14s} rep4 {r['repeticao_4gramas']:.3f} the-the {r['the_the_por_100_palavras']:.2f} "
              f"fallback {resumo['filtro'][cond]['fallback_total']:.2f}")
    print("salvo em", args.saida, f"({time.time() - inicio:.0f}s)")


if __name__ == "__main__":
    main()
