"""r1 B-thethe-fase-decoder (N1): duplicações por posição com ids reais e restrição na decodificação z→tokens.

Condições (M, T=1/2, N=2000, 4 prompts x sementes 0/1 x 4 continuações x 64 tokens):
  oficial         argmax do decoder em cada posição (regra do código oficial);
  restrito_pos4   se o argmax da posição 4 repete o token da posição 3, usa o 2º logit;
  restrito_todas  nenhuma posição repete a anterior (posições 2-4 dentro do bloco e a 1ª em relação ao último
                  token do contexto), usando o 2º logit.
A regra vale para os N candidatos antes da votação (regra oficial calm_t6). Por passo grava a margem p1 − p2 do
decoder em cada posição para o bloco escolhido (média sobre as amostras que votaram nele) e se o bloco escolhido
tem duplicação 3→4. Plano: PLANO.md.

Uso: python rodar.py --saida r1_B-thethe-fase-decoder.json [--modelo m] [--rapido] [--sem-ppl]
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from transformers import set_seed

import g3_comum as G
from calm_t6.registro import metadados, salvar_json
from calm_t6.upstream import carregar_calm, carregar_tokenizer, revisao_checkpoint

CONDICOES = ["oficial", "restrito_pos4", "restrito_todas"]


def aplicar_regra(dec: dict, regra: str, ultimo: torch.Tensor) -> torch.Tensor:
    """dec: argmax/segundo (B, n, K); ultimo: (B,) último token do contexto. Devolve blocos (B, n, K)."""
    am = dec["argmax"].clone()
    sg = dec["segundo"]
    if regra == "oficial":
        return am
    if regra == "restrito_pos4":
        rep = am[..., 3] == am[..., 2]
        am[..., 3] = torch.where(rep, sg[..., 3], am[..., 3])
        return am
    # restrito_todas: sequencial, usando o token já corrigido da posição anterior
    rep0 = am[..., 0] == ultimo[:, None]
    am[..., 0] = torch.where(rep0, sg[..., 0], am[..., 0])
    for j in range(1, am.shape[-1]):
        rep = am[..., j] == am[..., j - 1]
        am[..., j] = torch.where(rep, sg[..., j], am[..., j])
    return am


def fazer_passo(modelo, regra, inv_temp, n, pedaco_cabeca, pedaco_dec):
    def passo(h, ids, p):
        z = G.amostrar_z(modelo, h, n, pedaco_cabeca)
        b, k = z.shape[0], modelo.patch_size
        dec = G.decodificar(modelo.ae_model, z.reshape(b * n, -1), pedaco_dec, top2=True)
        dec = {c: v.reshape(b, n, k) for c, v in dec.items()}
        blocos = aplicar_regra(dec, regra, ids[:, -1])
        margem = (dec["p1"] - dec["p2"])                                   # (B, n, K) do argmax original
        alterados = (blocos != dec["argmax"]).any(-1).float().mean(-1)     # fração de candidatos mudados pela regra
        escolhidos, infos = [], []
        for i, linha in enumerate(blocos.tolist()):
            tuplas = [tuple(x) for x in linha]
            bloco, info = G.escolher_oficial(tuplas, inv_temp)
            eleitores = torch.tensor([t == bloco for t in tuplas], device=margem.device)
            m_esc = margem[i][eleitores].mean(0).tolist()
            am_esc = dec["argmax"][i][eleitores][0].tolist()   # argmax original de um eleitor
            info.update({"bloco": list(bloco), "margem_por_posicao": m_esc,
                         "dup_34": int(bloco[3] == bloco[2]), "dup_23": int(bloco[2] == bloco[1]),
                         "dup_12": int(bloco[1] == bloco[0]), "dup_fronteira": int(bloco[0] == int(ids[i, -1])),
                         "argmax_original_dup_34": int(am_esc[3] == am_esc[2]),
                         "fracao_candidatos_alterados": float(alterados[i])})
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
    ap.add_argument("--pedaco-decodificacao", type=int, default=128)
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
                print(f"{cond:15s} p{pi} s{s}: {seg:6.1f}s | {geracoes[-1]['texto'][:70]!r}", flush=True)
    G.mediana_por_geracao(geracoes, passos)
    tempo_calm = time.time() - inicio
    pico = round(torch.cuda.max_memory_allocated() / 1e9, 2) if device == "cuda" else None
    del modelo
    if device == "cuda":
        torch.cuda.empty_cache()
    juiz_info = None if args.sem_ppl else G.preencher_ppl(geracoes, device)

    resumo = {"geracao": G.resumir_condicoes(geracoes, passos, args.condicoes), "duplicacoes": {}, "margem": {},
              "pareado": {}}
    for cond in args.condicoes:
        gs = [g for g in geracoes if g["condicao"] == cond]
        r = {}
        for tipo in ("todas", "alfa", "the"):
            c = np.sum([g["duplicacoes"][tipo] for g in gs], axis=0).astype(int).tolist()
            tot = int(sum(c))
            r[tipo] = {"contagens_pos_i%4": c, "total": tot,
                       "fracao_pos3": c[3] / tot if tot else None, "ic95_pos3": G.ic_binomial(c[3], tot),
                       "fracao_fronteira_pos0": c[0] / tot if tot else None, "ic95_pos0": G.ic_binomial(c[0], tot)}
        resumo["duplicacoes"][cond] = r
        ps = [p for p in passos if p["condicao"] == cond and "margem_por_posicao" in p]
        com = [p["margem_por_posicao"][3] for p in ps if p["dup_34"]]
        sem = [p["margem_por_posicao"][3] for p in ps if not p["dup_34"]]
        resumo["margem"][cond] = {
            "n_blocos_dup34": len(com), "n_blocos_sem_dup34": len(sem),
            "fracao_margem4_menor_0.2_com_dup34": float(np.mean([m < 0.2 for m in com])) if com else None,
            "fracao_margem4_menor_0.2_sem_dup34": float(np.mean([m < 0.2 for m in sem])) if sem else None,
            "margem4_mediana_com_dup34": float(np.median(com)) if com else None,
            "margem4_mediana_sem_dup34": float(np.median(sem)) if sem else None,
            "margem_mediana_por_posicao": np.median([p["margem_por_posicao"] for p in ps], axis=0).tolist() if ps else None,
            "fracao_candidatos_alterados_media": float(np.mean([p["fracao_candidatos_alterados"] for p in ps])) if ps else None}
    for cond in args.condicoes[1:]:
        resumo["pareado"][f"{cond}-oficial"] = {
            m: G.diferencas_pareadas(geracoes, m, cond, "oficial")
            for m in ("the_the_por_100_palavras", "repeticao_4gramas", "ppl_gpt2", "fracao_bloco_mais_votado_mediana")}
        ga = [g for g in geracoes if g["condicao"] == cond]
        go = [g for g in geracoes if g["condicao"] == "oficial"]
        if ga and go and all("ppl_gpt2" in g for g in ga + go):
            la = np.nanmean([np.log(g["ppl_gpt2"]) for g in ga])
            lo = np.nanmean([np.log(g["ppl_gpt2"]) for g in go])
            resumo["pareado"][f"{cond}-oficial"]["razao_ppl_geometrica"] = float(np.exp(la - lo))
        tt_a = np.mean([g["the_the_por_100_palavras"] for g in ga]) if ga else None
        tt_o = np.mean([g["the_the_por_100_palavras"] for g in go]) if go else None
        resumo["pareado"][f"{cond}-oficial"]["corte_relativo_the_the"] = \
            (1 - tt_a / tt_o) if (tt_o and tt_a is not None) else None
    pares = {f"{c}_vs_oficial": G.pares_para_juiz(geracoes, c, "oficial") for c in args.condicoes[1:]}
    config = {**vars(args), "prompts": [t for _, t in prompts],
              "regra": f"oficial T=1/{args.inv_temp} N={args.n_amostras} sobre os candidatos já com a regra do decoder",
              "posicao": "i % 4 do 2º token da duplicação (0 = fronteira; 3 = entre o 3º e o 4º do mesmo bloco)",
              "margem": "p1 − p2 (softmax do decoder) do argmax original, média sobre as amostras que votaram no bloco",
              "calculo": "pesos fp32, autocast bf16 (como E8)"}
    meta = metadados("r1 B-thethe-fase-decoder: duplicações com ids reais e restrição no decoder",
                     id="r1_B-thethe-fase-decoder",
                     revisao_hf={"modelo": revisao_checkpoint(args.modelo), "autoencoder": revisao_checkpoint("autoencoder")},
                     juiz_ppl=juiz_info, dispositivo=device, segundos_calm=tempo_calm,
                     segundos_total=time.time() - inicio, pico_memoria_gpu_gb=pico)
    salvar_json(Path(args.saida), {"meta": meta, "config": config, "resumo": resumo, "geracoes": geracoes,
                                   "passos": passos, "pares_juiz": pares})
    for cond in args.condicoes:
        print(cond, "dups alfa", resumo["duplicacoes"][cond]["alfa"]["contagens_pos_i%4"],
              "the-the", round(resumo["geracao"][cond]["the_the_por_100_palavras"], 3))
    print("salvo em", args.saida, f"({time.time() - inicio:.0f}s)")


if __name__ == "__main__":
    main()
