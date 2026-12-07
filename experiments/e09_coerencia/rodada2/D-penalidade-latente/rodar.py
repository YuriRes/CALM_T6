"""r2 D-penalidade-latente: penalidade de repetição no espaço latente, w_i = exp(−λ · max_t cos(ẑ_i, μ_t)).

μ_t = média do encoder (posterior) de cada bloco JÁ GERADO nesta continuação (o prompt não entra, salvo
--incluir-prompt). ẑ_i (padrão --espaco mu_bloco) = μ_enc(dec(z_i)), o candidato i re-projetado no manifold do
autoencoder (média do encoder do bloco decodificado). Com --espaco z_bruto, ẑ_i = z_i (amostra crua da cabeça): o teste
rápido mostrou cos(z_i, μ_t) ≈ 0,06 (p90 0,17) mesmo para o bloco escolhido, porque as amostras ficam a ~3,4σ (r1_F);
com λ ≤ 1 o peso médio fica em 0,94–0,97 e a penalidade crua quase não age. O cos(z_i, μ_t) cru é sempre registrado. A regra oficial T = 1/2 escolhe um bloco b com peso C(c_b, 2) entre os
que têm c_b ≥ 2 (senão, fallback ∝ c_b). Versão repesada: peso de par Σ_{i<j ∈ b} w_i w_j = (W_b² − Q_b)/2, com
W_b = Σ w_i e Q_b = Σ w_i²; no fallback, ∝ W_b. Com λ = 0 coincide com a oficial em distribuição (no teste rápido, o braço pen_0 confere p_escolhido_repesado == p_escolhido_sem_peso).

Braços (CALM-M, 16 prompts de prompts_r2 (os do G-ancora-pythia) × sementes 0/1, 160 tokens, N = 2000, mesmo ruído):
  oficial   regra oficial (compartilhada com o D-centroide-medoide: mesmo código, prompts e sementes);
  pen_0.5   λ = 0,5;   pen_1   λ = 1;
  filtro    D-filtro da rodada 1 (a: 4-grama novo já no contexto ou repetido; b: duplicação adjacente no bloco), 160 tokens.
Plano: PLANO.md. A métrica principal (escolha forçada pareada) é julgada depois: este script grava textos e pares.

Uso: python rodar.py --saida r2_D-penalidade-latente.json [--modelo m] [--rapido] [--sem-ppl]
"""

from __future__ import annotations

import argparse
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import d_comum as D
import g3_comum as G
from calm_t6.registro import metadados, salvar_json
from calm_t6.upstream import carregar_calm, carregar_tokenizer, revisao_checkpoint
from prompts_r2 import prompts_r2

CONDICOES = ["oficial", "pen_0.5", "pen_1", "filtro"]


def rejeita(bloco: tuple, ultimos3: tuple, quatro_gramas: set) -> str | None:
    """D-filtro (r1), condição 'filtro' = (a) + (b)."""
    if any(bloco[j] == bloco[j - 1] for j in range(1, len(bloco))):
        return "dup_intrabloco"
    seq = ultimos3 + bloco
    novos = [seq[i:i + 4] for i in range(len(seq) - 3)]
    if any(g in quatro_gramas for g in novos) or len(set(novos)) < len(novos):
        return "4grama"
    return None


def escolher_repesado(tuplas: list[tuple], w: list[float]) -> tuple[tuple, dict]:
    """Regra oficial T = 1/2 com peso de par Σ w_i w_j (ver docstring do módulo)."""
    W, Q, c = defaultdict(float), defaultdict(float), Counter()
    for t, wi in zip(tuplas, w):
        W[t] += wi
        Q[t] += wi * wi
        c[t] += 1
    cand = [t for t in c if c[t] >= 2]
    if cand:
        pesos = [(W[t] ** 2 - Q[t]) / 2 for t in cand]
        pesos0 = [c[t] * (c[t] - 1) / 2 for t in cand]
        esc = random.choices(cand, weights=pesos, k=1)[0]
        i = cand.index(esc)
        return esc, {"fallback_total": False, "p_escolhido_repesado": pesos[i] / sum(pesos),
                     "p_escolhido_sem_peso": pesos0[i] / sum(pesos0)}
    chaves = list(c)
    pesos = [W[t] for t in chaves]
    esc = random.choices(chaves, weights=pesos, k=1)[0]
    i = chaves.index(esc)
    return esc, {"fallback_total": True, "p_escolhido_repesado": pesos[i] / sum(pesos),
                 "p_escolhido_sem_peso": c[esc] / len(tuplas)}


def fazer_passo(modelo, cond, inv_temp, n, pedaco_cabeca, pedaco_dec, incluir_prompt, prompt_len, espaco="mu_bloco"):
    ae = modelo.ae_model
    lam = float(cond.split("_")[1]) if cond.startswith("pen_") else None
    estado = {"mu": None}

    def mu_de(blocos: torch.Tensor) -> torch.Tensor:          # (B, K) -> (B, D) fp32
        with torch.autocast(device_type=blocos.device.type, enabled=False):
            return G._posterior_pedaco(ae, blocos)[0]

    def passo(h, ids, p):
        b, k = h.shape[0], modelo.patch_size
        if p == 0:
            estado["mu"] = None
            if incluir_prompt:
                pr = ids.reshape(b, -1, k)                        # no passo 0, ids = só o prompt
                estado["mu"] = torch.stack([mu_de(pr[:, j]) for j in range(pr.shape[1])], 1)
        z = G.amostrar_z(modelo, h, n, pedaco_cabeca)
        cand_t = G.decodificar(ae, z.reshape(b * n, -1), pedaco_dec)["argmax"].reshape(b, n, k)
        cand = cand_t.tolist()
        prev = estado["mu"]
        cos = cos_bruto = None
        if prev is not None:
            pn = F.normalize(prev, dim=-1)                                                   # (B, t, D)
            cos_bruto = torch.einsum("bnd,btd->bnt", F.normalize(z.float(), dim=-1), pn).amax(-1)   # (B, n)
            if espaco == "z_bruto":
                cos = cos_bruto
            else:                                # mu_bloco (calculado em todos os braços, como diagnóstico)
                uni, inv = torch.unique(cand_t.reshape(b * n, k), dim=0, return_inverse=True)
                mu_u = torch.cat([mu_de(uni[j:j + 4096]) for j in range(0, uni.shape[0], 4096)])   # (U, D)
                cos_u = torch.einsum("ud,btd->but", F.normalize(mu_u, dim=-1), pn).amax(-1)         # (B, U)
                cos = torch.gather(cos_u, 1, inv.reshape(b, n))                                     # (B, n)
        escolhidos, infos = [], []
        for i in range(b):
            tuplas = [tuple(x) for x in cand[i]]
            cont = Counter(tuplas)
            info = {"fallback_oficial_contrafactual": max(cont.values()) < inv_temp,
                    "fracao_bloco_mais_votado": max(cont.values()) / n, "blocos_distintos": len(cont)}
            if cos is not None:
                ci = cos[i]
                info.update(maxcos_media_candidatos=float(ci.float().mean()), maxcos_p90_candidatos=float(ci.float().quantile(0.9)),
                            fracao_candidatos_cos_gt_0_9=float((ci > 0.9).float().mean()),
                            maxcos_bruto_media_candidatos=float(cos_bruto[i].float().mean()),
                            maxcos_bruto_p90_candidatos=float(cos_bruto[i].float().quantile(0.9)))
            if cond == "oficial":
                bloco, inf = G.escolher_oficial(tuplas, inv_temp)
                info["fallback_total"] = inf.get("fallback_total")
            elif lam is not None:
                w = [1.0] * n if cos is None else torch.exp(-lam * cos[i]).tolist()
                bloco, inf = escolher_repesado(tuplas, w)
                info.update(inf)
                if cos is not None:
                    info["peso_medio"] = float(np.mean(w))
            else:   # filtro
                ctx = ids[i].tolist()
                quatro = {tuple(ctx[j:j + 4]) for j in range(len(ctx) - 3)}
                ult = tuple(ctx[-3:])
                motivo = {x: rejeita(x, ult, quatro) for x in cont}
                restantes = [t for t in tuplas if motivo[t] is None]
                info.update(fracao_removida=1 - len(restantes) / n, filtro_esgotado=not restantes)
                bloco, inf = G.escolher_oficial(restantes if restantes else tuplas, inv_temp)
                info["fallback_total"] = inf.get("fallback_total")
            info["bloco"] = list(bloco)
            escolhidos.append(bloco)
            infos.append(info)
        bt = torch.tensor(escolhidos, device=h.device)
        mu_novo = mu_de(bt)                                                          # (B, D)
        if prev is not None:
            mc = (F.normalize(mu_novo, dim=-1).unsqueeze(1) * F.normalize(prev, dim=-1)).sum(-1).amax(-1)
            for i in range(b):
                infos[i]["maxcos_escolhido_mu"] = float(mc[i])
            if cos is not None:
                for i in range(b):   # cos médio das amostras que decodificam no bloco escolhido
                    sel = [j for j in range(n) if tuple(cand[i][j]) == tuple(escolhidos[i])]
                    if sel:
                        infos[i]["maxcos_amostras_do_escolhido"] = float(cos[i, sel].mean())
        estado["mu"] = mu_novo.unsqueeze(1) if prev is None else torch.cat([prev, mu_novo.unsqueeze(1)], 1)
        return bt.cpu(), infos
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
    ap.add_argument("--incluir-prompt", action="store_true", help="μ dos blocos do prompt também entram na penalidade")
    ap.add_argument("--espaco", choices=["mu_bloco", "z_bruto"], default="mu_bloco",
                    help="ẑ_i = μ_enc(dec(z_i)) (padrão) ou a amostra crua z_i")
    ap.add_argument("--dtype-pesos", choices=["fp32", "bf16"], default="fp32")
    ap.add_argument("--pedaco-cabeca", type=int, default=1250)
    ap.add_argument("--pedaco-decodificacao", type=int, default=4096)
    ap.add_argument("--rapido", action="store_true", help="teste: 3 prompts (2 comprimentos), 1 semente, 16 tokens, N = 200, + braço pen_0")
    ap.add_argument("--sem-ppl", action="store_true")
    args = ap.parse_args()
    if args.inv_temp != 2:
        raise SystemExit("a regra repesada está implementada só para T = 1/2")
    if args.rapido:
        args.prompts, args.sementes, args.novos_tokens, args.n_amostras = 3, [0], 16, 200
        args.condicoes = list(dict.fromkeys(args.condicoes + ["pen_0"]))
    inicio = time.time()
    device = G.dispositivo()
    tokenizer = carregar_tokenizer(args.modelo)
    modelo = carregar_calm(args.modelo, dtype={"fp32": torch.float32, "bf16": torch.bfloat16}[args.dtype_pesos],
                           device=device)
    k = modelo.patch_size
    prompts = prompts_r2(tokenizer, args.prompts, args.novos_tokens)
    plen = None
    bracos = {c: (lambda c=c: fazer_passo(modelo, c, args.inv_temp, args.n_amostras, args.pedaco_cabeca,
                                          args.pedaco_decodificacao, args.incluir_prompt, plen, args.espaco)) for c in args.condicoes}
    geracoes, passos, tempos = D.rodar_bracos(modelo, tokenizer, prompts, bracos, args.sementes, args.novos_tokens, device)
    tempo_calm = time.time() - inicio
    pico = round(torch.cuda.max_memory_allocated() / 1e9, 2) if device == "cuda" else None
    del modelo
    if device == "cuda":
        torch.cuda.empty_cache()
    humanos = D.humanos_como_geracoes(tokenizer, prompts, k)
    juiz_info = None if args.sem_ppl else G.preencher_ppl(geracoes + humanos, device)

    def med(cond, campo):
        v = [p[campo] for p in passos if p["condicao"] == cond and campo in p and p[campo] is not None]
        return float(np.mean(v)) if v else None

    resumo = {"geracao": G.resumir_condicoes(geracoes, passos, args.condicoes), "amostrador": {}, "pareado": {},
              "humano": {"repeticao_4gramas": float(np.mean([h["repeticao_4gramas"] for h in humanos])),
                         "diversidade_blocos": float(np.mean([h["diversidade_blocos"] for h in humanos]))}}
    if not args.sem_ppl:
        resumo["humano"]["ppl_gpt2_geometrica"] = float(np.exp(np.mean([np.log(h["ppl_gpt2"]) for h in humanos])))
    for cond in args.condicoes:
        resumo["amostrador"][cond] = {
            "fallback_total": D.taxa(passos, cond, "fallback_total"),
            "fallback_oficial_contrafactual": D.taxa(passos, cond, "fallback_oficial_contrafactual"),
            "diversidade_blocos_media": float(np.mean([g["diversidade_blocos"] for g in geracoes if g["condicao"] == cond])),
            **{c: med(cond, c) for c in ("maxcos_media_candidatos", "maxcos_p90_candidatos", "fracao_candidatos_cos_gt_0_9",
                                         "maxcos_bruto_media_candidatos", "maxcos_bruto_p90_candidatos", "maxcos_escolhido_mu",
                                         "maxcos_amostras_do_escolhido", "peso_medio", "p_escolhido_repesado",
                                         "p_escolhido_sem_peso", "fracao_removida")},
            "filtro_esgotado": D.taxa(passos, cond, "filtro_esgotado")}
    fb_of = resumo["amostrador"]["oficial"]["fallback_total"] if "oficial" in args.condicoes else None
    for cond in [c for c in args.condicoes if c != "oficial"]:
        par = {m: G.diferencas_pareadas(geracoes, m, cond, "oficial")
               for m in ("repeticao_4gramas", "the_the_por_100_palavras", "ppl_gpt2", "diversidade_blocos",
                         "primeiro_4grama_repetido_bloco")}
        if not args.sem_ppl:
            par["razao_ppl_geometrica"] = D.razao_ppl(geracoes, cond, "oficial")
            par["razao_ppl_pareada"] = D.razao_ppl_pareada(geracoes, cond, "oficial")
        rep_o = resumo["geracao"]["oficial"]["repeticao_4gramas"]
        rep_c = resumo["geracao"][cond]["repeticao_4gramas"]
        fb = resumo["amostrador"][cond]["fallback_total"]
        par["reducao_relativa_repeticao"] = (1 - rep_c / rep_o) if rep_o else None
        par["guardas"] = {"ppl_le_1_3x": None if args.sem_ppl else (par["razao_ppl_geometrica"] or 9e9) <= 1.3,
                          "fallback_sobe_le_10pp": None if (fb is None or fb_of is None) else fb - fb_of <= 0.10,
                          "diversidade_blocos": "relatada em amostrador"}
        par["previsao_rep_menos_50pc"] = par["reducao_relativa_repeticao"] is not None and par["reducao_relativa_repeticao"] >= 0.5
        resumo["pareado"][f"{cond}-oficial"] = par
    resumo["previsao_registrada"] = ("repetição de 4-gramas −≥50% contra o oficial com ppl GPT-2 ≤ 1,3×; preferência "
                                     "< 60% esperada. Promoção exige preferência ≥ 60% (IC de Wilson excluindo 50%), ppl ≤ 1,3×, "
                                     "fallback sem subir > 10 p.p., diversidade de blocos relatada")
    pares = {f"{c}_vs_oficial": G.pares_para_juiz(geracoes, c, "oficial") for c in args.condicoes if c != "oficial"}
    textos, gab = D.textos_cegos(geracoes)
    config = {**vars(args), "prompts": [{k2: p[k2] for k2 in ("prompt_id", "documento", "prompt_texto")} for p in prompts],
              "prompts_desc": "prompts_r2.py: prompts16.json do G-ancora-pythia (WikiText-103 teste limpo, BOS + 76/80 tokens)",
              "penalidade": "w_i = exp(−λ max_t cos(ẑ_i, μ_t)), μ_t = média do encoder dos blocos já gerados (fp32); "
                            "ẑ_i = μ_enc(dec(z_i)) se espaco = mu_bloco, z_i se z_bruto; "
                            "peso de par Σ w_i w_j entre candidatos com c ≥ 2; fallback ∝ Σ w_i",
              "filtro": "D-filtro r1 (a) + (b), lote sem filtro se esgotar",
              "ruido": "transformers.set_seed(semente) antes de cada braço",
              "calculo": "pesos fp32, autocast bf16 (como E8)"}
    meta = metadados("r2 D-penalidade-latente: penalidade de repetição latente nos candidatos", id="r2_D-penalidade-latente",
                     revisao_hf={"modelo": revisao_checkpoint(args.modelo), "autoencoder": revisao_checkpoint("autoencoder")},
                     juiz_ppl=juiz_info, dispositivo=device, segundos_calm=tempo_calm, segundos_por_braco=tempos,
                     segundos_total=time.time() - inicio, pico_memoria_gpu_gb=pico)
    salvar_json(Path(args.saida), {"meta": meta, "config": config, "resumo": resumo, "geracoes": geracoes,
                                   "humanos": humanos, "passos": passos, "pares_juiz": pares,
                                   "textos_para_nota": textos, "gabarito_textos_para_nota": gab})
    for cond in args.condicoes:
        r, a = resumo["geracao"][cond], resumo["amostrador"][cond]
        print(f"{cond:8s} rep4 {r['repeticao_4gramas']:.3f} ppl {r.get('ppl_gpt2_geometrica', float('nan')):.1f} "
              f"div {a['diversidade_blocos_media']:.2f} fallback {a['fallback_total']} maxcos_cand {a['maxcos_media_candidatos']} "
              f"maxcos_esc {a['maxcos_escolhido_mu']}")
    print("salvo em", args.saida, f"({time.time() - inicio:.0f}s)")


if __name__ == "__main__":
    main()
