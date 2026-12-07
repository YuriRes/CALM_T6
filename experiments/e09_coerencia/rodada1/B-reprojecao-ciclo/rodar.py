"""r1 B-reprojecao-ciclo: filtrar amostras fora da variedade do autoencoder por consistência de ciclo.

r(z) = ||(z − mu_enc(dec(z))) / sigma_enc(dec(z))||, dec = argmax do decoder. Limiar = percentil 99 de r no
posterior verdadeiro (z = mu + sigma·eps de 4000 blocos humanos do WikiText-103 teste, fora dos documentos do E8),
calibrado no início do run, antes de qualquer geração (também há `calibracao_local.json`, feito em CPU, para
comparação). Condições (M, T=1/2, 5 prompts do E8 x sementes 0/1 x 4 continuações x 64 tokens):
  oficial200, oficial2000      regra oficial com N = 200 / 2000;
  filtrado200, filtrado2000    descarta amostras com r > limiar antes da regra oficial (esgotado -> lote inteiro).
Por passo, no MESMO lote: fração off-manifold, fração top e fallback com e sem filtro (contrafactual).
Plano: PLANO.md.

Uso: python rodar.py --saida r1_B-reprojecao-ciclo.json [--modelo m] [--rapido] [--sem-ppl]
     python rodar.py --so-calibrar --saida calibracao_local.json   (só a calibração, sem o CALM inteiro)
"""

from __future__ import annotations

import argparse
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from transformers import set_seed

import g3_comum as G
from calm_t6.registro import metadados, salvar_json
from calm_t6.upstream import carregar_autoencoder, carregar_calm, carregar_tokenizer, revisao_checkpoint

# (nome, N, filtro): filtro False | "absoluto" (r <= limiar p99 do posterior) | "relativo" (r <= mediana do passo)
CONDICOES = [("oficial200", 200, False), ("oficial2000", 2000, False), ("filtrado200", 200, "absoluto"),
             ("filtrado2000", 2000, "absoluto"), ("relativo200", 200, "relativo"), ("relativo2000", 2000, "relativo"),
             ("metade2000", 2000, "metade")]
# metade2000 (emenda do revisor): mantém as primeiras N/2 amostras do lote (amostras i.i.d. => metade aleatória),
# controle de "ter N/2 amostras" para o relativo2000 sem filtrar por r.


@torch.no_grad()
def calibrar(ae, tokenizer, device, n_blocos=4000, semente=0, autocast=True) -> dict:
    blocos = G.blocos_humanos(tokenizer, n_blocos, ae.patch_size, excluir=tuple(G.indices_docs_e8())).to(device)
    mu, sigma = G.posterior(ae, blocos)
    g = torch.Generator(device="cpu").manual_seed(semente)
    eps = torch.randn(mu.shape, generator=g).to(device)
    ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if (autocast and device == "cuda") \
        else torch.autocast(device_type="cpu", enabled=False)
    saida = {}
    for nome, z in (("posterior_amostra", mu + sigma * eps), ("posterior_media", mu)):
        with ctx:
            toks = G.decodificar(ae, z)["argmax"]
        r = G.r_ciclo(ae, z, toks).cpu().numpy()
        saida[nome] = {"percentis": {str(p): float(np.percentile(r, p)) for p in (50, 90, 95, 99, 99.9)},
                       "media": float(r.mean()), "reconstrucao_exata": float((toks == blocos).all(-1).float().mean())}
    s = sigma.float()
    saida.update({"limiar_p99": saida["posterior_amostra"]["percentis"]["99"], "n_blocos": n_blocos,
                  "sigma_media": float(s.mean()), "sigma_por_dim_media": s.mean(0).tolist(),
                  "dim_latente": int(mu.shape[-1]), "sqrt_dim": float(mu.shape[-1] ** 0.5)})
    return saida


def fazer_passo(modelo, n, filtrar, limiar, inv_temp, pedaco_cabeca, pedaco_dec):
    def passo(h, ids, p):
        z = G.amostrar_z(modelo, h, n, pedaco_cabeca)
        b, k = z.shape[0], modelo.patch_size
        zf = z.reshape(b * n, -1)
        toks = G.decodificar(modelo.ae_model, zf, pedaco_dec)["argmax"]
        r = G.r_ciclo(modelo.ae_model, zf, toks).reshape(b, n)
        blocos = toks.reshape(b, n, k).tolist()
        escolhidos, infos = [], []
        for i, linha in enumerate(blocos):
            tuplas = [tuple(x) for x in linha]
            r_i = r[i].tolist()
            corte = float(np.median(r_i)) if filtrar == "relativo" else limiar
            fracao_off = float(np.mean([x > limiar for x in r_i]))
            if filtrar == "metade":
                dentro = [j < len(r_i) // 2 for j in range(len(r_i))]
            else:
                dentro = [x <= corte for x in r_i]
            c_metade = Counter(tuplas[: len(tuplas) // 2])
            filtradas = [t for t, d in zip(tuplas, dentro) if d]
            c_all = Counter(tuplas)
            diag = {"fracao_off": fracao_off, "fracao_mantida": len(filtradas) / len(tuplas),
                    "r_mediana": float(np.median(r_i)),
                    "r_percentis_5_25_75_95": [float(x) for x in np.percentile(r_i, [5, 25, 75, 95])],
                    "fracao_top_sem_filtro": max(c_all.values()) / len(tuplas),
                    "fallback_sem_filtro": max(c_all.values()) < inv_temp, "filtro_esgotado": not filtradas,
                    "fracao_top_metade_aleatoria": max(c_metade.values()) / (len(tuplas) // 2),
                    "fallback_metade_aleatoria": max(c_metade.values()) < inv_temp}
            if filtradas:
                c_f = Counter(filtradas)
                diag.update({"fracao_top_com_filtro": max(c_f.values()) / len(filtradas),
                             "contagem_top_com_filtro": max(c_f.values()),
                             "fallback_com_filtro": max(c_f.values()) < inv_temp})
                # o bloco mais votado sem filtro sobrevive ao filtro?
                top = c_all.most_common(1)[0][0]
                diag["top_sem_filtro_sobrevive"] = top in c_f
            usar = filtradas if (filtrar and filtradas) else tuplas
            bloco, info = G.escolher_oficial(usar, inv_temp)
            info.update(diag)
            info["bloco"] = list(bloco)
            info["r_do_escolhido_mediana"] = float(np.median([r_i[j] for j, t in enumerate(tuplas) if t == bloco]))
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
    ap.add_argument("--dtype-pesos", choices=["fp32", "bf16"], default="fp32")
    ap.add_argument("--pedaco-cabeca", type=int, default=1250)
    ap.add_argument("--pedaco-decodificacao", type=int, default=256)
    ap.add_argument("--so-calibrar", action="store_true")
    ap.add_argument("--rapido", action="store_true", help="teste: 1 prompt, 1 semente, 2 contin., 16 tokens, N/10")
    ap.add_argument("--sem-ppl", action="store_true")
    args = ap.parse_args()
    inicio = time.time()
    device = G.dispositivo()
    tokenizer = carregar_tokenizer(args.modelo)
    if args.so_calibrar:
        ae = carregar_autoencoder(device=device)
        cal = calibrar(ae, tokenizer, device, args.n_calibracao, autocast=False)
        meta = metadados("r1 B-reprojecao-ciclo: calibração local do limiar de r (posterior humano)",
                         id="r1_B-reprojecao-ciclo_calibracao", dispositivo=device, segundos_total=time.time() - inicio)
        salvar_json(Path(args.saida), {"meta": meta, "config": vars(args), "calibracao": cal})
        print({k: v for k, v in cal.items() if k != "sigma_por_dim_media"})
        return
    condicoes = CONDICOES
    if args.rapido:
        args.sementes, args.continuacoes, args.novos_tokens = [0], 2, 16
        condicoes = [(c, n // 10, f) for c, n, f in CONDICOES]
    nomes_cond = [c for c, _, _ in condicoes]
    assert nomes_cond[:2] == ["oficial200", "oficial2000"]
    modelo = carregar_calm(args.modelo, dtype={"fp32": torch.float32, "bf16": torch.bfloat16}[args.dtype_pesos],
                           device=device)
    k = modelo.patch_size
    cal = calibrar(modelo.ae_model, tokenizer, device, args.n_calibracao)
    limiar = cal["limiar_p99"]
    print(f"limiar p99 = {limiar:.3f} (calibração: {time.time() - inicio:.0f}s)", flush=True)
    prompts = G.prompts_e8()[:1] if args.rapido else G.prompts_e8()
    geracoes, passos = [], []
    for cond, n, filtrar in condicoes:
        for pi, (origem, texto) in enumerate(prompts):
            p_ids = G.ids_cortados(tokenizer, texto, k)
            for s in args.sementes:
                set_seed(s)
                passo = fazer_passo(modelo, n, filtrar, limiar, args.inv_temp, args.pedaco_cabeca,
                                    args.pedaco_decodificacao)
                novos, regs, seg = G.gerar_lote(modelo, p_ids, args.continuacoes, args.novos_tokens, passo, device)
                base = {"condicao": cond, "n_amostras": n, "filtrado": filtrar, "prompt_id": f"p{pi}", "origem": origem,
                        "semente": s, "prompt_texto": tokenizer.decode(p_ids, skip_special_tokens=True)}
                G.registrar_geracoes(tokenizer, novos, regs, seg, base, p_ids, geracoes, passos, k)
                print(f"{cond:13s} p{pi} s{s}: {seg:6.1f}s | {geracoes[-1]['texto'][:70]!r}", flush=True)
    G.mediana_por_geracao(geracoes, passos)
    tempo_calm = time.time() - inicio
    pico = round(torch.cuda.max_memory_allocated() / 1e9, 2) if device == "cuda" else None
    del modelo
    if device == "cuda":
        torch.cuda.empty_cache()
    juiz_info = None if args.sem_ppl else G.preencher_ppl(geracoes, device)

    nomes = [c for c, _, _ in condicoes]
    resumo = {"calibracao": {c: v for c, v in cal.items() if c != "sigma_por_dim_media"},
              "geracao": G.resumir_condicoes(geracoes, passos, nomes), "por_passo": {}, "pareado": {}}
    for cond in nomes:
        ps = [p for p in passos if p["condicao"] == cond]
        com = [p for p in ps if "fracao_top_com_filtro" in p]
        resumo["por_passo"][cond] = {
            "fracao_off_mediana": float(np.median([p["fracao_off"] for p in ps])),
            "fracao_off_media": float(np.mean([p["fracao_off"] for p in ps])),
            "filtro_esgotado": float(np.mean([p["filtro_esgotado"] for p in ps])),
            "fallback_total": float(np.mean([bool(p.get("fallback_total")) for p in ps])),
            "contrafactual_mesmo_lote": {
                "fallback_sem_filtro": float(np.mean([p["fallback_sem_filtro"] for p in ps])),
                "fallback_com_filtro": float(np.mean([p["fallback_com_filtro"] for p in com])) if com else None,
                "fracao_top_sem_filtro_mediana": float(np.median([p["fracao_top_sem_filtro"] for p in ps])),
                "fracao_top_com_filtro_mediana": float(np.median([p["fracao_top_com_filtro"] for p in com])) if com else None,
                "razao_top_com_sem_mediana": float(np.median([p["fracao_top_com_filtro"] / p["fracao_top_sem_filtro"]
                                                              for p in com])) if com else None,
                "top_sem_filtro_sobrevive": float(np.mean([p["top_sem_filtro_sobrevive"] for p in com])) if com else None,
                "fracao_top_metade_aleatoria_mediana": float(np.median([p["fracao_top_metade_aleatoria"] for p in ps])),
                "fallback_metade_aleatoria": float(np.mean([p["fallback_metade_aleatoria"] for p in ps]))},
            "r_do_escolhido_mediana": float(np.median([p["r_do_escolhido_mediana"] for p in ps]))}
    for g in geracoes:
        ps = [p for p in passos if p["condicao"] == g["condicao"] and p["prompt_id"] == g["prompt_id"]
              and p["semente"] == g["semente"] and p["continuacao"] == g["continuacao"]]
        g["fracao_fallback"] = float(np.mean([bool(p.get("fallback_total")) for p in ps])) if ps else None
    comparacoes = [(a, b) for n in sorted({n for _, n, _ in condicoes})
                   for a in [c for c, nn, f in condicoes if nn == n and f]
                   for b in [c for c, nn, f in condicoes if nn == n and not f]]
    comparacoes.append((nomes[0], nomes[1]))       # oficial200 − oficial2000 (efeito de ter menos amostras)
    if "relativo2000" in nomes and "metade2000" in nomes:
        comparacoes.append(("relativo2000", "metade2000"))   # filtrar por r × metade aleatória (mesmo N efetivo)
    for a, b in comparacoes:
        d = {m: G.diferencas_pareadas(geracoes, m, a, b)
             for m in ("the_the_por_100_palavras", "repeticao_4gramas", "ppl_gpt2", "segundos_por_token",
                       "fracao_bloco_mais_votado_mediana")}
        d["fracao_fallback"] = G.diferencas_pareadas(geracoes, "fracao_fallback", a, b)
        ga = [g for g in geracoes if g["condicao"] == a]
        gb = [g for g in geracoes if g["condicao"] == b]
        d["razao_tempo_por_token"] = float(np.mean([g["segundos_por_token"] for g in ga]) /
                                           np.mean([g["segundos_por_token"] for g in gb]))
        resumo["pareado"][f"{a}-{b}"] = d
    pares = {"filtrado2000_vs_oficial2000": G.pares_para_juiz(geracoes, "filtrado2000", "oficial2000"),
             "relativo2000_vs_oficial2000": G.pares_para_juiz(geracoes, "relativo2000", "oficial2000"),
             "relativo2000_vs_metade2000": G.pares_para_juiz(geracoes, "relativo2000", "metade2000")}
    config = {**vars(args), "condicoes": [{"nome": c, "n_amostras": n, "filtrado": f} for c, n, f in condicoes],
              "prompts": [t for _, t in prompts], "limiar": limiar,
              "r": "||(z − mu_enc(dec(z))) / sigma_enc(dec(z))||, dec por argmax (bf16), encoder em fp32",
              "calibracao": "4000 blocos humanos (WikiText-103 teste cru, 1 a cada 7 blocos, sem os docs do E8), "
                            "z = mu + sigma·eps (eps semente 0); limiar = p99",
              "calculo": "pesos fp32, autocast bf16 (como E8)"}
    meta = metadados("r1 B-reprojecao-ciclo: filtro por consistência de ciclo z→tokens→z", id="r1_B-reprojecao-ciclo",
                     revisao_hf={"modelo": revisao_checkpoint(args.modelo), "autoencoder": revisao_checkpoint("autoencoder")},
                     juiz_ppl=juiz_info, dispositivo=device, segundos_calm=tempo_calm,
                     segundos_total=time.time() - inicio, pico_memoria_gpu_gb=pico)
    salvar_json(Path(args.saida), {"meta": meta, "config": config, "resumo": resumo, "geracoes": geracoes,
                                   "passos": passos, "pares_juiz": pares})
    for cond in nomes:
        pp = resumo["por_passo"][cond]
        print(f"{cond:13s} off {pp['fracao_off_mediana']:.3f} fallback {pp['fallback_total']:.2f} "
              f"top s/f {pp['contrafactual_mesmo_lote']['fracao_top_sem_filtro_mediana']:.4f}/"
              f"{pp['contrafactual_mesmo_lote']['fracao_top_com_filtro_mediana']} "
              f"the-the {resumo['geracao'][cond]['the_the_por_100_palavras']:.2f}")
    print("salvo em", args.saida, f"({time.time() - inicio:.0f}s)")


if __name__ == "__main__":
    main()
