"""r1 A-prompt-limpo: prompt WikiText cru (@-@, '= Título =', sem quebras) vs detokenizado, e BOS.

Variantes do mesmo conteúdo (3 documentos do E8 + 2 prompts livres):
  cru       = " ".join(doc.split()) (como E1c/E8), sem BOS;
  limpo     = detok_wikitext(doc) (@-@ -> '-', pontuação colada, título + parágrafos com linha em branco), sem BOS;
  limpo_bos = limpo com BOS (<|begin_of_text|>) na posição 0.
O prompt é o trecho correspondente às primeiras 60 palavras do documento; a continuação (teacher forcing)
são os 64 tokens seguintes da MESMA tokenização (corte do prompt no fim até múltiplo de 4).
Nos prompts livres cru == limpo (controle negativo: sem artefatos, nada muda).

Mede (1) teacher forcing nos 64 tokens seguintes (só documentos WikiText): acurácia por token do bloco
escolhido pela regra oficial T=1/2 N=2000 e acurácia média das N amostras (T=1), fração do bloco mais votado;
(2) geração oficial T=1/2 N=2000, 4 continuações x 64 tokens, sementes 0/1, com ids por bloco.
Grava pares cegos (limpo x cru, limpo_bos x limpo) para o juiz. Plano: PLANO.md.

Uso: python rodar.py --saida r1_A-prompt-limpo.json [--modelo m] [--rapido] [--sem-ppl]
"""

from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

import numpy as np
import torch
from transformers import set_seed

import g3_comum as G
from calm_t6.brier import estados_ocultos
from calm_t6.registro import metadados, salvar_json
from calm_t6.upstream import carregar_calm, carregar_tokenizer, contar_parametros, revisao_checkpoint

VARIANTES = ["cru", "limpo", "limpo_bos"]


def montar(tokenizer, doc_raw: str | None, livre: str | None, variante: str, palavras: int, tf_tokens: int, k: int):
    """Devolve (prompt_ids, continuacao_ids, prompt_juiz) para uma variante."""
    if livre is not None:
        completo, prefixo = livre, livre
    else:
        fim = [m.end() for m in re.finditer(r"\S+", doc_raw)][palavras - 1]
        prefixo_raw = doc_raw[:fim]
        if variante == "cru":
            completo, prefixo = " ".join(doc_raw.split()), " ".join(prefixo_raw.split())
        else:
            completo, prefixo = G.detok_wikitext(doc_raw), G.detok_wikitext(prefixo_raw)
    ids = tokenizer(completo, add_special_tokens=False).input_ids
    n_p = len(tokenizer(prefixo, add_special_tokens=False).input_ids)
    if variante == "limpo_bos":
        ids = [tokenizer.bos_token_id] + ids
        n_p += 1
    lp = n_p - n_p % k
    prompt_juiz = G.detok_wikitext(doc_raw[: [m.end() for m in re.finditer(r"\S+", doc_raw)][palavras - 1]]) \
        if livre is None else livre
    return ids[:lp], ids[lp:lp + tf_tokens], prompt_juiz


@torch.no_grad()
def teacher_forcing(modelo, prompt_ids, cont_ids, n_amostras, inv_temp, device, autocast, pedaco_cabeca):
    """Por bloco da continuação: acerto por token do bloco da regra oficial e média das N amostras."""
    k = modelo.patch_size
    nb = len(cont_ids) // k
    ids = torch.tensor([prompt_ids + cont_ids[: nb * k]], device=device)
    ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if (autocast and device == "cuda") \
        else torch.autocast(device_type="cpu", enabled=False)
    with ctx:
        h = estados_ocultos(modelo, ids)[0]                    # (L/K − 1, H); h[j] prevê o bloco j+1
        lp_b = len(prompt_ids) // k
        h = h[lp_b - 1: lp_b - 1 + nb]
        z = G.amostrar_z(modelo, h, n_amostras, pedaco_cabeca)  # (nb, N, D)
        blocos = G.decodificar(modelo.ae_model, z.reshape(nb * n_amostras, -1))["argmax"].reshape(nb, n_amostras, k)
    alvo = torch.tensor(cont_ids[: nb * k], device=blocos.device).reshape(nb, 1, k)
    acc_amostras = (blocos == alvo).float().mean(dim=1)       # (nb, K)
    linhas = []
    for j, linha in enumerate(blocos.tolist()):
        bloco, info = G.escolher_oficial([tuple(x) for x in linha], inv_temp)
        acerto = [int(a == b) for a, b in zip(bloco, cont_ids[j * k:(j + 1) * k])]
        linhas.append({"bloco": j, "acerto_oficial_por_token": acerto, "acc_oficial": float(np.mean(acerto)),
                       "acc_amostras_por_token": acc_amostras[j].tolist(), "acc_amostras": float(acc_amostras[j].mean()),
                       "bloco_exato_oficial": int(all(acerto)), **G.resumo_contagem([tuple(x) for x in linha]),
                       "fallback_total": info.get("fallback_total")})
    return linhas


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modelo", default="m")
    ap.add_argument("--saida", required=True)
    ap.add_argument("--sementes", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--continuacoes", type=int, default=4)
    ap.add_argument("--novos-tokens", type=int, default=64)
    ap.add_argument("--n-amostras", type=int, default=2000)
    ap.add_argument("--inv-temp", type=int, default=2)
    ap.add_argument("--tf-tokens", type=int, default=64)
    ap.add_argument("--dtype-pesos", choices=["fp32", "bf16"], default="fp32")
    ap.add_argument("--pedaco-cabeca", type=int, default=1250)
    ap.add_argument("--rapido", action="store_true", help="teste: 1 documento + 1 livre, 1 semente, 2 contin., 8 tokens, N=200")
    ap.add_argument("--sem-ppl", action="store_true")
    args = ap.parse_args()
    if args.rapido:
        args.sementes, args.continuacoes, args.novos_tokens, args.n_amostras, args.tf_tokens = [0], 2, 8, 200, 16
    inicio = time.time()
    device = G.dispositivo()
    dtype = {"fp32": torch.float32, "bf16": torch.bfloat16}[args.dtype_pesos]
    tokenizer = carregar_tokenizer(args.modelo)
    modelo = carregar_calm(args.modelo, dtype=dtype, device=device)
    k = modelo.patch_size
    docs = G.documentos()
    itens = [(f"wiki{i}", "WikiText-103 (teste)", docs[i], None) for i in G.indices_docs_e8()] + \
            [(f"livre{j}", "prompt livre", None, p) for j, p in enumerate(G.PROMPTS_LIVRES)]
    if args.rapido:
        itens = [itens[0], itens[3]]

    entradas, tf, geracoes, passos = [], [], [], []
    for pid, origem, doc, livre in itens:
        for var in VARIANTES:
            p_ids, c_ids, p_juiz = montar(tokenizer, doc, livre, var, G.PALAVRAS_POR_PROMPT, args.tf_tokens, k)
            entradas.append({"prompt_id": pid, "origem": origem, "variante": var, "prompt_ids": p_ids,
                             "continuacao_ids": c_ids, "prompt_texto": tokenizer.decode(p_ids, skip_special_tokens=True),
                             "continuacao_texto": tokenizer.decode(c_ids, skip_special_tokens=True),
                             "n_tokens_prompt": len(p_ids)})
            for s in args.sementes:
                if doc is not None and len(c_ids) >= k:
                    set_seed(s)
                    for linha in teacher_forcing(modelo, p_ids, c_ids, args.n_amostras, args.inv_temp, device, True,
                                                 args.pedaco_cabeca):
                        tf.append({"prompt_id": pid, "variante": var, "semente": s, **linha})
                set_seed(s)
                passo = G.fazer_passo_oficial(modelo, args.inv_temp, args.n_amostras, args.pedaco_cabeca)
                novos, regs, seg = G.gerar_lote(modelo, p_ids, args.continuacoes, args.novos_tokens, passo, device)
                base = {"condicao": var, "prompt_id": pid, "origem": origem, "semente": s,
                        "prompt_texto": tokenizer.decode(p_ids, skip_special_tokens=True), "prompt_juiz": p_juiz}
                ini = len(geracoes)
                G.registrar_geracoes(tokenizer, novos, regs, seg, base, p_ids, geracoes, passos, k)
                for g in geracoes[ini:]:
                    g["texto_juiz"] = G._detok_linha(g["texto"].replace("\n", " \n ")).replace(" \n ", "\n")
                print(f"{pid:6s} {var:9s} s{s}: {seg:6.1f}s | {geracoes[-1]['texto'][:70]!r}", flush=True)
    G.mediana_por_geracao(geracoes, passos)

    juiz_info = None
    tempo_calm = time.time() - inicio
    pico = round(torch.cuda.max_memory_allocated() / 1e9, 2) if device == "cuda" else None
    del modelo
    if device == "cuda":
        torch.cuda.empty_cache()
    if not args.sem_ppl:
        juiz_info = G.preencher_ppl(geracoes, device)

    # ---------------- resumo
    resumo = {"geracao": G.resumir_condicoes(geracoes, passos, VARIANTES), "teacher_forcing": {}, "pareado": {}}
    for var in VARIANTES:
        ls = [t for t in tf if t["variante"] == var]
        if ls:
            resumo["teacher_forcing"][var] = {
                "acc_oficial": float(np.mean([t["acc_oficial"] for t in ls])),
                "acc_amostras": float(np.mean([t["acc_amostras"] for t in ls])),
                "bloco_exato_oficial": float(np.mean([t["bloco_exato_oficial"] for t in ls])),
                "fracao_bloco_mais_votado_mediana": float(np.median([t["fracao_bloco_mais_votado"] for t in ls])),
                "fallback_total": float(np.mean([bool(t["fallback_total"]) for t in ls]))}

    def tf_pareado(a, b, campo):
        # média sobre sementes por (documento, posição); IC por bootstrap sobre documento x posição
        def tab(v):
            d = {}
            for t in tf:
                if t["variante"] == v:
                    d.setdefault((t["prompt_id"], t["bloco"]), []).append(t[campo])
            return {c: float(np.mean(x)) for c, x in d.items()}
        ta, tb = tab(a), tab(b)
        dif = [ta[c] - tb[c] for c in ta if c in tb]
        grupos = {}
        for c in ta:
            if c in tb:
                grupos.setdefault(c[0], []).append(ta[c] - tb[c])
        return {"a": a, "b": b, "campo": campo, "doc_x_posicao": G.bootstrap_media(dif),
                "cluster_documento": G.bootstrap_grupos(grupos)}

    for a, b in (("limpo", "cru"), ("limpo_bos", "limpo")):
        chave = f"{a}-{b}"
        resumo["pareado"][chave] = {"tf_acc_oficial": tf_pareado(a, b, "acc_oficial"),
                                    "tf_acc_amostras": tf_pareado(a, b, "acc_amostras"),
                                    "tf_fracao_top": tf_pareado(a, b, "fracao_bloco_mais_votado")}
        for origem, sub in (("wiki", [g for g in geracoes if g["prompt_id"].startswith("wiki")]),
                            ("livre", [g for g in geracoes if g["prompt_id"].startswith("livre")])):
            for m in ("log_fracao_bloco_mais_votado_mediana", "fracao_bloco_mais_votado_mediana",
                      "primeiro_4grama_repetido_bloco", "repeticao_4gramas", "the_the_por_100_palavras", "ppl_gpt2"):
                resumo["pareado"][chave][f"geracao_{origem}_{m}"] = G.diferencas_pareadas(sub, m, a, b)

    pares = {"limpo_vs_cru": G.pares_para_juiz(geracoes, "limpo", "cru"),
             "limpo_bos_vs_limpo": G.pares_para_juiz(geracoes, "limpo_bos", "limpo")}
    config = {**vars(args), "variantes": VARIANTES, "itens": [i[0] for i in itens],
              "documentos_wikitext": G.indices_docs_e8(), "prompts_livres": G.PROMPTS_LIVRES,
              "regra": f"oficial T=1/{args.inv_temp} N={args.n_amostras} (calm_t6.temperatura.escolher_com_temperatura)",
              "generate": "g3_comum.gerar_lote (laço do generate oficial com cache KV; passo_fn trocável)",
              "calculo": "pesos fp32, autocast bf16 (como E8)", "semente": "transformers.set_seed antes de cada TF/geração",
              "texto_juiz": "continuação com _detok_linha aplicada (as duas condições), para o juiz não ver '@-@'"}
    meta = metadados("r1 A-prompt-limpo: prompt WikiText cru vs detokenizado (+BOS)", id="r1_A-prompt-limpo",
                     revisao_hf={"modelo": revisao_checkpoint(args.modelo), "autoencoder": revisao_checkpoint("autoencoder")},
                     juiz_ppl=juiz_info, dispositivo=device, segundos_calm=tempo_calm,
                     segundos_total=time.time() - inicio, pico_memoria_gpu_gb=pico)
    salvar_json(Path(args.saida), {"meta": meta, "config": config, "resumo": resumo, "entradas": entradas,
                                   "teacher_forcing": tf, "geracoes": geracoes, "passos": passos, "pares_juiz": pares})
    for var, r in resumo["teacher_forcing"].items():
        print(f"TF {var:9s} acc_oficial {r['acc_oficial']:.4f} acc_amostras {r['acc_amostras']:.4f} "
              f"top {r['fracao_bloco_mais_votado_mediana']:.4f}")
    print("salvo em", args.saida, f"({time.time() - inicio:.0f}s)")


if __name__ == "__main__":
    main()
