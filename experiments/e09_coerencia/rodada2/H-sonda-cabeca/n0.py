"""N0 do H-sonda-cabeca (Linux, CPU): dados, formato, divisão, vazamento e referência do r1_F para a guarda 1."""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np
AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import dados
from calm_t6.registro import metadados, salvar_json
from calm_t6.upstream import carregar_tokenizer

t0 = time.time()
cache = str(AQUI / "_saida_dados" / "hf")
p_tr = dados.baixar(dados.ARQ_TREINO, cache)
p_te = dados.baixar(dados.ARQ_TESTE, cache)
tr, te_hf = dados.ler_paginas(p_tr), dados.ler_paginas(p_te)
te = dados.documentos_teste()
formato = {"n_docs_teste_json": len(te), "n_docs_teste_parquet": len(te_hf),
           "teste_parquet_igual_ao_json_exato": sum(a == b for a, b in zip(te, te_hf)),
           "teste_parquet_igual_ao_json_normalizado": sum(dados.hash_texto(a) == dados.hash_texto(b) for a, b in zip(te, te_hf)),
           "inicio_treino_0": tr[0][:200], "tamanho_parquet_treino_mb": Path(p_tr).stat().st_size / 1e6}
div = dados.dividir(tr, te, 160, 150, 3150, semente=0)
vaz = dados.checar_vazamento(tr, div, te)
tok = carregar_tokenizer("m")
amostra = div["treino"][:300] + div["aval"]
ntok = [len(tok(tr[i][:12000])["input_ids"]) for i in amostra]
r1f = json.load(open("<RAIZ_LINUX>/experimentos/_spark/calm-fila/r1_F-dispersao-vs-margem.json"))
ia1 = r1f["resumo"]["escalas"].index(1.0)
por = {}
for l in r1f["por_posicao"]:
    por.setdefault(l["doc"], []).append(l["acc_tok"][ia1])
docs = list(por); rng = np.random.default_rng(0)
est = [np.mean(np.concatenate([por[docs[i]] for i in rng.choice(len(docs), len(docs))])) for _ in range(5000)]
ref = {"acc_tok_amostra_r1F": float(np.mean([x for v in por.values() for x in v])),
       "ic95": [float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5))], "n_posicoes": sum(map(len, por.values()))}
res = {"formato": formato, "divisao": {k: (len(v) if isinstance(v, list) else v) for k, v in div.items()},
       "vazamento": vaz, "tokens_ate_12000_chars": {"min": int(min(ntok)), "frac_ge_512": float(np.mean(np.array(ntok) >= 512)),
       "mediana": float(np.median(ntok))}, "referencia_guarda1_r1F": ref}
print(json.dumps(res, indent=1, ensure_ascii=False))
salvar_json(AQUI / "resultado_n0_dados.json", {"meta": metadados("r2 H-sonda-cabeca N0: dados, divisão, vazamento, ref. r1_F", segundos_total=time.time() - t0), "resumo": res})
