# bk_e8-xl-64 — voto N=20.000 do CALM-XL julgado contra a Pythia T=1 (64 prompts × 4)

**Objetivo.** Fechar "a busca com voto N=20.000 ainda não foi julgada contra a Pythia": gerar o CALM-XL com as regras do E8
nos 64 primeiros prompts da lista sha256 do bk_T1-juiz-320 e montar pares cegos XL-voto × Pythia-T1 e XL-voto × XL-T1.

**Origem.** `CALM_T6/experiments/e08_n_extremo/gerar.py` (COPIADO; o CALM_T6 não foi tocado) e
`rodada5/r5_D-busca-vs-pythia/{montar_lote.py (base do pares_confund.py), montar_lote_r4.py, montar_pares.py, confund.py}`;
`confund_lm.py` e `prompts_320.json` copiados do bk_T1-juiz-320.

**O que mudou.**
- `gerar.py`: prompts = itens [inicio, inicio+64) de `prompts_320.json` (ids de 128 tokens direto, sem prompts livres; confere
  sha256 `ca0b98ac…fa03f`); laço prompt-externo/regra-interna; `--timebox-min` corta PROMPTS, nunca regras; JSON parcial a
  cada prompt com `passos` (fallback, distintos) e `tokens`; `--sem-juiz` opcional; referência humana = 64 tokens seguintes.
  Regras, temperatura oficial em pedaços, pesos fp32 + autocast bf16 (como o e8_xl_fp32, base do custo), 4 continuações,
  1 semente (0), ppl GPT-2 no fim — iguais ao E8.
- `pares_confund.py` (3050): pares D-voto20k-PyT1, D-voto2k-PyT1, D-voto4-20k-PyT1, D-voto20k-XLT1, D-XLT1-PyT1
  (continuação c do XL ↔ Pythia semente c do `bk_T1-juiz-320_py.json`), `normalizar_par` do r4, A/B por hash, guarda
  |Δrep4| ≤ 0,05 marcada por item, controles humano×loop e idêntico (6 cada); confundidores (rep4…, NLL GPT-2 e Pythia-1b,
  bruta e dedup) de cada texto mostrado; diagnóstico da busca (fallback, distintos) por regra a partir dos `passos`.

**Custo.** Spark em 2 partes (cada ≤ ~60 min; timebox 105 min de garantia): p1 = 1:1 + 2:2000 + 2:20000
(~50 s/prompt → ~55 min), p2 = 4:20000 (~48 s/prompt → ~52 min); estimativa pelo e8_xl (1926 s / 160 gerações N=20k,
lotes de 4). 3050: ~5 min. Teste rápido (3050, CALM-M, 2 prompts, 48 tokens, regras 1:1 e 2:2000): gerar 29 s, pares 8 s — ok.

**Dependências.** A etapa 3050 precisa de `bk_e8-xl-64_p1.json` e `_p2.json` (trazer.sh) E de `fila3050/saidas/bk_T1-juiz-320_py.json`.
O lote fica em `fila3050/saidas/bk_e8-xl-64_lote/` (textos.jsonl, INSTRUCOES_JUIZ.md, _chave/gabarito.json).
