# bk_T1-juiz-320 — G-T1 com 320 prompts + escada XL/L/M a T=1 exato

**Objetivo.** Ampliar o G-T1 (Pythia T=1 > CALM-XL T=1, 59-0-1, n=32) para 320 prompts com IC por documento, e montar
a escada de escala a T=1 exato (XL vs L vs M) para o juiz cego com âncora.

**Origem (copiado, rodadas intocadas).** `rodada2/G-busca-x-modelo-v2/{rodar.py,rb_comum.py}`,
`rodada3/r3_G-T1-exato-referencia/gerar.py`, `rodada4/r4_G-juiz2-normalizado/{montar_pares.py,confund.py,montar_lote.py}`.

**O que mudou.**
- `prompts320.py` (novo, só tokenizador, CPU) → `prompts_320.json` (fixo, versionado aqui): 32 originais (idênticos aos
  `prompt_ids` do r2 XL, conferido) + 288 novos de inícios de parágrafo com offset ≥ 1024 tokens (128 de prompt + 64 humanos,
  sem sobreposição). sha256 da lista: `ca0b98ac4b72694973e24eb44c0f19ac7b6a3020d7621cb1f9f7c518f12fa03f`.
  **Desvio:** com offset ≥ 1024 e no máximo 5 por documento só existem 218 novos; o cap subiu em rodízio até 8
  (máx. 9 por documento contando o original), 55 documentos. O bootstrap tem de ser por documento.
- `rodar.py --so-t1`: só a geração T=1 oficial (inv_temp=1, 1 amostra), fp32, vários modelos num processo
  (`--modelos xl l m --sementes-por-modelo xl:0,1,2 l:0 m:0`), lotes de 32 (o 1º lote = o lote do r2), sem pontuação RB,
  sem sensibilidade. Confere o sha256 da lista, grava o campo `prompt` e um JSON parcial após cada modelo.
  Sem `--so-t1` o script é o original.
- `gerar.py`: `--fonte` (lê `textos[].prompt` do JSON da Spark), `--so-puro`, `--sementes 0 1 2 3`, `--dispositivo cuda`,
  `--lote`; mesmo protocolo (top_k=0, T=1, 80 tokens novos, min=max, retokenizado no CALM).
- `confund_lm.py` (novo): rep4/rep_car10/etc. (`confund.feats`) e NLL/ppl GPT-2 e Pythia-1b (bruta e dedup, cálculo do
  `r5_D pontuar_g.nll_lote`) de cada texto após `limpar_artefatos` (r4) e corte em 96 palavras.
- A montagem dos pares/lote do juiz fica para o workflow de julgamento (usar `montar_lote.normalizar_par`, guarda |Δrep4| ≤ 0,05).

**Custo.** Spark: ~5–10 min (carga XL ~60 s + L + M; r2 gerou 3×32 em 4,5 s bf16; fp32 e 10× prompts → ~1–2 min por
modelo). 3050: parte 1 Pythia-410m 4 sementes × 320 × 80 tokens ≈ 5 min; parte 2 confundidores (~3200 textos × 2 LMs)
≈ 5 min. Teste rápido (3050, CALM-M, 4 prompts, 16 tokens): rodar 12 s, gerar 9 s, confund 7 s — ok.

**Fila.** Spark `bk_T1-juiz-320` (1 item). 3050: `bk_T1-juiz-320_py` e `bk_T1-juiz-320_conf`, ambos DEPENDE_SPARK
(precisam de `../_spark/calm-fila/bk_T1-juiz-320.json` via `bin/trazer.sh`). O `bk_e8-xl-64` usa os 64 primeiros desta lista
e a Pythia de `bk_T1-juiz-320_py.json`.
