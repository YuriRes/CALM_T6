# r5_G-reverso-como-juiz — dedup.py corrigido + a plausibilidade reversa deduplicada prevê o juiz melhor que a regra híbrida?

*Rodada 5 · ramo G · nível N1 (3050: Pythia-1b fp16 e GPT-2-medium; CPU para o passo 0) · registrado em 07/12/2026 ANTES da fila.
Fusão de r5_G-reverso-como-juiz com r5_G-dedup-corrigido (lacuna 9 da R4). Escolhas do implementador marcadas "(impl.)".*

## Pergunta
A R4 adotou o vazamento reverso (Pythia-1b) como critério de sucesso de N3 sem validá-lo contra o juiz. Nos pares já julgados
(R2–R4), a regra "menor NLL_dedup da Pythia-1b condicionada ao prompt" concorda com o juiz mais que a regra híbrida corrigida?

## Passo 0 — correções do dedup.py (lacuna 9)
- NaN: o item `r3je8cf9d9ea5` (R3) tem `texto_A` vazio → NLL não finita. Correção: **descartar observações com qualquer valor não
  finito** nas métricas comparadas (o mesmo conjunto entra em todas as regras, para o pareamento). Teste de regressão: o item é
  identificado, os valores não finitos são gravados e ele sai do conjunto; nenhuma regra pode ter NaN depois disso.
- rep4: empate (Δrep4 = 0) passa a valer **0,5** de acerto (antes contava como erro: 0,42 → 0,651 na R4).
- **Regra híbrida** (reconstruída e conferida contra o 0,827 da validação da R4 nos dados de `rodada4/_analise_juizes_geracao/dedup_out.json`):
  se |Δrep4| > 0,05 → escolhe o lado menos repetitivo; senão → o de menor log-ppl bruta do GPT-2 small. Com o NaN mal tratado dá
  0,8276 (1079 obs.); corrigida, recalculada aqui.

## Passo 1 — hipótese e previsão (transcritas do seletor)
- Regra nova: escolher o lado de **menor NLL_dedup da Pythia-1b** condicionada ao prompt (média da NLL dos tokens da continuação
  cujo 4-grama de ids Pythia é 1ª ocorrência; mesmo algoritmo do dedup.py da R4, só troca o modelo).
- Previsão: concordância ≥ híbrida + 0,03 com IC pareado por prompt excluindo 0, **e** ≥ 0,75 fora dos XLT1.
  Se ficar ≤ híbrida (IC contendo 0), o vazamento reverso não serve sozinho como critério de N3.

## Dados
Os mesmos da R4 (`dedup_out.json`): R2 (`rodada2/julgamento`, 2 juízes), R3 (`rodada3/julgamento`, juiz 1; o juiz 2 com 4 entradas
fica fora), R4 (`rodada4/julgamento`, 2 juízes). Exclui CTRL-identico; empates do juiz fora.
- **Unidade principal (impl.)**: o item, com rótulo = maioria dos juízes (itens com juízes divididos saem; contados). As regras são
  determinísticas por item. **Secundária**: a unidade (juiz, par) da R4, na qual a híbrida deve reproduzir 0,827 ± 0,005.
- "Fora dos XLT1" = conjuntos cujo nome não contém "XLT1".

## Controles (mesmos itens, pareados)
Híbrida corrigida; log-ppl bruta do GPT-2 small (cache da R4); Pythia-1b **sem** dedup (bruta); NLL_dedup do **GPT-2-medium**
(isola o pontuador da deduplicação); NLL_dedup do GPT-2 small (a "dedup" da R4); rep4 (empate 0,5).

## Métricas
Concordância de cada regra com o rótulo; diferença pareada (regra − híbrida) com IC95% por bootstrap por prompt (B = 4000, semente 0);
separado por rodada (R2/R3/R4), dentro e fora dos XLT1, e no subconjunto |Δrep4| ≤ 0,05.

## Guardas
Nenhum NaN no recálculo; híbrida corrigida reproduz 0,827 ± 0,005 na unidade (juiz, par) (com a correção do NaN o valor esperado
muda < 0,001); resultado por rodada; nº de textos truncados (contexto+texto > 1024 tokens) por pontuador.

## Critério de promoção (instrumento)
A regra Pythia-1b dedup vira triagem oficial das R6+ se superar a híbrida com IC > 0 (e ≥ 0,75 fora dos XLT1). Senão, a híbrida
corrigida fica registrada como triagem oficial e todo N3 exige juiz.

## Custo
3050: ~1500 textos únicos × 2 modelos (Pythia-1b fp16, GPT-2-medium fp32), estimado no teste rápido em ~3–6 min. CPU possível
(`--dispositivo cpu`, ~20 min).

## Adendo do revisor G2 (R5, antes da fila)
- Guarda de viés de família acrescentada (só leitura extra, não muda a previsão): o Pythia-1b pontua textos gerados pela
  Pythia-410m nos conjuntos H-P, P-XL, P-M e G-P1puro-* (mesma família, tokenizer e dados). O resultado ganha o recorte
  `sem_textos_pythia`. Se a regra rev_dedup só superar a híbrida com os conjuntos Pythia e não neste recorte, ela NÃO vira
  triagem oficial para N3 (as amostras de N3 são do CALM, sem texto Pythia). Conferência da híbrida só com o cache GPT-2 da R4
  (`_revisao/check_hibrida.py`): 0,8275 em 1078 obs. (juiz, par); sem conjuntos Pythia: 0,8013 em 463 obs.
