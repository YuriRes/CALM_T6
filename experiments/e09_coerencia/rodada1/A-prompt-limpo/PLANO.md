# r1 A-prompt-limpo — plano (registrado antes de rodar, 06/12/2026)

**Pergunta.** O formato cru do WikiText-103 nos prompts do E1c/E8 (" @-@ ", " , ", "= Robert Boulter =", sem quebras
de parágrafo) põe os primeiros blocos fora da distribuição do Pile e alimenta a cascata de incoerência?

**Ramo:** A (entrada/dados). **Nível:** N1 (CALM-M na Spark, ~6 min de GPU). Junta A-prompt-limpo + A-prompt-detok.

**Hipótese.** Detokenizar ('@-@'→'-', ' , '→', ', título como 'Título\n\n', parágrafos restaurados) concentra a cabeça
e melhora a geração. O BOS explícito é uma 2ª variante separada (limpo_bos × limpo).

**Previsão (limpo − cru, mesmo conteúdo).**
- acurácia por token em teacher forcing nos 64 tokens seguintes (também detokenizados): **+≥2 p.p.**;
- fração mediana do bloco mais votado (N=2000): **+≥30% relativo**;
- primeiro 4-grama repetido **≥1 bloco mais tarde**;
- juiz cego prefere o limpo em **≥60%** dos pares;
- prompts livres (sem artefatos): nada muda (controle negativo; cru == limpo token a token).
- **Nulo** se a diferença ficar em ±1 p.p. (acurácia) / ±10% (fração top).

**Métrica principal.** Diferença pareada (limpo − cru) da acurácia por token em TF do bloco escolhido pela regra
oficial T=1/2 N=2000 (média das sementes 0/1 por documento × posição de bloco), IC95% bootstrap sobre documento ×
posição (também por cluster de documento) + preferência do juiz cego nos pares de geração (`pares_juiz.limpo_vs_cru`).
Secundária em TF: acurácia média das N amostras (T=1, menor variância).

**Guardas.** Efeito nos prompts livres com IC contendo 0 (limpo×cru é idêntico; para limpo_bos×limpo é efeito do BOS);
repetição de 4-gramas e ppl GPT-2 dos tokens novos não pioram (G-metrica-coerencia pode substituir a ppl).

**Controle pareado.** Mesmos 3 documentos do E8 (WikiText-103 teste, 1 a cada len//3) + 2 prompts livres; sementes 0/1;
regra oficial T=1/2 N=2000; 4 continuações × 64 tokens; só muda a detokenização (depois, só o BOS). O prompt é o
trecho das primeiras 60 palavras; o corte é no fim, até múltiplo de 4 tokens; a continuação de TF são os 64 tokens
seguintes da mesma tokenização. Para o juiz, as duas condições passam pela mesma limpeza de pontuação (o juiz não vê "@-@").

**Critério de promoção (N2).** Todos os prompts da rodada 2 passam a ser limpos (~50 documentos) se a diferença pareada
da acurácia em TF tiver IC95% bootstrap sobre documento × posição que exclui 0. Guardas acima.

**Custo.** ~6 min de GPU (carregar M 30 s; TF 3 docs × 3 variantes × 2 sementes × 16 blocos × 2000 amostras; geração
30 lotes × ~5 s; GPT-2).

**Execução.** `rodar.py` (generate instrumentado em `g3_comum.py`). Saída: `$SAIDA/r1_A-prompt-limpo.json` com
entradas (ids), TF por bloco, todas as gerações com ids por bloco, diagnóstico por passo e pares para o juiz.
Limitação conhecida: só 3 documentos → IC por documento muito largo; o IC doc × posição trata posições como independentes.
