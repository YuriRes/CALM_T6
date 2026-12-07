# r4_C-vazamento-reverso — as amostras do CALM nas posições abertas são implausíveis para um LM de referência?

*Rodada 4 · ramo C · nível N1 (Spark: amostras CALM M/XL; 3050: amostras Pythia-410m/GPT-2-medium + pontuação Pythia-1b)
· registrado em 07/12/2026 ANTES da fila. Escolhas do implementador marcadas "(impl.)".*

## Pergunta
O energy score cobre massa em z e pune pouco a massa espalhada em blocos que, decodificados, não são texto plausível.
Com a CE direta parecida (p_true médio XL ≈ Pythia, r4_G), a qualidade REVERSA das amostras do CALM é muito pior?

## Hipótese
"Vazamento de massa": nas posições abertas o CALM põe boa parte das amostras em blocos implausíveis (fora do léxico,
fragmentos), o que não aparece na CE direta nem na cobertura.

## Previsões (transcritas do seletor)
1. Nas posições abertas (c4_CALM-XL < 1e-3), a mediana do log p reverso sob Pythia-1b fica ≥ 2 nats/bloco PIOR para o CALM-XL
   do que para a Pythia-410m, e ≥ 1 nat pior do que para a GPT-2-medium, com IC por documento excluindo 0.
2. Nas posições "topo" a diferença XL − Pythia fica ≤ 0,5 nat em módulo.
3. O M fica pior que o XL (M − XL < 0 nas abertas, IC excluindo 0).
4. Fração fora do léxico: XL ≥ 2× a da Pythia (abertas).
**Falsifica** se XL − Pythia > −1 nat nas abertas.

## Posições (fixadas antes de olhar qualquer desfecho reverso)
500 das 1959 posições do r3_C/r3_E, estratificadas pelo c4 do CALM-XL já salvo (`r3_E-escala-cabeca-XL.json`):
abertas c4 < 1e-3 (1485 disponíveis → 300 sorteadas), intermediárias 1e-3 ≤ c4 < 0,05 (359 → 100), topo c4 ≥ 0,05 (115 → 100).
Sorteio `default_rng(0)` sem reposição dentro do estrato (impl.: 300/100/100). Arquivo `posicoes_c.json` com sha256,
conferido na Spark e na 3050.

## Geradores (64 amostras por gerador e posição; mesmo contexto)
- CALM-M e CALM-XL (Spark, fp32): 64 amostras da cabeça oficial (ruído uniforme do gerador cuda semeado em 7000 + doc, igual
  para M e XL), argmax do decoder do AE → 4 ids Llama.
- Pythia-410m (contexto ≤ 512) e GPT-2-medium (≤ 256) (3050, fp16): 64 continuações T = 1 de 8 tokens, retokenizadas em 4 ids
  Llama (amostrador_lm.py da R3; inválidas contadas).
- Bloco verdadeiro: pontuado como referência.

## Pontuador e métrica
- Pythia-1b (fp16 na 3050, diferente dos geradores). Para TODOS os geradores a mesma retokenização: contexto = texto Llama do
  prefixo, tokenizado pela Pythia com BOS e cortado nos últimos 256 tokens; bloco = texto Llama decodificado dos 4 ids,
  tokenizado pela Pythia SEPARADAMENTE (sem BOS). log p_rev = Σ log p_Pythia-1b(tokens do bloco | contexto), em nats/bloco
  (impl.: prefixo compartilhado, mesmo passo `_passo_neox` validado na R3; a validação contra o forward HF é refeita no
  Pythia-1b e gravada).
- **Métrica principal**: por posição, mediana de log p_rev sobre as amostras válidas de cada gerador (≥ 8 válidas, senão a posição
  sai daquele contraste); diferença pareada por posição XL − Pythia-410m; média dessas diferenças no estrato aberto,
  IC95% por bootstrap por documento (5000 réplicas, semente 0). Reporto também a mediana das diferenças.
- Secundárias: XL − GPT-2-medium, M − XL; mesmo nos estratos intermediário e topo.
- **Fora do léxico** (impl.): palavras alfabéticas COMPLETAS dentro do bloco (descarto a 1ª se o bloco começa no meio de palavra
  do contexto e a última se o bloco termina em letra); fora do léxico = minúsculas ausentes de /usr/share/dict/american-english
  ∪ vocabulário (minúsculo) dos 62 documentos do WikiText-103 teste. Fração agregada por estrato e gerador; razão XL/Pythia
  com bootstrap por documento.
- **Blocos especiais/vazios** (ligação com r4_B): ids ≥ 128000 ou texto só de espaço → contados à parte e fora da pontuação.

## Controles
Mesmo contexto, mesmo pontuador e mesma retokenização para todos os geradores; pontuador diferente dos geradores;
GPT-2-medium como segunda referência (o pontuador Pythia-1b compartilha dados de treino e tokenizer com a Pythia-410m, o que
favorece a Pythia-410m: por isso a previsão contra a GPT-2-medium é a guarda do viés de família).

## Guardas
- Estratos de c4 fixados antes de olhar o desfecho (este arquivo).
- Pythia-1b em fp16 dentro de 3 GB (pico gravado).
- Blocos com id especial ou vazios contados à parte.
- Mesma retokenização conferida em 20 exemplos (texto do bloco → tokens Pythia → texto; gravados no JSON).
- Validação do passo com prefixo compartilhado no Pythia-1b (max |Δlogit| gravado; tolerância 0,05 em fp16).

## Critério de promoção
Diagnóstico ("vazamento") se a previsão 1 tiver IC excluindo 0 e passar na validação. Dá o critério de sucesso de um N3 de
objetivo: precisão reversa sobe sem perder cobertura.

## Execução (duas máquinas, nesta ordem)
1. Spark: `rodar_calm.py` → `$SAIDA/r4_C-vazamento-reverso_calm.json` (M e XL; ~2–3 min com cargas).
2. Orquestrador traz com `bin/trazer.sh` para `_spark/calm-fila/`.
3. 3050: `pontuar.py --calm ../_spark/calm-fila/r4_C-vazamento-reverso_calm.json` → amostras LM, pontuação e análise.
   (sem o arquivo da Spark, aborta antes de carregar modelos).

## Custo
Spark ~3 min (carga M 25 s + XL 60 s; 500 × 64 amostras por modelo). 3050 (medido no teste rápido, 22 posições, modelos já
baixados: Pythia-410m 0,6 s/pos., GPT-2-medium 0,25 s/pos. com n = 16, Pythia-1b 0,35 s/pos. com ~100 blocos únicos, pico 2,41 GB):
para 500 posições e ~257 blocos únicos por posição, ~5 + ~4 + ~7 ≈ **15–18 min** (acima dos ~5 do seletor; dentro do timeout de 40).
Validação do passo NeoX no Pythia-1b no teste: max |Δlogit| = 0,0156 (fp16). Retokenização ida e volta: 18/20 no teste.

## Notas do revisor (07/12, antes da fila; sem alteração de código)
- Viés de sobrevivência: as amostras das LMs que não se retokenizam em 4 ids Llama são descartadas, e as do CALM entram
  todas. Isso favorece as LMs, porque as descartadas tendem a ser as mais estranhas. As inválidas ficam em guardas.lm_invalidas.
  Se XL − Pythia ficar perto do limiar (entre −2 e −1 nat), a leitura deve citar esse viés.
- O bloco é tokenizado pela Pythia à parte do contexto. No meio de palavra isso gera uma tokenização não canônica e baixa o
  log p de todos os geradores. O efeito é comum dentro da posição, então a diferença pareada o cancela em boa parte.
- A mediana do log p reverso também cai com a diversidade legítima do gerador. Por isso a fração fora do léxico (previsão 4)
  é a guarda que separa "diverso" de "implausível".
