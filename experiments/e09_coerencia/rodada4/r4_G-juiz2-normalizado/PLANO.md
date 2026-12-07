# r4_G-juiz2-normalizado — plano (registrado antes de rodar, 07/12/2026, rodada 4)

**Pergunta.** (a) Os resultados de juiz da R3 (G-T1 59/60, XL>M_G 0,806 etc.) sobrevivem a um 2º juiz? (b) O 59/60 do
G-T1 está inflado por formato (artefatos do WikiText, comprimento, frase cortada, lado vazio)? (c) Uma log-ppl GPT-2 que só
pontua a 1ª ocorrência de cada 4-grama ("dedup") concorda com o juiz mais que a log-ppl bruta?
Junta r4_G-juiz2-completo (lacuna 8), r4_G-normalizacao-juiz e r4_G-metrica-dedup-juiz.

**Ramo:** G. **Nível:** N0 (0 GPU). Julgamento = workflow de julgamento (W2), 2 juízes cegos por lote. (c) = GPT-2 small na CPU do Linux.

## Previsões numéricas (registradas)
- (a) Concordância juiz1 × juiz2 ≥ 0,80 (principal: concordância bruta em 3 categorias A/B/empate nos itens experimentais;
  secundárias: κ de Cohen, concordância só nos itens sem empate em nenhum dos dois, e juiz1-R3 × cada juiz da R4 nos 236 itens crus).
- (b) Com textos normalizados, preferência pela Pythia T=1 puro sobre CALM-XL T=1 ≥ 0,95 nos não-empates, Wilson inferior
  ≥ 0,85 (por juiz) e concordância entre os juízes ≥ 0,80 no subconjunto normalizado.
- (c) Dedup concorda com o juiz em ≥ 0,75 dos não-empates, contra ≤ 0,60 da bruta; diferença (dedup − bruta) com IC por prompt
  excluindo 0. Combinada (logística em Δbruta, Δdedup, Δrep4) com validação cruzada por prompt ≥ 0,80.

## Regras de normalização (FIXADAS AQUI, antes de rejulgar)
Fonte: as gerações originais completas (CALM-XL T=1 64 tokens do r2_G-busca-x-modelo-v2_xl; Pythia T=1 puro e top-p 0,9
80 tokens do r3_G-T1-exato-referencia), não o texto já cortado do lote R3. Prompt mostrado = o mesmo do R3 (últimas 40 palavras).
1. **Artefatos**: a limpeza do R3 (`montar_pares.detok` + pós-passo de pontuação) e, além dela: remover `<unk>`, `@` solto,
   caracteres de controle e espaços não separáveis; colapsar espaços. NÃO se mexe em conteúdo do modelo (palavras malformadas,
   símbolos, parênteses desbalanceados ficam: isso é o que o juiz deve avaliar).
2. **Comprimento + frase completa**: pontos de corte de cada lado = nº de palavras c ≥ 12 tal que a palavra c termina em
   `.`, `!` ou `?` (aceitando aspas/parêntese de fechamento depois). Escolhe-se o par (cA, cB) que maximiza min(cA, cB) sob
   max/min ≤ 1,15 e c ≤ 96; desempate pelo menor |cA − cB|. Regra "frase_completa".
3. **Sem par viável**: os dois lados cortados no mesmo nº de palavras W = min(nA, nB, 96) e a última frase (incompleta) dos
   DOIS lados termina em " …" (pontuação final solta removida antes). Regra "reticencias_simetricas" (o corte fica igualmente
   sinalizado dos dois lados). Proporção de cada regra relatada.
4. **Lado vazio**: lado com < 12 palavras após a limpeza → par descartado (contado).
Juízes cegos à normalização: os itens normalizados vão misturados aos crus, com ids opacos, A/B balanceado por hash dentro do
conjunto e nenhum lote com documento repetido (o par cru e o normalizado do mesmo prompt nunca caem no mesmo lote).

## Lote (montado aqui por `montar_lote.py`; julgado no W2 por 2 juízes)
- **CRU (controle)**: os 236 itens da R3 com os MESMOS textos e a mesma ordem A/B (ids novos). Permite juiz1-R3 × juízes R4 e
  o controle "mesmos pares sem normalização, mesmos 2 juízes, mesma sessão".
- **NORM**: G-P1puro-XLT1-N (todos os pares válidos, s = 0, 1), G-P1puro-Pp09-N (calibração, s por hash como na R3),
  CTRL-humano-loop-N (13: humano normalizado × loop sintético do mesmo comprimento) e CTRL-identico-N (6).
- **D** (do r4_D-pares-e-voto): pares com |Δrep4| ≤ 0,05 (ver PLANO de lá).
Instrução: a da R3 + nota de coerência para os DOIS lados (`coerencia_A`, `coerencia_B`, 1–5).

## Métricas e análise (`analisar.py`, depois do W2)
- (a) concordâncias acima, por conjunto e global; IC por bootstrap por prompt.
- (b) preferência = vitórias/(vitórias+derrotas) por juiz (Wilson) e combinada (bootstrap por prompt, 2 juízes empilhados);
  taxa de empate; diferença NORM − CRU pareada por (prompt, semente) com bootstrap por prompt; notas médias dos dois lados.
- (c) agora (N0, rótulos existentes: R2 2 juízes × 260 e R3 juiz 1 × 236) e de novo com os rótulos da R4. Unidade = (juiz, par)
  não-empate; exclui CTRL-identico. Bruta = log-ppl média GPT-2 small dos tokens da continuação mostrada, condicionada ao prompt
  mostrado; dedup = idem, só nos tokens cujo 4-grama (de tokens GPT-2, terminando no token) não apareceu antes na continuação.
  Métrica escolhe o lado de menor valor. Linha de base rep4 (escolhe o menos repetitivo) nos pares com |Δrep4| ≤ 0,05.
  Combinada: logística (numpy) em [Δbruta, Δdedup, Δrep4], validação cruzada deixando um prompt de fora.
  IC: bootstrap por prompt (prompts p16 são os mesmos na R2 e R3 → mesmo cluster).

## Controles e guardas
Âncoras humano × loop (100% humano esperado) e par idêntico (empate esperado); viés A/B (fração de "A" nos não-empates por juiz
entre 0,40 e 0,60, binomial); juízes cegos ao rótulo e à normalização; regras de normalização fixadas acima.

## Critério de promoção (pré-requisito dos slides)
G-T1 vai para os slides só com concordância ≥ 0,80 E efeito mantido (Wilson inferior > 0,5 nos dois juízes). Se a preferência
normalizada cair abaixo de 0,85, o slide diz "déficit parcialmente de formato". (c) vira instrumento de triagem se a dedup
superar a bruta com IC excluindo 0.

**Custo.** 0 GPU; CPU ~5 min (GPT-2 small, ~1000 textos); julgamento ~430 itens × 2 juízes no W2.

## Emenda (07/12 ~04:45, ANTES de qualquer julgamento do lote r4)
Na 1ª montagem, um resto partido de `@-@` ("T3.5 @-T4.5") passou pela regra 1. A regra 1 passa a remover também os restos
partidos `@-`, `-@`, `@,`, `@.` (viram o sinal sem espaços). Continua sendo só formato. Nada mais muda.
Resultado da montagem: G-P1puro-XLT1-N com 60 pares (2 descartes por lado vazio/inválido além dos 3 inválidos da R3), 18 pela
regra "frase_completa" e 42 por "reticencias_simetricas" (o CALM-XL T=1 raramente fecha frase em ~45 palavras).
