# r3_D-juizes-confundidores — plano (registrado antes de rodar, 07/12/2026)

**Pergunta.** No regime coerência ≤ 1, a escolha do juiz é quase toda prevista por confundidores superficiais (Δrep4,
Δdígitos/pontuação, Δcomprimento, Δ"the the")? Isso explicaria o pen_0.5 (0,655)? E: montar o lote novo de juízes com
controle nulo M_G × M_D (lacuna 4), filtro × oficial com guarda nova (lacuna 5), XL × M_G da mesma execução (extra) e os
pares do r3_G-T1-exato-referencia. (R3-EMP-02.)

**Ramo:** D (congelado para GPU; só N0 + juízes). **Nível:** N0 (CPU) + juízes (W2).

**Previsão numérica (registrada).**
- Δrep4 prevê a escolha (escolhe o menos repetitivo) em ≥ 75% dos pares com |Δrep4| > 0 e coerência ≤ 1.
- Ajustada pelos confundidores, a preferência de pen_0.5 cai para um IC contendo 0,5; XL > M permanece > 0,5 com IC excluindo 0,5.
- Em coerência ≥ 2, os confundidores explicam < 55% (acurácia de previsão da escolha).
- Lote (W2): controle nulo ≈ 50%; filtro ≥ 60% (Wilson) reabre D-filtro/B-reprojecao; XL × M_G com Wilson excluindo 50% →
  "XL > M" deixa de ser só ordinal.

**Dados N0.** `rodada2/julgamento/textos.jsonl` (textos mostrados), `notas_juizes.json` (2 juízes × 260), `_chave/gabarito.json`.
Confundidores calculados no texto MOSTRADO: rep4 (fração de 4-gramas de palavras repetidos), fração de dígitos e de pontuação
(caracteres), nº de palavras, "the the" por 100 palavras, fração de tokens não-ASCII. Δ = braço − referência.

**Métrica principal.** Preferência ajustada: logística da escolha do braço (empate = 0,5, tratado como meia observação em cada
sentido) com interceptos por conjunto e coeficientes comuns dos Δconfundidores (+ efeito fixo de juiz; statsmodels não está no
ambiente, então: logística ponderada via scipy, IC por bootstrap por prompt — aproximação do efeito misto juiz/prompt registrada).
Preferência ajustada do conjunto = σ(intercepto) (Δconf = 0). Estratificada por coerência (≤ 1 / ≥ 2; coerência dada pelo juiz).
Validação cruzada deixando um conjunto fora: acurácia de previsão da escolha só pelos confundidores.

**Controles.** Pares idênticos (empates) e humano × loop como âncoras (o modelo deve prever humano no loop); pares Pythia–XL
(o efeito deve sobreviver ao ajuste).

**Lote novo (montado aqui; julgamento = W2).** Prompts16 do G-ancora (M_G, XL do r2_G-ancora-pythia; M_D = oficial do
r2_D-centroide-medoide; filtro = condição `filtro` do r2_D-penalidade-latente) e os 32 prompts do G-busca (pares do
r3_G-T1-exato-referencia). Conjuntos: CTRL-nulo-MG-MD (32), D-filtro-oficial (32, filtro × M_D), XL-MG (32), G-P1puro-XLT1 (≤64),
G-P1puro-Pp09 (≤32), G-nulo-XLs0s1 (≤32), mais controles humano × loop (13) e idênticos (13). Mesma limpeza do R2, A/B
balanceado por hash dentro do conjunto, ids opacos, nenhum lote com prompt repetido, guarda nova anotada no gabarito
(Δrep4, Δrep de caracteres-subpalavra, fração numérica/pontuação) para a análise ajustada do W2. Instrução ao juiz (proposta):
escolher pela coerência de sentido e ignorar repetição como desempate quando ambos forem incoerentes (escrever "empate").

**Critério.** Ramo D continua congelado para GPU. Candidato a N2 na R4 (pen_0.5, ≥ 50 prompts, CRN) só se o controle nulo der ~50%
sem correlação com Δrep e a preferência ajustada tiver IC excluindo 0,5. Se XL > M não sobreviver ao ajuste, sai dos slides.

**Custo.** 0 GPU; ~1 min de CPU + julgamento (W2).

## Adendo do revisor G4 (07/12, ANTES de qualquer julgamento do lote r3)
Regra para empates no W2, porque a instrução nova manda responder "empate" quando os dois textos forem incoerentes, e isso
puxa toda preferência para 50% no regime de coerência baixa:
- Principal: preferência = vitórias / (vitórias + derrotas), sem os empates (Wilson sobre não-empates), com a taxa de empate
  relatada por conjunto e por juiz. Secundária: empate = 0,5 (comparável ao R2).
- Controle nulo: ~50% sobre não-empates **e** taxa de empate parecida com a dos conjuntos experimentais da mesma fonte.
  Os 8 pares idênticos por construção do CTRL-nulo-MG-MD contam como âncora de empate, não entram no nulo.
- IC com cluster por prompt (os 61 pares do G-P1puro-XLT1 vêm de 32 prompts × 2 sementes).
- Comparações com o R2 (pen_0.5 0,655; XL>M 0,75) só valem como ordem de grandeza: a instrução ao juiz mudou.
