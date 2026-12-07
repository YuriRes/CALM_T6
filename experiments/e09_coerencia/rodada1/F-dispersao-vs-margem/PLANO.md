# F-dispersao-vs-margem — a cabeça é superdispersa em relação à margem do decoder?

*Rodada 1 do laço · ramo F (treino; teste sem treino) · nível N1 · registrado em 06/12/2026, antes de qualquer execução.*
*Junta F-es-plano e F-amostras-fora-da-margem.*

## Pergunta
As amostras da cabeça geradora caem fora da margem decodificável do autoencoder (~1,5σ por dimensão, E01)?
E o energy score, que treinou a cabeça, é quase indiferente a nuvens mais largas ou mais estreitas, de modo
que estreitar a nuvem melhoraria a acurácia sem o ES "perceber"?

## Hipótese
A cabeça foi treinada por energy score (β = 1, 128 dimensões, alvo ruidoso y = μ + σ·ε). O ES é quase plano
para nuvens alargadas, então o treino tolera amostras fora da margem do decoder. Teste em teacher forcing,
sem treino:
(a) distância das amostras ao z verdadeiro em unidades de σ: d = sqrt(média_d ((z_d − μ_d)/σ_d)²) — a mesma
unidade do E01 ("k" do ruído relativo: k = 1,5 → 99,6% de blocos certos; k = 2 → 85,7%);
(b) escalar as amostras em torno da média por posição, X' = m + a(X − m), com a de 0,6 a 1,4 (passo 0,1),
e medir o ES contra a acurácia de bloco e o Brier-1 de amostra única. a = 0 (decodificar a média das 64
amostras) responde à parte "média vs amostra isolada".

## Previsão (numérica, registrada antes)
(a) mediana de d ≥ 1,5 em ≥ 70% das posições; decodificar a média de 64 amostras acerta ≥ 2× mais tokens
que uma amostra isolada.
(b) |ES(a) − ES(1)|/|ES(1)| < 2% para a entre 0,8 e 1,2, enquanto a acurácia de bloco varia > 15% relativos;
o mínimo do ES fica em a ≈ 1 e o máximo da acurácia em a < 1.
Falsifica se o ES subir > 10% já em a = 1,2, ou se as amostras ficarem dentro de 1,5σ.

## Métrica principal
Acurácia por token: decodificação da média vs amostra isolada (pareado por posição); curva ES(a) vs
acurácia de bloco(a).

## Métricas de guarda
* Brier-1 e Brier-4 de amostra única (estimador U com as 64 amostras: 2·acerto − colisão) em cada a;
* ES contra o alvo determinístico μ e contra o alvo ruidoso y = μ + σε (100 sorteios fixos, como no treino);
* a* escolhido em metade dos documentos (pares) e avaliado na outra metade (ímpares).

## Controle pareado
~990 posições do WikiText-103 (teste): 16 por documento nos 62 documentos (primeiros 1024 tokens, com BOS),
sorteadas por uma permutação fixa por documento (semente 0 + índice do documento) — as 5 primeiras de cada
documento são as posições do C-quimeras-pmi. Mesmos estados ocultos e MESMO ruído para todos os valores de a
(só muda a escala); a = 1 é o controle; 64 amostras por posição; 3 sementes de ruído da cabeça; bootstrap
por documento (10.000 reamostras). CALM-M, pesos fp32, cálculo fp32 (o ES é sensível a arredondamento).

## Critério de promoção
Promove para N2 (repetir em L/XL), e fica registrado como candidato a N3 (ES + λ·CE pelo decoder, com
aprovação do Gustavo), se a diferença pareada acurácia(a*) − acurácia(1), no melhor a* < 1 escolhido na
metade A, tiver IC95% que exclui 0 na metade B, com variação do ES ≤ 2% no mesmo intervalo. Guarda: o
Brier-1 de amostra única também melhora em a* (não trocar acerto por pior calibração).

## Custo estimado
~6 min de GPU na Spark: 990 posições × 64 amostras × 11 escalas × 3 sementes ≈ 2,1 M decodificações
(~1,5 min) + forward de 62 documentos + carga ~30 s.
