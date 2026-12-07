# r4_B-saida-ae — plano (registrado ANTES de rodar, 07/12/2026, rodada 4)

**Pergunta.** (a) O CALM emite tokens especiais (BOS 128000, EOS 128001, reservados 128002–128255, pad 128256) no meio
do texto? Eles seriam apagados no decode (`skip_special_tokens`) e virariam "saltos de assunto invisíveis".
(b) A métrica euclidiana do espaço z acompanha a geometria do decoder? Ou seja, ‖Δμ‖ cresce com a distância de Hamming
entre blocos, e a fronteira de decisão do decoder fica longe nas direções em que a cabeça espalha as amostras?

**Ramo:** B (autoencoder, saída). **Nível:** N0 (CPU do Linux, 0 GPU). CALM-M em fp32 na CPU, sementes fixas.

## Hipóteses e previsões numéricas (registradas)

**(a) r4_B-especiais-bos. A previsão registrada é a NULA:**
- a1. Fração de blocos amostrados pela cabeça (CALM-M, 500 posições do WikiText-103 teste × 64 amostras, argmax do
  decoder) com algum id ≥ 128000: ≤ 0,5%. A mesma taxa vale nos ids salvos de r2_G-busca-x-modelo-v2 (T1 de M, L e XL),
  r2_D-penalidade-latente e r2_G-ancora-pythia.
- a2. Continuações com BOS (128000) depois do 1º bloco: ≤ 2%.
- a3. Norma da linha 128256 (pad) da matriz de saída do decoder (amarrada ao embedding do encoder): < 5% da mediana
  das normas.
- **Critério:** BOS em ≥ 5% das continuações, ou id especial em > 0,5% dos blocos, propõe um N1 de máscara ou de parada
  na R5 (conserto de 1 linha). Caso contrário, o slide "não é bug" passa a cobrir também a saída.

**(b) r4_B-metrica-z-vs-decoder. Previsão de que há desalinhamento:**
- b1. ρ de Spearman(‖Δμ‖, Hamming) < 0,35 em 20 mil pares, estratificados por Hamming h ∈ {1, 2, 3, 4} (5 mil cada),
  vindos de blocos do WikiText-103 **train**. O IC é feito por bootstrap por documento.
- b2. Distância mediana com h = 1 ≥ 0,7× a mediana com h = 4.
- b3. Distância até a fronteira do decoder, partindo de μ(bloco verdadeiro), nas direções da cabeça < 0,5× a distância
  nas direções aleatórias de mesma norma.
- **Falsifica (b) se** ρ ≥ 0,6 **e** a razão b2 ≤ 0,4.
- **Critério:** ρ < 0,35 com o IC inteiro abaixo de 0,35 é condição para o brinquedo r4_F-ES-espaco-decoder na R5.
  ρ ≥ 0,6 retira a explicação geométrica.

## Métodos

**Posições:** `posicoes_wikitext(tok, por_doc=8)` (as mesmas do r1_F/r3_C, as 8 primeiras de cada documento), cortadas
em 500. Os h vêm do backbone do CALM-M (fp32, CPU). São 64 amostras da cabeça por posição, com ruído `torch.rand − 0,5`
de um gerador CPU de semente 4040 + doc, decodificadas por argmax.

**(a)**
- Taxa por id e por categoria (BOS, EOS, reservados, pad) por bloco. O IC vem de bootstrap por posição.
- Ids salvos: blocos da continuação (grade de 4 a partir do início da continuação) e continuações com BOS depois do
  1º bloco.
- Controles:
  1. Blocos reais passados por encode → decode (μ) nas mesmas 500 posições. Taxa esperada: 0.
  2. Taxa de BOS por token no WikiText teste tokenizado como no treino (1 BOS por documento).
  3. Normas das linhas 128000, 128001, 128002–128255 e 128256, contra a mediana das linhas < 128000.
  4. Fração das 64 amostras em que o logit do pad fica entre os 10 maiores da posição, como diagnóstico.

**(b)**
- Pares:
  - escolho um bloco real a (alinhado na grade de 4 de um documento do train tokenizado com BOS);
  - b = a com h posições sorteadas trocadas por tokens de outro bloco real sorteado, na mesma posição k;
  - exijo token diferente; se for igual, sorteio de novo.
  - A estratificação por h é feita ANTES de calcular as distâncias.
- Documentos: os 400 primeiros do train com ≥ 64 tokens. Bootstrap por documento de a, com 2000 réplicas.
- Medidas:
  - ‖μ(a) − μ(b)‖ (principal);
  - a versão em unidades de σ (√ média ((Δμ/σ̄)²), com σ̄ = média geométrica de σ_a e σ_b);
  - controle: distância entre os embeddings concatenados dos 4 tokens (sem AE).
- Fronteira:
  - Faço isso em 60 das 500 posições, as que têm μ(verdadeiro) decodificado corretamente.
  - Direções da cabeça: u_i = (z_i − z̄)/‖z_i − z̄‖ de 8 amostras da cabeça.
  - Direções aleatórias: 8 vetores N(0, I) normalizados, de semente fixa.
  - t* = menor t ∈ (0, 40] em que argmax decode(μ + t·u) ≠ bloco verdadeiro. Uso grade de 20 passos (de 2 em 2) e refino por
    bissecção de 8 iterações no 1º intervalo que troca; se não trocar até 40, t* = 40, censurado e reportado.
  - Razão das medianas head/aleatória, com bootstrap por posição.
  - Como referência de escala, também reporto ‖z_i − z̄‖ mediano (o raio da nuvem da cabeça).

**Guardas.**
- Amostragem da cabeça na CPU com semente fixa.
- Pares estratificados antes das distâncias.
- O train não se sobrepõe ao teste: confiro por hash, com a função do H-sonda `dados.py`.
- Reporto a fração censurada de t*.

**Custo:** 0 GPU, ~10–20 min de CPU.
