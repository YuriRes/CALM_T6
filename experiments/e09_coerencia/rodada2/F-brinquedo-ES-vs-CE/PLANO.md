# F-brinquedo-ES-vs-CE — o energy score sozinho ensina marginais e não a conjunta? ES + λ·CE corrige?

*Rodada 2 do laço · ramo F (treino) · nível N0 (CPU no Linux, ≤ 20 min) · registrado em 06/12/2026, antes de qualquer execução.*

## Pergunta
Num CALM de brinquedo com dependência forte e conhecida entre as 4 posições do bloco, uma cabeça treinada só
com o energy score (ES) reproduz o déficit de dependência visto no CALM-M (razão de excesso de MI ~0,31)?
Somar CE do bloco verdadeiro pelo decoder (ES + λ·CE) recupera a conjunta?

## Desenho (código: `rodar_n0.py`)
* **Gerador sintético**: vocabulário 64, blocos de 4 tokens; 32 moldes fixos; 64 contextos, cada um com pesos
  Dirichlet(0,3) sobre os moldes (mistura esparsa, poucos modos por contexto); cada posição é trocada por um token
  uniforme com prob. 0,1 (ruído). A dependência entre posições é forte e conhecida.
* **h** ("backbone"): vetor gaussiano fixo de dimensão 64 por contexto (o backbone não é o objeto aqui).
* **Autoencoder**: VAE pequeno (latente 16, pesos de saída amarrados ao embedding, dropout de token 0,15 e de
  latente 0,15, KL com clamp 0,5, como no CALM), treinado UMA vez (semente 0) com 75% de blocos do gerador e
  25% de blocos uniformes, e congelado. Diagnóstico: σ do encoder e acurácia vs ruído k·σ (curva do E01).
* **Cabeça**: cópia em escala do `MLPGenerator` oficial (ruído U(−½, ½) de dim. 32, 4 blocos MLP residuais
  condicionados em h, largura 256). **ES oficial**: 8 amostras, alvo y = μ + σε com 100 sorteios, β = 1,
  loss = −(dist_x − 2·dist_y).
* **Braços**: λ ∈ {0 (ES puro); 0,1; 1}, loss = −ES + λ·CE(bloco verdadeiro | decoder(z_i)), média nas 8 amostras.
  Mesma arquitetura, dados (mesmo fluxo de sorteios por semente), passos (4000, lote 128, AdamW 1e-3, cosseno)
  e sementes {0, 1, 2}. Só o objetivo muda.
* **Avaliação**: por contexto, 2000 amostras da cabeça → argmax do decoder → excesso de MI por pares e excesso de
  TC (`medidas.py`, cópia de rodada1/C-quimeras-pmi) contra 2000 blocos do gerador verdadeiro (mesmo N).
  Razão = Σ_ctx excesso(cabeça) / Σ_ctx excesso(verdadeiro), por semente, média das 3 sementes.

## Previsões (registradas antes)
* **ES puro: razão ≤ 0,5** (média de 3 sementes, IC95%).
* **ES + λ·CE (λ ∈ {0,1; 1}): razão ≥ 0,8 e ≥ +0,3 sobre o ES puro, IC95% da diferença excluindo 0.**
* Alternativa: ES puro ≥ 0,8 → o ES não é culpado em princípio; o gargalo seria a capacidade ou o h (cruzar
  com H-sonda-cabeca).

## Métrica principal
Razão de excesso de MI por pares (TC junto), IC95% por bootstrap de contextos (os mesmos contextos reamostrados
nas 3 sementes; 5000 reamostras). Diferença pareada ES+CE − ES nos mesmos contextos.

## Guardas
* referência a 0 ruído (codificar o bloco verdadeiro → μ → decodificar) com razão ≥ 0,9;
* acurácia por token (amostra vs sorteio independente do gerador, mesmo N) parecida entre os braços: ±5 p.p.;
* ES de validação (64 amostras contra 64 alvos verdadeiros μ + σε, por contexto) do braço ES+CE não piora
  mais de 10% em relação ao ES puro.
* Diagnósticos (sem critério): distância das amostras ao μ verdadeiro mais próximo em σ (comparar com 3,4σ do
  CALM), TV das marginais, fração de amostras decodificadas que são exatamente um molde.

## Controle pareado
Mesmas sementes, mesmos contextos, mesmo autoencoder congelado e mesma referência para os três braços.

## Critério de promoção
Junto com B-ruido-z-mi e a H-sonda, sustenta o pedido de N3 (fine-tune ES + λ·CE da cabeça do CALM-M) se
ES puro ≤ 0,5 e ES + CE ≥ 0,8 (com as guardas). Se ES puro ≥ 0,8: o pedido de N3 perde a base "o objetivo é o
culpado em princípio". Entre 0,5 e 0,8: inconclusivo.

## Ressalvas registradas antes
O brinquedo tem latente de 16 dim. e vocabulário 64, muito longe do CALM (128 dim., 128k tokens); um resultado
negativo (ES puro ≥ 0,8) não exclui que a escala do problema real gere o déficit. Os hiperparâmetros foram
fixados antes de ver qualquer razão; o teste rápido (`--rapido`) só verifica que o código roda.

## Custo
0 min de GPU; CPU ~10–20 min (4 threads). Saída: `resultado_n0.json`. Dependências: nenhuma.

## Adendo 1 (06/12/2026, ~21h30, ANTES da execução completa; só o teste rápido de 60 passos foi visto, sem valor informativo)
* **Escolha do autoencoder por regra fixa** (o primeiro teste mostrou que com kl_peso = 0,002 o σ do encoder
  fica minúsculo e a acurácia não cai com k·σ — margem nada parecida com a do CALM): treinam-se AEs com
  kl_peso ∈ {0,002; 0,02; 0,2}; entre os que têm acc_tok(k=0) ≥ 0,99 e acc_tok(k=1,5) ≥ 0,98, usa-se o de
  acc_tok(k=3) mais perto de 0,555 (curva do E01); se nenhum passa, o de maior acc_tok(k=0). Tudo registrado
  no JSON (`autoencoder.candidatos`).
* **Orçamento de CPU**: a CPU do Linux está disputada por outros processos do laço (load 13–66); medido ~3
  passos/s da cabeça. Para caber, passos da cabeça 4000 → 2000 e do AE 6000 → 4000 (iguais nos três braços).
  O código aceita `--dispositivo cuda` para repetir na Spark com os valores originais se for preciso.

## Adendo 2 (06/12/2026, ~22h15, ANTES da execução completa; nenhum resultado de cabeça visto além do teste de 60 passos)
* O Linux reiniciou às ~21h58 e matou a execução do Adendo 1 (estava ainda treinando os AEs). O diagnóstico dos
  AEs mostrou acc_tok(k=0) ≈ 0,91: com dropout de token na entrada, o AE do brinquedo aprendia a "corrigir" os
  tokens de ruído do gerador para o molde (a referência a 0 ruído dava razão 1,27 — guarda violada). Correção do
  AE (só do AE): sem dropout de token (dropout de latente 0,15 mantido), 50% de blocos uniformes no treino do AE,
  lr 2e-3. Calibração (`_saida_calib/`, mesmo código e sementes): kl 0,002 → acc(k=0) 0,998, acc(k=1,5) 0,997,
  acc(k=3) 0,992; kl 0,02 → 0,9975 / 0,989 / 0,815; kl 0,2 → 0,991 / 0,862 / 0,348. Pela regra do Adendo 1 o
  escolhido é **kl_peso = 0,02**; a execução completa treina só esse AE (idêntico ao da calibração).
* Execução: CPU (agora livre), 12 threads, passos da cabeça 2000, AE 4000 (Adendo 1).
