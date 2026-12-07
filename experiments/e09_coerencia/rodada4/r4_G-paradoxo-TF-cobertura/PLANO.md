# r4_G-paradoxo-TF-cobertura — paradoxo do teacher forcing: massa média × cobertura (+ déficit × entropia intrínseca)

*Rodada 4 · ramo G · nível N0 (CPU do Linux, só JSONs da R3) · registrado em 07/12/2026 ANTES de recalcular.
Junta r4_A-deficit-x-entropia-intrinseca. Escolhas do implementador marcadas "(impl.)".*

## Declaração de exploração
A observação "a massa média empata com a Pythia, mas a cobertura é a metade" veio de uma ESPIADA exploratória dos
proponentes da R4 nos mesmos JSONs. Este item é, portanto, EXPLORATÓRIO e não promove sozinho: só vira slide se o
r4_E-cobertura-escala-holdout confirmar em posições novas. As variantes abaixo são fixadas antes de recalcular.

## Pergunta
(a) O déficit de geração está na massa MÉDIA dada ao bloco verdadeiro ou na DISTRIBUIÇÃO dessa massa entre posições
("tudo ou nada": afiado nas quase determinísticas, p≈0 nas abertas)?
(b) O déficit CALM-XL × Pythia cresce com a entropia intrínseca do bloco (limite da cabeça/ES em distribuições
multimodais) ou se concentra na baixa entropia (falta informação em h)?

## Dados (todos já existentes, 1959 posições, 62 documentos, WikiText-103 teste, posicoes_wikitext(por_doc=32, semente 0))
- CALM-M: `_spark/calm-fila/r3_C-calibracao-orcamento-M.json` (N = 2000 amostras da cabeça, fp32; p_true = acc_bloco, c4).
- CALM-XL: `_spark/calm-fila/r3_E-escala-cabeca-XL.json` (idem, mesmo ruído).
- Pythia-410m e GPT-2: `_laco/fila3050/saidas/r3_E-escala-cabeca-XL_lm.json` (64 amostras T=1 retokenizadas em 4 tokens
  Llama; p_hat = fração das VÁLIDAS iguais ao bloco; n_validas por posição; c4).

## Definições (fixadas antes)
- p_true(X, pos): CALM = acc_bloco (K = round(2000·acc) acertos em N = 2000); LM = p_hat (acertos/n_validas).
- **Cobertura com n igualado** (impl.): a referência é a Pythia; n = n_validas da Pythia na posição.
  cov_Pythia = 1[acertos_Pythia ≥ 1] (empírica, n draws). cov_CALM = E[1[≥1 acerto em n sorteados sem reposição das
  2000]] = 1 − C(N−K, n)/C(N, n) (hipergeométrica; estimador não viesado da mesma quantidade P(≥1 acerto em n)).
  GPT-2: cobertura empírica com o próprio n_validas (reportada; não entra nas razões principais).
- Razão de cobertura Pythia/X = Σ cov_Pythia / Σ cov_X (razão de médias) sobre as posições da variante.
- **Variantes (todas reportadas):**
  V1 principal: todas as posições com n_validas_Pythia ≥ 2 (1958);
  V2: ponderada por n_validas (Σ w·cov / Σ w·cov);
  V3: n_validas_Pythia ≥ 48;
  V4: sem contexto no meio de palavra (bloco cujo 1º token Llama não começa com 'Ġ'/'Ċ', com 1º caractere alfanumérico,
      e o token anterior terminando em caractere alfanumérico → excluído);
  V5: hit empírico subamostrado do CALM (um sorteio hipergeométrico por posição, semente 0) no lugar da esperança;
  V6 (guarda extra, ligação com r4_A): n_validas ≥ 56.
- Razão das médias de p_true Pythia/XL (Σ p_P / Σ p_XL) em V1.
- **κ4** (impl., interpretação registrada): calibração "no grande" do bloco: κ4 = Σ_pos p_true / Σ_pos c4. Para um modelo
  correto, E[p(y_verdadeiro)] = Σ_y p(y)² = c4. Calculado para M, XL, GPT-2 (e Pythia, reportada).
- **Decil topo** (impl.): definido pela entropia intrínseca da Pythia, sem olhar o p_true: as 10% posições com MAIOR c4_Pythia
  (menor H2). "Fora do decil topo" = as outras 90%. Razão XL/Pythia de p_true médio aí. Também reportado o "decil topo"
  definido por max(p_P, p_XL) como sensibilidade (seleciona pelo desfecho; só descritivo).
- (b) **H2_Pythia** = −log c4_Pythia (Rényi-2 do bloco, 64 amostras). 28% das posições têm c4 = 0 (H2 censurada ≥ log(n(n−1))).
  Bins: as posições com c4 > 0 em quintis de H2 (5 bins) + 1 bin censurado. Déficit por bin
  Δ_b = log(Σ p_Pythia / Σ p_XL) em nats/bloco (razão de somas dentro do bin, evita log 0).
  **Inclinação principal**: MQO de Δ_b sobre a H2 média do bin, nos 5 bins finitos. Sensibilidade: com o bin censurado
  (H2 = seu limite inferior). Controle: mesma inclinação para GPT-2 contra Pythia (Δ^G_b = log Σp_P/Σp_G) e para M.
  Se algum bin tiver Σp_XL = 0 numa réplica bootstrap, a réplica soma 1/(2·2000) por posição ao XL (e registra quantas).

## Previsões (transcritas do seletor)
(a) Razão de cobertura Pythia/XL ≥ 1,5 com IC excluindo 1 em TODAS as variantes; razão das médias Pythia/XL com IC
contendo 1; κ4 ∈ [0,9; 1,05] para M, XL e GPT-2; fora do decil topo, XL/Pythia em p_true ≤ 0,6 com IC < 1.
(b) Inclinação > 0 com IC excluindo 0 → "cabeça/ES em multimodais"; < 0 com IC excluindo 0 → "falta informação em h";
IC contendo 0 → nulo registrado.

## Métrica principal
(a) razão de cobertura com n igualado (V1), IC95% por bootstrap por documento (62 docs, 5000 réplicas, semente 0, percentil).
(b) inclinação do déficit sobre H2_Pythia, mesmo bootstrap.

## Controles
Mesmas 1959 posições, contexto e bloco verdadeiro para os quatro modelos; mesmo n efetivo (n_validas da Pythia) para
as coberturas. GPT-2 como segunda referência AR; em (b), a inclinação GPT-2 × Pythia dá a forma de um déficit de
"capacidade geral".

## Guardas
- Reportar as duas agregações (razão de somas e média por posição) onde couber.
- Pythia c4 e p_hat vêm das mesmas 64 amostras: em (b) o binning por H2 e o numerador do déficit compartilham ruído
  (limitação registrada; o XL é independente).
- Falsifica se a cobertura Pythia/XL < 1,3 em qualquer variante.

## Critério de promoção
Exploratório: não promove sozinho. Vira slide só se o r4_E-cobertura-escala-holdout confirmar em posições novas.

## Custo
CPU, < 2 min (inclui tokenizar 62 documentos para os estratos de palavra).
