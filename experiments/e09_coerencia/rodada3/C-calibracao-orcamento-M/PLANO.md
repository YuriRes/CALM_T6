# r3_C-calibracao-orcamento-M — calibração energética e orçamento de variância da cabeça do CALM-M

*Rodada 3 · ramo C · nível N1 (Spark, CALM-M) + N0 (CPU, rótulos) · registrado em 07/12/2026 antes da execução na Spark.
Funde C-calibracao-energia, r3_B-orcamento-variancia e o lift M do R3-EMP-08. Hipótese, previsões e critério são os do
seletor da rodada 3, transcritos sem mudança; o que é escolha do implementador está marcado "(impl.)".*

## Pergunta
Os 3,38σ de distância das amostras ao μ (r1_F) vêm de quê: do ruído-alvo proposital do VAE (y = μ + σε), da incerteza
intrínseca do texto ou de inflação da cabeça (posto 64 do ruído, cegueira do ES)? A cabeça é calibrada no sentido energético?

## Hipótese
Se a cabeça for calibrada, y é intercambiável com as amostras: r = E‖X − y‖ / E‖X − X′‖ ≈ 1. Nas posições quase
determinísticas, tr Cov_cabeça ≈ tr Σ_post (a nuvem só reproduz o ruído-alvo do VAE); o excesso é inflação.
Uma só extração (N = 2000 por posição, ~990 posições do F-dispersão) também mede o lift decodificado L_M.

## Previsões (numéricas, registradas antes)
- **Calibrada**: r ∈ [0,97; 1,05] e variância do PIT por projeção ∈ [0,9; 1,1] × 1/12 (y = μ + σε).
- **Inflação**: nas determinísticas, tr Cov_cabeça / tr Σ_post ≥ 1,5 com IC excluindo 1, com ~64 autovalores < 0,1·σ̄²_post
  (impl.: σ̄² = tr Σ_post/128; "~64" lido como mediana ≥ 48).
- **Desenho do VAE**: razão ∈ [0,8; 1,25].
- **Lift**: L_M ≤ 0,5 × L_LM (Pythia/GPT-2 amostrando 4 tokens Llama de forma autorregressiva), IC excluindo 1.

## Métricas
- **Principal**: razão Σ tr Cov_cabeça / Σ tr Σ_post nas posições determinísticas (IC95% bootstrap por documento, 10.000).
- Secundárias: r para y ∈ {μ + σε, μ, amostra extra}; variância ×12 e histograma do PIT em 32 direções aleatórias fixas;
  tr(Σ⁻¹Cov)/128; espectro de Cov (128 autovalores em unidades de σ̄²) e posto efetivo; erro da média ‖m − μ‖² corrigido do
  ruído de MC (− tr Cov/N); acurácia por token/bloco.
- Lift (impl.): colisão conjunta do bloco decodificado C4 = Σ n_b(n_b − 1)/(N(N − 1)) e colisões marginais c_k;
  **L = Σ C4 / Σ Π c_k** (razão de somas, principal) e média geométrica de C4/Πc_k por posição onde ambos > 0 (secundária,
  porque a razão de somas pesa as posições concentradas).

## Definições (impl., registradas antes)
- Posição **determinística**: (GPT-2 p_bloco ≥ 0,9 e bloco alinhado com tokens do GPT-2) ou cópia (o 4-grama Llama do bloco
  já aparece no contexto). p_bloco = exp(Σ log p dos tokens do GPT-2 que cobrem os caracteres do bloco), documento inteiro
  numa passada (`rotulos.py`, N0 em CPU). Sensibilidade: p ≥ 0,5; só cópia; só GPT-2.
- Abertas = as demais, em tercis da entropia do GPT-2 no 1º token do bloco (contraste).

## Controles
- **Sanidade**: y = amostra extra da cabeça (100 amostras independentes das N) → r = 1 e PIT uniforme por construção.
- Variante y = μ. Estratos de entropia como contraste.
- Lift: braço "produto de marginais" (cada coluna k do bloco embaralhada entre as N amostras) → L ≈ 1.
- Mesmas posições do r1_F (`posicoes_wikitext(por_doc=16)`), mesmo gerador de ruído (semente 1000·0 + doc; com N = 2000 o
  layout difere do r1_F, que usava 64 amostras). M e XL (r3_E) usam o mesmo script e o mesmo ruído → pareados.

## Guardas
- Posições determinísticas ≥ 100, senão a leitura do orçamento é "inconclusivo".
- Sanidade passa: r_extra ∈ [0,98; 1,02] e var PIT_extra × 12 ∈ [0,9; 1,1].
- Fração válida das amostras do LM (retokenização) reportada; lift LM só com ≥ 2 válidas por posição.

## Critério de promoção
Diagnóstico. Libera a proposta N3 "alvo limpo / noise_size maior" (para o Gustavo) só se a razão for ≥ 1,5 com IC excluindo 1,
a sanidade passar e a validação adversarial confirmar.

## Ajuste antes da fila (impl., 07/12 ~02h30, antes de qualquer execução na Spark)
Contagem só de cópias (CPU, tokenizador): 47 de 983 posições com 16/doc e 103 de 1959 com 32/doc. Com 16/doc a guarda de
≥ 100 determinísticas falharia quase certamente (o GPT-2 com p ≥ 0,9 alinhado acrescenta poucas: 1 em 64 no teste rápido).
Por isso a fila roda com **`--por-doc 32`** (1959 posições; as 16 primeiras da permutação de cada documento são exatamente as
posições do r1_F, então o F-dispersão continua contido e analisável à parte pelo `rank_perm` dos rótulos). O r3_E usa o
mesmo valor. Custo sobe ~2×.

## Custo
Com `--por-doc 32`: Spark ~6–8 min (estimativa do implementador). Com 16/doc seria ~4–5 min (carga 30 s; 62 docs × 16 posições × 2000 amostras: cabeça, decodificação de ~2 M vetores, cdist 2000²).
Teste rápido no Linux (CPU): 2 docs, 4 posições, N = 200, 117 s. Rótulos N0: CPU do Linux (~50 min por causa da carga
da máquina). Referência LM do lift: 3050, contada no r3_E.

## Dependência
r3_B-ae-embutido-vs-avulso: N0 concluído, AE embutido = avulso bit a bit (M, L) → usar o embutido (`modelo.ae_model`).

## Execução
1. N0: `CALM_T6/.venv/bin/python rotulos.py --por-doc 32 --saida rotulos_n0.json` (as 16 primeiras da permutação = r1_F).
2. Spark: `rodar.py --modelo m --por-doc 32 --saida $SAIDA/r3_C-calibracao-orcamento-M.json`.
3. 3050 (r3_E): `lm_ref.py`.
4. CPU: `python3 analisar.py --cabeca …/r3_C-calibracao-orcamento-M.json --lm …/r3_E-escala-cabeca-XL_lm.json --saida resultado.json`.

## Correção do revisor (G2, rodada 3, 07/12 ~02h50, ANTES de qualquer execução na Spark)
**Problema (vazamento do alvo na definição de "determinística").** "Cópia" = o 4-grama do bloco VERDADEIRO já aparece no
contexto. Isso olha o alvo e não diz que o contexto o prevê. Medido nos rótulos N0: nas 103 cópias, o p_bloco mediano é
0,08 na Pythia-410m e 0,013 no GPT-2; só 21/103 têm p_Pythia ≥ 0,5. Exemplos: " in the episode \"" e " , which was performed".
Com essa definição, a "razão de inflação nas determinísticas" somaria incerteza intrínseca à variância da cabeça e empurraria a
leitura para "inflação" (justamente a que libera o N3).
**Correção (analisar.py; rodar.py e a linha de fila NÃO mudam, porque a extração grava tudo por posição):**
- Determinística (principal) = prospectiva: p_max = max(p_bloco da Pythia-410m, p_bloco do GPT-2 se alinhado) ≥ 0,5.
  Contagem N0: 27 posições em 20 documentos (p ≥ 0,9: só 2). A guarda registrada (≥ 100) FALHA por construção → a leitura
  formal do orçamento será "inconclusivo". Fica registrado aqui antes do resultado.
- Exploratório (não promove): a mesma razão nas 27 (IC por documento), em `leitura_orcamento_exploratoria_n_lt_100`, e a
  tendência da razão por faixa de p_max (<0,001; 0,001–0,01; 0,01–0,1; 0,1–0,5; ≥0,5). Uma razão que cai monotonicamente
  em direção a ~1 com p_max apoia "desenho do VAE"; uma razão que fica ≥ 1,5 também na faixa ≥0,5 apoia "inflação".
- A definição antiga (cópia ou GPT-2 ≥ 0,9) passa a ser só o "regime de cópia", descritivo, separado em cópia previsível
  (p_max ≥ 0,5) e cópia não previsível.
- O N3 "alvo limpo" NÃO pode ser liberado por este item nesta rodada (a guarda falha). As partes de calibração (r, PIT) e de
  lift não dependem da definição e seguem válidas.
- Original preservado em `_revisao/analisar_antes.py.txt`; teste ponta a ponta da análise corrigida em `_revisao/analise_rapida_revisor.json`.
