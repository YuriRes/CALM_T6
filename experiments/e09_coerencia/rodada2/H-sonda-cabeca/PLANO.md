# H-sonda-cabeca: uma cabeça maior extrai mais do MESMO h?

*Rodada 2 do laço · ramo F (pedido do Gustavo, ramo C/F, contabilizado em F) · nível N2 (treino curto aprovado) ·
registrado em 06/12/2026, antes de qualquer execução na Spark.*

## Pergunta
Com o backbone do CALM-M congelado, sondas h→z de capacidade crescente (ridge, MLP, cabeça geradora 1×/2×/4×
com o mesmo energy score) tiram do estado oculto h um z melhor que a cabeça oficial? Se sim, o gargalo está
na cabeça; se nenhuma passa da oficial, o limite está no próprio h.

## Hipótese (registrada como a mais provável): limite no h
A cabeça oficial já extrai do h praticamente tudo o que ele contém sobre o próximo bloco. Cabeças maiores,
com o mesmo objetivo e o mesmo orçamento, não melhoram o ES de forma relevante, e a média condicional E[z|h]
(o que MLP/ridge estimam) não decodifica mais blocos certos que a média das amostras da oficial.

## Previsão numérica
**"Limite no h" (esperada)**, as três juntas:
1. ES(4×) não melhor que ES(oficial) por mais de 2%: (ES_4× − ES_of)/ES_of ≥ −0,02 (ES menor é melhor);
2. R²(MLP) − R²(ridge) < 0,03 (o h é quase linear para a média; capacidade extra não acha mais sinal);
3. acurácia de bloco ao decodificar a média da melhor sonda (ridge, MLP ou média de 64 amostras da melhor
   cabeça retreinada) ≤ acurácia de bloco da média de 64 amostras da oficial + 1 p.p.

**"Gargalo na cabeça"**, qualquer uma:
- (a) a 4× melhora o ES em ≥ 5% sobre a 1× retreinada com o mesmo orçamento (IC95% da razão ES_4×/ES_1×
  com limite superior < 1) E chega a ≤ 2% da oficial (ES_4× ≤ 1,02·ES_of) ou a supera;
- (b) a média da MLP decodifica com ≥ +3 p.p. de acurácia de bloco sobre a média da oficial, IC95% excluindo 0.

Fora dos dois quadros: "inconclusivo". Se a guarda 4 falhar para as cabeças: "subtreinado" (não "limite").

## Métrica principal
Energy score no conjunto de avaliação, β = 1, igual ao treino oficial em escala de perda:
ES = E‖X − y‖ − ½·E_{i≠j}‖X_i − X_j‖ (menor é melhor), com 64 amostras por posição e alvo ruidoso
y = μ + σ·ε (100 sorteios fixos por posição, os mesmos para todas as cabeças); também contra y = μ.
Pareado por posição entre cabeças (mesmo ruído de entrada da cabeça em todas), IC95% por bootstrap sobre
documentos (2000 reamostras). Para ridge/MLP (pontuais) o ES vira E‖ẑ − y‖ (massa pontual).

Secundárias: R² da média (média de 64 amostras para as cabeças geradoras; R² = 1 − SSE/SST somado nas 128
dimensões, SST em torno da média de μ no treino); acurácia de decodificação (argmax do decoder) por token e
de bloco, sobre a média e sobre 16 amostras isoladas.

## Controle pareado e desenho
- Backbone CALM-M congelado (fp32). Pares (h_{j−1}, z_j): h_{j−1} = estado oculto do bloco j−1 (como
  `calm_t6.brier.estados_ocultos`), z_j = μ do encoder do autoencoder para o bloco j (também guardo log σ).
- Fonte: WikiText-103 **train** (EleutherAI/wikitext_document_level, wikitext-103-raw-v1, mesmo formato do
  arquivo de teste oficial), baixado no job da Spark (`huggingface_hub`), com BOS e corte em 512 tokens
  (127 alvos por documento). Documentos embaralhados com semente 0 e divididos POR DOCUMENTO:
  avaliação 160 docs (~20k posições), validação 150 docs (~19k; escolha de λ e curva de treino),
  treino 3150 docs (~400k posições). Exclusão: qualquer documento cujo título ou texto coincida com um
  documento do WikiText-103 teste (o do BrierLM).
- Braços, todos nas mesmas posições de avaliação:
  1. **ridge**: forma fechada em float64, λ escolhido na validação (grade log).
  2. **MLP** 2 camadas (LayerNorm → 1024→2048 SiLU → 128), MSE contra μ.
  3. **cabeça 1×**: arquitetura oficial (MLPGenerator, 4 blocos, ~27M parâmetros) reiniciada (init oficial,
     camada final zerada), energy loss oficial (`modelo.energy_score`, 8 amostras, 100 alvos ruidosos),
     mesmo orçamento → controle de capacidade.
  4. **cabeça 2×** (8 blocos) e **4×** (16 blocos): mesma loss, mesmo orçamento de passos e lote.
  5. **cabeça OFICIAL**: só avaliação (referência de treino longo).
  Orçamento comum: 2500 passos, lote 512 posições × 8 amostras, AdamW (β 0,9/0,95, wd 0,1 como no oficial), lr 5e-4
  (MLP 1e-3), aquecimento 5% + cosseno até 10%, clip 1,0, bf16 no treino, fp32 na avaliação.
- Teste de alinhamento h↔z feito ANTES no Linux (`--rapido`, 4 docs de teste; o venv do Linux não enxerga a
  RTX 3050, "No CUDA GPUs are available", então rodou em CPU; ver `resultado_n0.json`).

## Guardas
1. **Alinhamento**: a cabeça oficial, pelo MESMO extrator, nas posições do r1_F (WikiText-103 teste, 16 por
   doc, 1024 tokens) reproduz a acurácia por token de amostra isolada do r1_F (0,0967) dentro do IC95%;
   e o deslocamento errado (h_j em vez de h_{j−1}) cai a < 1/3 disso. Falha → bug de deslocamento, resultado nulo.
2. **Sem vazamento**: interseção de documentos treino/validação/avaliação = 0 e nenhum título/texto do
   WikiText-103 teste nos três.
3. **Memorização**: ES da oficial na avaliação (train) e nas posições de teste com |Δ| relativo < 5%
   (se falhar: a referência oficial está favorecida/desfavorecida pelo domínio; relatar, não invalida a
   comparação entre cabeças retreinadas).
4. **Curva estabilizada**: para cada sonda treinada, ES (ou MSE) de validação no checkpoint de 90% vs 100%
   dos passos com variação relativa < 1%; senão o braço é "subtreinado".
5. **Tempo** total ≤ 15 min na Spark (extração ~4, treino ~8, avaliação ~3); o script registra os tempos.

## Critério de promoção
"Gargalo na cabeça" com IC e guardas passando → base para propor ao Gustavo um N3 de cabeça maior, ou um
fine-tune ES + λ·CE com cabeça ampliada. "Limite no h" → o N3 de cabeça deixa de ser prioridade e o problema
volta para o backbone e o objetivo do treino conjunto. Decisão do N3 junto com B-ruido-z-mi e
F-brinquedo-ES-vs-CE.

## Custo
~15 min de GPU na Spark (1 item). Disco: parquet do WikiText-103 train ~300 MB no cache HF do projeto
(< 5 GB). N0 no Linux: CPU + GPU ≤ 2 min.

## Dependências
Nenhuma. Pode rodar em qualquer ordem na fila.

## Ressalvas registradas antes
- A oficial teve um treino conjunto ordens de grandeza maior (Pile, 250k passos); as retreinadas têm minutos.
  Por isso a comparação de capacidade que vale é 1× vs 2× vs 4× com orçamento igual; a oficial é o teto
  de referência. A previsão 1 sozinha é fraca (quase certa); o peso está em 2, 3 e na curva de capacidade.
- WikiText faz parte da Wikipedia, que está no Pile: o h pode estar "em domínio" (guarda 3).

## Nota do revisor (06/12/2026, antes da fila; não muda hipótese, previsão nem critérios)
- Para não depender de internet no nó, o parquet do train (md5 a46d65a7cd52133aee08fabfedf178a0, o mesmo do N0) foi
  copiado para `dados_wikitext/wikitext-103-raw-v1-train.parquet` na pasta da Spark, e a linha de fila passa `--parquet`.
  A divisão (semente 0) é idêntica à do N0.
- Ressalvas de leitura: (i) guarda 3 compara contextos diferentes (512 tokens no train × 1024 no teste do r1_F), então
  um |Δ| ≥ 5% pode vir do contexto e não de memorização; (ii) o ES com alvo ruidoso tem uma parte irredutível, o que
  comprime as razões entre cabeças: um limiar de 5% é exigente, e o IC da razão 4×/1× pesa mais que o ponto.
