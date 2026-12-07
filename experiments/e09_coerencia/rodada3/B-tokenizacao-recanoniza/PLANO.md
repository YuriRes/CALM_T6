# r3_B-tokenizacao-recanoniza — PLANO (registrado antes de rodar)

- **Pergunta**: o decoder do AE gera segmentações de ids que o tokenizer Llama-3 nunca produz (ex.: ' t'+'he'), que voltam
  ao backbone sem retokenização (fora da distribuição de treino)? Se sim, recanonizar antes de realimentar melhora a coerência?
- **Ramo**: B. **Nível**: N0 (estágio 1, CPU) → N1 (estágio 2, Spark, CALM-M; SÓ se o estágio 1 der ≥2/100 no M).

## Estágio 1 (N0, CPU do Linux) — `analisar.py`
- **Detector**: para cada continuação (ids verdadeiros gravados no JSON), texto = decode(ids); ids' = encode(texto, sem especiais);
  difflib.SequenceMatcher(ids, ids', autojunk=False); um token de `ids` é "não canônico" se não está num opcode `equal`.
  Bloco de 4 (grade da continuação, que começa em início de bloco) é não canônico se contém ≥1 token não canônico.
- **Fontes**: M oficial T=1/2 N=2000 = `r2_D-penalidade-latente` (condição `oficial`, 16 prompts × 2 sementes × 160 tokens);
  M e XL pareados = `r2_G-ancora-pythia` (16 prompts × 2 sementes, mesmos prompts); M T=1/2 de 64 tokens = `r1_B-thethe-fase-decoder` (`oficial`).
- **Controles**: (a) ids humanos verdadeiros (`humanos` do D-penalidade; taxa ~0, checa o detector — o 1º token pode ser corte no meio de palavra:
  reporto com e sem o 1º bloco); (b) reconstrução do AE a partir de μ (encoder avulso = embutido, ver r3_B-ae-embutido) dos blocos humanos,
  argmax do decoder, mesma detecção (<0,2/100 previsto).
- **Previsão (registrada)**: no M, ≥2 blocos não canônicos por 100, IC95% (bootstrap por prompt) excluindo 0; ≥30% das continuações
  (primeiros 64 tokens) com ≥1 segmento não canônico; XL/M ≤0,75 (pareado por prompt no G-ancora); rep4 nos 4 blocos seguintes a um bloco
  não canônico > após blocos canônicos (diferença pareada por texto, IC excluindo 0).
  **Falsifica** se a taxa no M for <0,5/100 → estágio 2 cancelado. Entre 0,5 e 2/100: estágio 2 também não roda (condição ≥2/100).
- **rep4 local**: para o bloco b, janela = tokens dos blocos b+1..b+4; fração das posições de 4-gramas de tokens na janela cujo 4-grama
  já apareceu antes na mesma continuação. Só blocos com janela completa.

## Estágio 2 (N1, Spark, condicional) — `rodar.py`
- Geração CALM-M oficial T=1/2 N=2000, 30 prompts, 2 sementes. Braço "recanoniza": a cada passo, retokeniza canonicamente a continuação
  gerada; troca o contexto só se o comprimento novo for ≡ comprimento antigo (mod 4) e então faz forward completo sem KV-cache.
  Braço "oficial": mesmo laço sem a troca. Controle nulo oficial×oficial (sementes diferentes) no mesmo lote; A/B por hash. CRN do
  r3_G-ruido-comum-pareado se disponível (implementado aqui: gerador por (semente, prompt, passo)).
- **Previsão conservadora**: preferência do juiz pela recanonização 50–58% em pares com coerência ≥2; mecanismo causal só se ≥60% (Wilson exclui 50%).
- **Guardas**: troca aplicável em ≥70% dos passos (senão inconclusivo); ppl GPT-2 ≤1,3×.
- **Promoção (R4)**: ≥60% em coerência ≥2, Wilson excluindo 50%, controle nulo ~50%, rep4 −≥3 p.p., validação adversarial.
- **Custo**: estágio 1: 0 GPU; estágio 2: ~6 min Spark.

## Revisão (revisor G1, rodada 3) — estágio 2 REPROVADO para a fila
- Simulação N0 em CPU do protocolo de troca sobre as 32 continuações oficiais do r2_D-penalidade (`_saida_teste/revisor_sim_aplicabilidade.py`):
  1280 passos, 471 precisam de troca (36,8%), só 18 aplicáveis (3,8%; Δlen quase sempre −1, não ≡0 mod 4); 13/32 continuações terminam com
  ids não canônicos pendentes. A guarda registrada (troca aplicável em ≥70% dos passos) falharia quase com certeza → estágio 2 sairia inconclusivo.
- O estágio 1 (N0) fica válido como resultado. Para a R4: redesenhar a troca para ser sempre aplicável (ex.: recanonizar e completar/cortar a cauda até
  múltiplo de 4, ou recanonizar só até a última fronteira congruente), registrar a nova guarda e testar de novo antes de gastar GPU.
