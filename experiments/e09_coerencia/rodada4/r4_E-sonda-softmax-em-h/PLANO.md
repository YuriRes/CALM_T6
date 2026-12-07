# r4_E-sonda-softmax-em-h — h contém os 4 próximos tokens? Sonda softmax por posição × Pythia × CALM

*Rodada 4 · ramo E · nível N1 (rebaixado de N2; só o M) · Spark · registrado em 07/12/2026 ANTES da execução. Hipótese,
previsões e critério do seletor; escolhas do implementador marcadas "(impl.)".*

## Pergunta
Uma sonda linear softmax, com saída atada ao embedding do CALM e uma projeção por posição k = 1..4, lê de h a distribuição
dos tokens do próximo bloco sem passar pelo ES nem pelo VAE. Se fica perto da Pythia, o gargalo está no caminho latente
(cabeça/objetivo/AE); se fica longe, o limite está em h. Reabre E pela lacuna 6 (R² saturado).

## Previsões (registradas antes)
- **Leitura latente:** CE da sonda em k = 1 ≤ CE_Pythia + 0,7 nat, E a CE somada no bloco fica ≥ 2 nats melhor que o
  −log p_hat do CALM no mesmo bloco, com IC excluindo 0.
- **Leitura h:** CE em k = 1 ≥ CE_Pythia + 1,5 nat, E a lacuna sonda − CALM tem IC contendo 0.
- Secundária: a vantagem da sonda (CE_Pythia − CE_sonda) cresce de k = 1 a k = 4.
- Outra combinação: intermediário.

## Métricas
- **Principal:** CE por posição k (nats/token) da sonda nas 1959 posições do WikiText teste (`posicoes_wikitext(por_doc=32)`),
  contra a Pythia-410m e o p_hat do bloco do CALM-M nas mesmas posições, bootstrap por documento (5000).
- Sonda (impl.): logits_k = (W_k ẑ + b_k) Eᵀ + c, E = `transformer.embed_tokens` do CALM-M (congelado), ẑ = h padronizado pela
  média/desvio do treino (afim → sonda linear), c compartilhado e iniciado no log-unigrama do treino. AdamW lr 1e-3 (aquec.
  100), lote 1024, autocast bf16 no treino, avaliação em fp32. CE do bloco da sonda = Σ_k CE_k (fatorada por posição).
- Pythia (impl.): CE_k = −[lp(início do bloco, fim do token Llama k) − lp(início, fim do token k−1)], lp = soma do log p dos
  tokens da Pythia que cobrem algum caractere do trecho (método do rotulos.py da R3), contexto = documento até o bloco (janela
  1024 da Pythia). Exata quando há fronteira de token da Pythia nas duas pontas (`alinhado_k`); reportamos também só as alinhadas.
- CALM (impl.): p_hat = acc_bloco da cabeça oficial com N = 2000 nas mesmas posições (`r3_C-calibracao-orcamento-M.json`,
  já em $SAIDA); **p_hat = 0 → piso 1/N = 1/2000, declarado antes** (limita o −log p_hat do CALM a 7,6 nats e favorece o CALM).
  Também a lacuna só nas posições com p_hat > 0.
- Secundária (impl., registrada antes por causa do piso): probabilidade média do bloco verdadeiro em escala linear, sem piso
  (E[p_sonda], E[p_Pythia], E[p_hat_CALM]) e as diferenças pareadas.

## Controle
A mesma sonda treinada em h embaralhado entre posições (permutação fixa, semente 99), com os mesmos passos (piso). Treino em
WikiText-103 train (3000 docs × 512 tokens, ~381 mil posições; divisão do H-sonda, sem títulos/textos do teste), avaliação
separada. CE de validação no domínio do treino (100 docs) reportada.

## Guardas
- Timebox de 6 min (impl.: o orçamento que sobra depois de carga, extração e Pythia é dividido entre a sonda real e a
  embaralhada; a embaralhada usa exatamente os passos que a real alcançou; passos registrados).
- Piso embaralhado claramente pior (impl.: CE_emb − CE_sonda em k = 1 ≥ 0,5 nat com IC > 0); senão o item é INVÁLIDO.
- p_hat = 0 com piso 1/N declarado antes (acima).
- Sem posições do teste no treino (`vazamento` no JSON; divisão por documento com exclusão de títulos e textos do teste).

## Critério de promoção
Diagnóstico cabeça × h: a leitura "latente" com IC excluindo 0 e validação adversarial condiciona qualquer N3 de cabeça; a
leitura "h" reforça "N4 não".

## Problema conhecido do desenho (registrado antes)
Com o piso 1/N, o −log p_hat do CALM fica ≤ 7,6 nats, enquanto a CE fatorada da sonda no bloco tende a ficar bem acima disso
(o teste rápido, sem treino, dava ~33 nats; a Pythia fica perto de ~10 nats no bloco). As duas previsões em CE de bloco podem
falhar por construção (nem "latente" nem "h"). Por isso a métrica linear E[p] fica registrada como secundária.

## Custo
~6 min de Spark (timebox): carga ~35 s, extração ~40 s, Pythia (já em cache na Spark) ~30–60 s, sondas ~1–1,5 min cada.
Teste rápido na CPU do Linux (3 docs, 20 passos): 488 s (CPU).

## Comando (fila Spark)
`r4_E-sonda-softmax-em-h|python3 <RAIZ_SPARK>/_laco/rodada4/r4_E-sonda-softmax-em-h/rodar.py --parquet <RAIZ_SPARK>/_laco/rodada2/H-sonda-cabeca/dados_wikitext/wikitext-103-raw-v1-train.parquet --calm-json "$SAIDA/r3_C-calibracao-orcamento-M.json" --saida "$SAIDA/r4_E-sonda-softmax-em-h.json"`

## Revisão (revisor G1, R4): REPROVADO para a fila desta rodada
- As duas previsões principais dependem de "CE do bloco da sonda vs −log p_hat do CALM". Com o piso 1/N, o CALM fica em
  ≤ 7,6 nats, e a sonda fatorada (e até a Pythia, ~10 nats) fica acima disso. Assim nem "latente" nem "h" são alcançáveis:
  o veredito sai "intermediario" por construção, e a previsão não é falsificável.
- A leitura "h (limite em h)" é exagerada para uma sonda LINEAR treinada ~1 min sem critério de convergência. Sonda longe
  da Pythia não separa "limite em h" de "sonda linear ou subtreinada" (o mesmo confundidor que o r4_C-subtreino testa).
- O veredito em k = 1 usa todas as posições, mas a CE da Pythia só é exata nas alinhadas. Nas desalinhadas, o token que cruza
  a fronteira é contado inteiro e infla a CE da Pythia, o que favorece "latente".
- Para refazer (R5): pré-registrar como principal a probabilidade linear do bloco (E[p], sem piso) com limiares próprios.
  Usar só as posições alinhadas em k = 1, exigir convergência (CE de validação estável nas últimas janelas) e escrever o
  veredito negativo como "não lido linearmente de h".
