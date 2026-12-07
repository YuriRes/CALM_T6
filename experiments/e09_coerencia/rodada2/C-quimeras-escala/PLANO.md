# C-quimeras-escala — a razão de dependência entre posições se mantém em M, L e XL?

*Rodada 2 do laço · ramo C (cabeça geradora) · nível N2 · registrado em 06/12/2026, antes de qualquer execução.*

## Pergunta
O déficit de dependência entre as 4 posições do bloco (r1_C, CALM-M: razão de excesso de MI por pares 0,314
[0,254; 0,381]) é do objetivo/cabeça, e não some com a escala do backbone?

## Desenho (copiado de rodada1/C-quimeras-pmi, com as correções pedidas)
* Posições: `posicoes_wikitext(por_doc=8)` (as 5 do r1 são um subconjunto), só as que têm referência
  (classe = último token antes do bloco com ≥ 2000 ocorrências no WikiText-103 treino) → ~360 posições
  (≥ 300 exigidas). As MESMAS posições e prompts nas três escalas.
* Teacher forcing, N = 2000 amostras da cabeça oficial por posição (ruído semeado como no r1_C, semente 0),
  argmax do decoder, fp32.
* Medidas (`medidas.py`): excesso de MI por pares e excesso de TC sobre o controle de colunas permutadas
  (Miller-Madow), em N = 2000 e nas 500 primeiras amostras. A permutação usa a mesma semente por posição nas três
  escalas (controle pareado).
* **Referência pareada em N** (corrige a ressalva do r1): `referencia.py` (Linux, CPU, antes da GPU) calcula o
  excesso da referência em amostras de N = 2000 E de N = 500 blocos reais (3 sorteios cada). Razão N2000 usa a ref.
  N2000; razão N500 usa a ref. N500.
* Controle discreto: GPT-2 (124M) nas suas posições (tokenizador GPT-2, mesmo desenho do controle de validação da
  rodada 1, por_doc = 3, contexto 128), 2000 continuações de 4 tokens, mesma medida contra a referência GPT-2 em
  mesmo N. (Roda junto, na GPU da Spark, ~1 min, em vez de CPU no Linux: a CPU do Linux está saturada por outros
  processos e o GPT-2 em ~150 posições levaria horas lá.)

## Previsão (registrada antes)
Razão de excesso de MI < 0,5 nas três escalas, com XL − M < 0,15. Alternativa "escala resolve": XL ≥ 0,6, ou
XL − M ≥ 0,2 com IC95% excluindo 0. A TC é relatada junto e segue a mesma direção.

## Métrica principal
Razão Σ excesso_MI(CALM) / Σ excesso_MI(ref) por escala, N = 2000, IC95% bootstrap sobre posições (10.000);
IC por documento como secundário. Diferenças XL − M e L − M pareadas nas mesmas posições (mesmo denominador).

## Guardas
Referência pareada em N; ≥ 300 posições por escala; TC e MI relatadas juntas; conclusão igual em N = 500.

## Critério de promoção
* < 0,5 nas três escalas → reforça a leitura "objetivo/cabeça" e o pedido de N3; a interpretação (cabeça ×
  decoder) segue o veredito do B-ruido-z-mi.
* XL − M ≥ 0,2 com IC excluindo 0 → abre hipótese no ramo E.
* Outro resultado → inconclusivo.

## Custo
~6–8 min de GPU na Spark (M ~1,5 min, L ~2 min, XL ~2,5 min, GPT-2 ~1 min). Depende de B-ruido-z-mi (roda depois
dele; a leitura cabeça × decoder vem do N0).
