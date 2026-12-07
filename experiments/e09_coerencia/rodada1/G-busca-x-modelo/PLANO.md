# G-busca-x-modelo — o CALM dá mais probabilidade ao texto humano ou ao degenerado?

*Rodada 1 do laço · ramo G (avaliação) · nível N1 · registrado em 06/12/2026, antes de qualquer execução.*
*Junta G-busca-x-modelo e G-busca-modelo-ES; o energy score é a métrica secundária.*

## Pergunta
Em teacher forcing, o CALM-M dá mais "probabilidade" à continuação humana do que às continuações
degeneradas e à própria geração com N = 20.000? Se sim, o modelo "sabe" o texto bom e o problema é de busca.
Se não, o limite é do modelo.

## Hipótese
A probabilidade de cada continuação candidata c (64 tokens = 16 blocos) é estimada por Monte Carlo com
N = 2000 amostras da cabeça por posição, decodificadas por argmax:

* **estimador principal (fatorado por token):** p̂_tok(k) = fração das N amostras cujo token k do bloco é
  igual ao token k da candidata, com piso 1/(2N), o mesmo da votação do E04. A pseudo-log-verossimilhança por
  token é PLL(c) = média sobre os 64 tokens de log p̂_tok.
* também se registra a frequência do bloco exato (com o mesmo piso);
* **estimador secundário:** energy score S(c|h) = média_i ||z_i − z_c|| − ½·média_{i≠j} ||z_i − z_j||
  (β = 1), com as mesmas amostras z_i e z_c = média do encoder para o bloco da candidata. Menor = melhor;
  usamos −S como pontuação.

## Previsão (numérica, registrada antes)
* Hipótese "modelo" (a esperada): PLL(geração N = 20.000) ≥ PLL(humano) em ≥ 60% dos prompts, e
  PLL(loop) > PLL(humano) em ≥ 50% dos prompts.
* Hipótese "busca": humano vence a geração N = 20.000 em ≥ 80% dos prompts.
* Faixa intermediária: inconclusivo.
* Sanidade: embaralhado ≥ 1 nat/token abaixo do humano; "the the" injetado ≥ 0,5 nat/token abaixo
  (ver "Problemas previstos": com uma única injeção de 2 tokens em 64 isso é improvável na média dos 64
  tokens; registramos também a diferença só no bloco afetado).
* O ES concorda em sinal com a PLL em ≥ 70% dos pares (prompt × variante).

## Métrica principal
Diferença pareada de PLL por token (humano − variante), com IC95% por bootstrap sobre os prompts
(10.000 reamostras); fração de prompts com humano > variante.

## Métricas de guarda
* embaralhado e "the the" ficam abaixo do humano com IC95% que exclui 0 (senão o estimador não discrimina);
* humano(semente S) − humano(semente S') tem IC95% que contém 0 (ruído do estimador);
* fração do bloco mais votado e fallback da geração N = 20.000 (comparar com o E8);
* número de prompts com geração completa (64 tokens sem EOS/pad).

## Controle pareado
20 prompts = 20 documentos do WikiText-103 (teste) (um a cada 3), primeiros 128 tokens do documento
(com BOS; múltiplo de 4). Para cada prompt, 6 continuações de 64 tokens no MESMO contexto:
1. humana (os 64 tokens seguintes do documento);
2. geração T = 1/2, N = 20.000 (regra oficial via `calm_t6.temperatura`, generate() oficial, como no E8,
   semente 0) — o E8 só tem 5 prompts e não guarda tokens, então a geração é refeita aqui com 20 prompts;
3. geração T = 1 (uma amostra, semente 0);
4. humana com os 16 blocos embaralhados (permutação fixa, semente 0);
5. humana com " the the" injetado nas posições 3–4 da continuação (tokens 3 e 4, 1.º bloco);
6. loop: os 2 primeiros blocos humanos (8 tokens) repetidos 8 vezes (variante degenerada citada na previsão).

Todas as candidatas usam o mesmo N e o MESMO ruído da cabeça (números aleatórios comuns: um tensor de
ruído por passo, compartilhado entre prompts e candidatas). Controle de ruído do estimador: o humano com
uma segunda semente de ruído S'. Só CALM-M nesta rodada. Pesos fp32, cálculo em autocast bf16 (como o E8).

## Critério de promoção
Promove para N2 (M/L/XL, ~50 prompts) se a diferença pareada humano − geração N = 20.000 tiver IC95% que
exclui 0, em qualquer sinal (os dois sinais são respostas). Guardas: embaralhado e "the the" abaixo do humano
com IC que exclui 0, e humano(S) − humano(S') com IC que contém 0; senão o resultado é inválido.
Se o humano vencer, D-lookahead e D-densidade-sigma ganham prioridade no N2.

## Custo estimado
~8 min de GPU na Spark (CALM-M): carga ~30 s; geração N = 20.000 para 20 prompts (20 × 16 × 20.000 =
6,4 M decodificações); pontuação 20 × 7 × 16 × 2000 = 4,5 M decodificações. Pelo ritmo do E8
(~28 mil decodificações/s), ~6–7 min.

## Problemas previstos
* "the the" uma vez em 64 tokens dilui o efeito na média por token; a previsão de ≥ 0,5 nat/token pode falhar
  sem que o estimador esteja quebrado. O critério de promoção usa só "IC exclui 0".
* O estimador fatorado ignora a dependência entre posições do bloco (ver C-quimeras-pmi).
* Os textos de todas as candidatas vão para o JSON (para o juiz às cegas); este script não julga coerência.
