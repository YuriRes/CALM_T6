# C-excesso-loop — a cabeça se concentra a mais no passo em que o loop começa?

*Rodada 2 do laço · ramo C (cabeça geradora) · nível N0 (JSONs existentes) · registrado em 06/12/2026, antes de qualquer execução.*

## Pergunta
No passo em que um loop começa, a concentração dos votos da cabeça (fração do bloco mais votado entre as N
amostras) é maior do que a de gerações irmãs no mesmo passo, que não entram em loop? (Exploratório da rodada 1:
excesso do loop sobre o controle d = 0,86 [0,37; 1,39] no E03/E05.)

## Dados (nenhum usado no C-confianca da rodada 1)
Gerações da rodada 1 que gravam, por passo, `fracao_bloco_mais_votado` e os ids da continuação:
r1_A-prompt-limpo (cru, limpo, limpo_bos), r1_B-reprojecao-ciclo (oficial200, oficial2000), r1_B-thethe
(oficial), r1_D-densidade (oficial2000, oficial20000), r1_D-filtro (oficial), r1_E-contexto-longo (c0, c256,
c1024, c1024_bos, c0_n200, c1024_n200). Só condições com a regra de escolha OFICIAL (bloco mais votado); as que
filtram, repesam ou restringem blocos (filtrado, relativo, metade, restrito, kde, filtro) ficam fora. Gerações
idênticas entre arquivos (mesmo prompt e mesmos ids) entram uma vez só. **O E8 L/XL não gravou passos por
geração** (só o resumo e o texto), então não pode entrar; E03/E05 (usados na rodada 1) também não.

## Definição de loop (igual à da rodada 1)
`lacos.py` copiado sem mudança: token "copiado" se o 4-grama que termina nele já apareceu (prompt + continuação);
loop = primeira sequência de ≥ 8 tokens copiados; início = i − 3; passo de entrada e = início // 4. Aqui a
continuação usa os ids gravados (sem re-tokenização); o prompt é re-tokenizado do `prompt_texto`.

## Hipótese e previsão (registradas antes)
A cabeça já se concentra mais do que o normal no passo de entrada, além da concentração do contexto gerado.
**d = log f(entrada) − log f(controle pareado) ≥ 0,4, com IC95% excluindo 0, em dados novos.** Nula: IC contém 0.

## Métrica principal
Por loop com entrada e: d = log f(g, e) − média_c log f(c, e), com c = gerações da mesma (fonte, condição,
prompt) — mesmo prompt, mesmo N, mesma posição relativa e mesmo comprimento de contexto — que NÃO têm loop até o
passo e + 3 (sem loop nos 4 blocos seguintes). Média de d, IC95% por bootstrap sobre loops (10.000); IC por
cluster de prompt relatado junto. Piso 1e-6 no log.

## Guardas e secundários
* definição de loop igual à da rodada 1; nenhum dado da análise exploratória (E03/E05);
* n ≥ 30 loops com controle;
* placebo: o mesmo d dois passos antes da entrada (e − 2) — se também for alto, o efeito é de trajetória e não
  da entrada;
* diferença-em-diferenças com a mediana dos passos anteriores (entrada ≥ 2), como na rodada 1;
* log da maior contagem (escala absoluta) e d por fonte.

## Critério de promoção
Promove (vira sinal de "alarme de loop" e entra como guarda no D-penalidade) se d ≥ 0,4 com IC95% excluindo 0
e n ≥ 30 loops. Se o placebo em e − 2 também passar no critério, registrar que o sinal antecede a entrada
(alarme precoce, não pico na entrada).

## Custo
0 min de GPU, segundos de CPU. Saída: `resultado_n0.json`. Dependências: nenhuma.
