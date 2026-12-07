# r1 B-thethe-fase-decoder — plano (registrado antes de rodar, 06/12/2026)

**Pergunta.** Onde nasce o "the the": dentro do bloco (decoder z→tokens) ou na emenda entre blocos?
Junta B-thethe-intrabloco + B-emenda-fronteira + D-emenda-the-the.

**Ramo:** B (autoencoder/decodificação). **Nível:** N0 (CPU, retokenização) + N1 (CALM-M, ~5 min de GPU).

**Hipótese.** Uma análise N0 anterior (retokenização do E8) contou duplicações adjacentes por posição i%4 do 2º token:
M [66,25,21,115], L [46,13,12,116], XL [33,9,21,46] — 42–62% entre o 3º e o 4º token do MESMO bloco, só 25–30% na
fronteira (o que H-emenda previa). Hipótese: o z escolhido fica entre duas leituras ("X the" / "the Y") e o decoder,
que decodifica cada posição de forma independente, escreve "the" nas duas. O defeito seria da decodificação z→tokens.

**Previsão.**
- N0: nos textos humanos retokenizados a distribuição por posição é ~uniforme (≈25% cada); o subconjunto de gerações
  cuja retokenização tem exatamente 64 tokens (alinhamento provável) concentra MAIS em i%4=3 que o subconjunto
  desalinhado; deslocar a grade em +1/+2/+3 move a posição dominante junto (checagem mecânica).
- N1 (ids reais por bloco, M, T=1/2, N=2000): **≥45%** das duplicações em 3→4 (i%4 = 3); nos blocos escolhidos com
  duplicação 3→4, margem p1−p2 do decoder na posição 4 **<0,2 em ≥70%** dos casos (vs **≤30%** nos demais blocos);
  proibir que a posição 4 repita o token 3 (usar o 2º logit) corta "the the" em **≥70%** e muda a ppl dos tokens
  novos em **≤10%**. Se, com ids reais, as duplicações caírem na fronteira (i%4 = 0), H-emenda volta a valer e a
  proibição relevante é a do 1º token do bloco seguinte (a condição `restrito_todas` cobre as duas).

**Métrica principal.** Fração das duplicações adjacentes por posição no bloco (ids reais, condição oficial) e
"the the"/100 palavras antes e depois da restrição (diferença pareada restrito − oficial).

**Guardas.** ppl GPT-2 dos tokens novos muda ≤10%; o juiz cego não piora (`pares_juiz.restrito_pos4_vs_oficial`);
repetição de 4-gramas.

**Controle pareado.** N0: grade deslocada, subconjunto alinhado × desalinhado, texto humano (WikiText-103 teste
inteiro, cru e detokenizado). N1: mesmos 4 prompts (3 WikiText do E8 + 1º livre) × sementes 0/1 × 4 continuações,
M, oficial T=1/2 N=2000; mesmas amostras da cabeça no 1º passo (mesma semente). Só muda a regra de decodificação:
`oficial` (argmax), `restrito_pos4` (posição 4 não pode repetir a 3: usa o 2º logit) e `restrito_todas`
(nenhuma posição repete a anterior, inclusive a 1ª do bloco em relação ao último token do contexto). A regra é
aplicada aos N candidatos antes da votação.

**Critério de promoção (N2, M/L/XL).** Diferença pareada em "the the"/100 palavras (restrito_pos4 − oficial) com IC95%
bootstrap sobre gerações que exclui 0 E proporção de duplicações em 3→4 (ids reais) com IC binomial (Wilson) acima
de 25%. Guardas: ppl muda ≤10% e a preferência do juiz tem IC que contém 0 ou é positiva.

**Custo.** N0: CPU, segundos. N1: ~5 min (carregar 30 s; 3 condições × 8 lotes × ~6 s com top-2 do decoder; GPT-2).

**Arquivos.** `n0_fase.py` → `n0_fase.json` (nesta pasta); `rodar.py` → `$SAIDA/r1_B-thethe-fase-decoder.json`.
