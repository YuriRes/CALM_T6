# r2 B-posicao-the-escala — plano (registrado antes de rodar, 06/12/2026)

**Pergunta.** O viés de " the" na 4ª posição do bloco (P = 0,285 no CALM-M, T=1/2 N=2000, r1_B-thethe) é do
modelo e cai com a escala (como o "the the" cai ~5× de M para XL)? O texto humano, na mesma grade de 4 tokens,
é quase uniforme entre as posições?

**Ramo:** B (autoencoder/fronteira de bloco), com ligação ao A (fase da grade). **Nível:** N0 (CPU, sem GPU).

**Hipótese.** O viés vem de limitação de porte do modelo (cabeça/backbone), não do treino na grade: cai com a escala.
O humano é quase uniforme.

**Previsão numérica (registrada antes).**
- Humano (mesmos documentos do E8, mesma grade): max/min de P(" the" | posição) entre as 4 posições ≤ 1,3,
  com valores na faixa 0,07–0,11 (a faixa é a das posições 1–3 do CALM-M; não sei a frequência humana de antemão).
- Razão R = P(pos4) / média(P(pos1..3)): R_XL ≤ 0,6 × R_M.
- P(" the" | pos4) no XL ≤ 0,15.

**Métrica principal.** P(" the" | posição) por escala com IC de Wilson; R com IC95% por bootstrap sobre textos
(gerações); razão R_XL/R_M com bootstrap independente por escala.

**Dados / controle.** Gerações do E8 (M: `CALM_T6/results/e08_n_extremo/geracao_m.json`; L e XL:
`_spark/calm-fila/e8_{l,xl}_fp32.json`), regra principal T=1/2 N=2000 (a mesma nas três escalas e a do 0,285),
40 gerações × 16 blocos = 640 blocos por escala. Texto retokenizado com o tokenizer do CALM (sem tokens especiais);
grade a partir do início da continuação (o prompt do E8 tem comprimento múltiplo de 4). Humano: os 3 documentos do
WikiText-103 teste usados no E8 (cru, como o prompt do E8), tokenizados inteiros com o MESMO tokenizer; a grade é a
posição a partir do início do documento (coincide com a grade da geração, pois o prompt é o começo do documento
cortado em múltiplo de 4); blocos a partir do fim do prompt. Bootstrap humano sobre janelas de 16 blocos.

**Guardas.**
- ≥ 300 blocos por escala (e no humano).
- Mesma retokenização para CALM e humano.
- Efeito da retokenização: nas gerações do r1_B-thethe (CALM-M, T=1/2, N=2000) há os ids verdadeiros; comparo
  P(the|pos) com ids verdadeiros × retokenizados dos mesmos textos. Também o subconjunto do E8 cuja retokenização
  tem exatamente 64 tokens (grade quase certa).
- Auxiliares: outras regras do E8 (T=1, T=1/2 com N=200..20000, T<1 agregado); humano no WikiText-103 teste inteiro
  (cru e detokenizado); humano só na janela de 64 tokens após o prompt (só 48 blocos, relatado sem conclusão).

**Critério de promoção / decisão.** Se R cair com a escala (R_XL ≤ 0,6 R_M com IC da razão abaixo de 1): o "the the"
é limitação de porte e a higiene B-thethe fica opcional. Se não cair (IC da razão contém 1 ou R_XL ≥ R_M): abre a
hipótese de viés de treino na posição da grade (ligada ao A-fase-grade).

**Custo.** 0 GPU; ~1 min de CPU no Linux.
