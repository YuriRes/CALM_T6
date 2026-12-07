# r1 B-reprojecao-ciclo — plano (registrado antes de rodar, 06/12/2026)

**Pergunta.** Amostras da cabeça que caem fora da variedade do autoencoder (longe das médias do encoder) geram
blocos-lixo que diluem a votação? Filtrá-las por consistência de ciclo z→tokens→z ajuda?
Junta B-reprojecao-ciclo + C-fora-variedade.

**Ramo:** B (autoencoder). **Nível:** N1 (CALM-M, ~6 min de GPU).

**Hipótese.** O VAE só decodifica de forma coerente perto das médias do encoder (~1,5σ, E01). Com
r = ||(z − mu_enc(dec(z))) / sigma_enc(dec(z))||, descartar amostras com r acima de um limiar ANTES da regra de
temperatura em lote concentra a votação, ao custo de 1 passada extra do encoder.

**Limiar (pré-registrado, calibrado antes de ver gerações).** Percentil 99 de r no posterior verdadeiro:
z = mu + sigma·eps para 4000 blocos humanos (WikiText-103 teste cru, fora dos 3 documentos do E8), dec(z) por argmax.
Calibração refeita no início do `rodar.py` (mesmo caminho numérico da geração: decoder sob autocast bf16, encoder em
fp32) e também calculada localmente (CPU fp32) em `calibracao_local.json` para comparação.

**Previsão.**
- fração de amostras com r > p99 entre **15% e 60%** por passo (mediana); se **<5%**, a hipótese cai;
- com o filtro, N=200: fração do bloco mais votado **≥1,5×** e fallback **−≥15 p.p.**;
- N=2000: "the the"/100 palavras **−≥30%** e juiz cego prefere o filtrado em **≥60%** dos pares.

**Métrica principal.** Fração off-manifold por passo + preferência do juiz cego (filtrado vs oficial N=2000,
`pares_juiz.filtrado2000_vs_oficial2000`). Diagnóstico contrafactual no MESMO lote de amostras de cada passo:
fração top e fallback com e sem o filtro.

**Guardas.** Repetição de 4-gramas e ppl GPT-2 dos tokens novos não pioram além de 10%; tempo por token ≤1,5×.

**Controle pareado.** Mesmo ruído (mesma semente; no 1º passo o lote é idêntico; o contrafactual por passo usa
sempre o mesmo lote) com e sem filtro; oficial N=200 e N=2000 como referências; 5 prompts do E8 × sementes 0/1 ×
4 continuações × 64 tokens; T=1/2. Se o filtro remover todas as amostras de uma linha, usa-se o lote sem filtro
(registrado como `filtro_esgotado`).

**Critério de promoção (N2, M/L/XL).** Diferença pareada de "the the"/100 palavras ou da fração de fallback
(filtrado − oficial, mesmo N) com IC95% que exclui 0 E fração off-manifold ≥5%. Guardas acima.

**Custo.** ~6 min (carregar 30 s; calibração segundos; 40 lotes: 20 com N=2000 × ~6 s, 20 com N=200 × ~1 s; GPT-2).

## Emenda (06/12/2026, depois do teste rápido em CPU e ANTES do N1 na Spark)
O teste rápido (1 prompt, 1 semente, 2 continuações, 16 tokens, N=20/200, CPU fp32) mostrou que **100%** das amostras
da cabeça têm r acima do limiar p99 do posterior (limiar 13,05 ≈ √128 + folga; r mediano por passo 21,8–32,1,
mediana 23,7). Com o limiar absoluto pré-registrado o filtro esgota todas as linhas e cai no lote inteiro, ou seja,
`filtrado` = `oficial` (o próprio resultado "fração off-manifold" já responde à 1ª previsão, muito acima de 60%).
Para que o N1 ainda teste o efeito de **descartar as amostras mais fora da variedade**, acrescento duas condições
com limiar **relativo por passo**: `relativo200` e `relativo2000` mantêm só as amostras com r ≤ mediana de r daquele
passo (metade do lote; a contagem para a regra oficial fica com N/2 amostras). Controle adicional obrigatório para
separar "filtrar por r" de "ter N/2 amostras": a comparação `relativo2000 − oficial2000` é lida junto com
`oficial200 − oficial2000` e o contrafactual no mesmo lote (fração top com/sem o filtro relativo).
As condições originais (limiar absoluto) são mantidas como registradas. Critério de promoção vale para
`relativo` com o mesmo texto; custo +~1 min (total ~7 min).

## Emenda do revisor (06/12/2026, ANTES do N1 na Spark; nenhum dado do N1 visto)
O controle `oficial200 − oficial2000` não separa "filtrar por r" de "ter N/2 = 1000 amostras" (200 ≠ 1000).
Acrescento a condição `metade2000`: mesmo lote de 2000 amostras, mantém as primeiras 1000 (as amostras são i.i.d.,
então é uma metade aleatória) e aplica a regra oficial. A leitura do `relativo2000` passa a ser a diferença pareada
`relativo2000 − metade2000` (mesmo N efetivo, mesma semente), e por passo, no MESMO lote, `fracao_top_com_filtro`
(relativo) × `fracao_top_metade_aleatoria` (diagnóstico gratuito, gravado em todas as condições). Pares para o juiz:
`relativo2000_vs_metade2000`. Custo +~45 s (10 lotes N=2000 a ~4,3 s, medido no E8 da Spark); total estimado ~5 min.
