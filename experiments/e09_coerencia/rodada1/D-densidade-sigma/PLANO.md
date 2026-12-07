# r1 D-densidade-sigma — plano (registrado antes de rodar, 06/12/2026)

**Pergunta.** Uma temperatura por densidade em z (KDE sobre as N amostras, banda = sigma do posterior; sugestão do
autor na issue #2) dá com N=2000 o que a regra oficial só dá com N=20.000?

**Ramo:** D (amostrador). **Nível:** N1 (CALM-M, ~9 min de GPU).

**Hipótese.** A distribuição-alvo da cabeça é uma mistura de gaussianas do posterior. Um KDE sobre as N amostras com
banda = sigma médio do posterior estima o peso dos modos sem exigir blocos idênticos. Reamostrar as N amostras com
peso densidade^(1/T − 1) dá temperatura real (amostras ~ p; peso p^(1/T−1) ⇒ ~ p^(1/T)).

**Implementação.** Por passo e linha: Z (N×128) das amostras da cabeça; banda por dimensão h_d = c·σ̄_d, com σ̄_d =
média de sigma_enc nos 4000 blocos humanos de calibração (WikiText-103 teste, fora dos documentos do E8; calculada no
início do run); log densidade leave-one-out log Σ_{j≠i} exp(−||(z_i − z_j)/h||²/2); peso ∝ exp((1/T − 1)·log dens);
sorteio de uma amostra pelo peso; o bloco é o argmax do decoder nela. c = 1 (principal); ablação c = 0,5 e 2 em 1 prompt.

**Previsão.** KDE N=2000, T=1/2: coerência às cegas **≥ oficial N=20.000** (diferença pareada ≥ −0,2 ponto) a ~10×
menos custo, e "the the"/100 palavras **≤ oficial N=2000**. Cai se ficar pior que o oficial N=2000. Se igualar o
N=20.000 sem coerência, é a 2ª evidência independente de limite do modelo.

**Métrica principal.** Diferença pareada da nota de coerência às cegas (KDE N=2000 − oficial N=20.000; insumos em
`pares_juiz`); diagnósticos: tamanho efetivo da amostra (ESS/N) dos pesos, fração de N do bloco escolhido.

**Guardas.** Tempo por token ≤ 1/3 do N=20.000; repetição de 4-gramas ≤ oficial N=20.000 + 5 p.p.; distinct-2.

**Controle pareado.** Oficial N=2000 e N=20.000 regenerados com as mesmas sementes (0/1) e os mesmos 4 prompts
(3 WikiText do E8 + 1º livre), 4 continuações × 64 tokens; ablação de banda (0,5σ, 2σ) só com o 1º prompt.

**Critério de promoção (N2).** Diferença pareada KDE N=2000 − oficial N=2000 na nota dos juízes ou na fração do bloco
escolhido com IC95% que exclui 0 e sinal favorável, E diferença contra o N=20.000 com IC de limite inferior ≥ −0,2.
Guardas acima.

**Custo.** ~9 min (carregar 30 s; N=20.000: 8 lotes × ~40 s; N=2000: 8 + 8 + 4 lotes × ~5–7 s; GPT-2).
Risco conhecido: em 128 dimensões com banda σ o KDE pode ficar degenerado (ESS ≈ 1, só o vizinho mais próximo conta,
ou ESS ≈ N, T efetiva = 1); o ESS por passo é registrado para diagnosticar isso.

## Emenda (06/12/2026, depois do teste rápido em CPU e ANTES do N1 na Spark)
O teste rápido (1 prompt, 1 semente, 2 continuações, 16 tokens, N=200, CPU) confirmou o risco registrado: com banda
c·σ (c = 0,5, 1, 2) o KDE é degenerado — ESS/N mediano ≈ 0,01 (ESS ≈ 2 de 200), peso máximo ≈ 0,5 e amplitude do
log da densidade de 125–2040 nats: o peso vai quase todo para o par de amostras mais próximas (as amostras da cabeça
estão a ~2σ das médias do encoder; ver B-reprojecao-ciclo, r mediano ≈ 23,7 contra √128 ≈ 11,3 no posterior).
As condições registradas ficam como estão (c = 1 em 4 prompts; c = 0,5 e 2 no 1º prompt). Acrescento uma condição
com banda adaptativa por passo, `kde2000_med` (4 prompts × 2 sementes): h = σ_d · sqrt(mediana(||(z_i − z_j)/σ||²) /
(2·ln N)) (heurística da mediana), para testar a ideia do KDE sem a degeneração. A comparação principal registrada
(kde2000 − oficial20000) não muda; `kde2000_med` entra como comparação secundária com as mesmas métricas e pares.
Custo revisto: ~10 min (no limite do N1).
