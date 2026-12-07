# r2 D-penalidade-latente — plano (registrado antes de rodar, 06/12/2026)

**Pergunta.** Penalizar no espaço latente os candidatos parecidos com blocos já gerados corta a autocópia (os loops
do r1 E-escala-local-global são autocópia da própria continuação) sem a perda de fluência do filtro discreto (D-filtro:
ppl 1,47×)? E isso mexe na coerência julgada?

**Ramo:** D (amostrador). **Nível:** N1 (CALM-M, ~5–6 min de GPU).

**Hipótese.** Repesar os N candidatos por w_i = exp(−λ · max_t cos(ẑ_i, μ_t)), onde μ_t é a média do encoder de cada
bloco já gerado na continuação, desfavorece de forma suave os blocos repetidos/quase repetidos e corta a autocópia
mantendo a regra de votação (sem esvaziar o lote como o filtro).

**Definição (fixada antes da execução).**
- Regra repesada (T = 1/2): bloco b escolhido com peso de par Σ_{i<j∈b} w_i w_j = (W_b² − Q_b)/2 entre os blocos com
  c_b ≥ 2; fallback ∝ W_b = Σ_{i∈b} w_i. Com λ = 0 é exatamente a regra oficial (conferido no teste rápido: probabilidade
  do bloco escolhido idêntica nos dois cálculos).
- ẑ_i = μ_enc(dec(z_i)) (o candidato re-projetado no manifold do autoencoder). **Desvio do texto da carteira**
  ("cos(z, z anteriores)" com a amostra crua): o teste rápido de código mostrou cos(z_i cru, μ_t) ≈ 0,06 em média
  (p90 0,17) inclusive para as amostras do bloco escolhido, porque as amostras ficam a ~3,4σ (r1_F). Com λ ≤ 1 o peso
  médio ficaria em 0,94–0,97 e a penalidade crua seria um no-op quase certo. A versão crua continua disponível
  (`--espaco z_bruto`) e o cos cru é registrado em todos os passos como diagnóstico.
- O prompt não entra na penalidade (os loops são autocópia da continuação).

**Previsão numérica (registrada).** pen_1: repetição de 4-gramas −≥ 50% contra o oficial, com ppl GPT-2 ≤ 1,3×;
pen_0.5: redução menor (entre 20% e 50%). Coerência: preferência < 60% esperada (loop é sintoma, como no D-filtro).
filtro (128 tokens): repetição ≈ 0 e ppl > 1,3× (réplica do r1).

**Métrica principal.** Preferência na escolha forçada pareada às cegas contra o oficial (julgada no workflow seguinte;
pares em `pares_juiz.pen_1_vs_oficial`, `pen_0.5_vs_oficial`, `filtro_vs_oficial`, 32 cada). Por ora: repetição de
4-gramas (diferença pareada e redução relativa) e razão de ppl GPT-2 (geométrica e pareada, com IC por bootstrap de prompts).

**Guardas.** ppl GPT-2 ≤ 1,3× (a guarda que o D-filtro violou); fallback total não sobe mais de 10 p.p. contra o oficial;
diversidade de blocos por geração relatada; diagnósticos de cos (média, p90, fração de candidatos com cos > 0,9, cos do
bloco escolhido) e massa deslocada (probabilidade do bloco escolhido com e sem peso).

**Controle pareado.** Os mesmos 16 prompts do G-ancora-pythia (`prompts16.json`), sementes 0 e 1, 160 tokens (desvio registrado, igual ao D-centroide-medoide: 96 palavras para o juiz), N = 2000 e a mesma ordem de
consumo do RNG do D-centroide-medoide. Braços: `oficial` (mesmo código, prompts e sementes do oficial do
D-centroide-medoide — deve sair igual, o que serve de checagem de determinismo), `pen_0.5`, `pen_1` e `filtro`
(D-filtro da rodada 1, condição (a)+(b), refeito com 160 tokens, como referência).

**Critério de promoção (N2).** Preferência ≥ 60% com IC de Wilson excluindo 50% e guardas cumpridas (ppl ≤ 1,3×;
fallback sem subir > 10 p.p.; diversidade relatada).

**Custo.** ~5–6 min de GPU (4 braços × 2 sementes × 40 passos × 32 000 decodificações + codificação dos blocos
distintos; GPT-2).

**Dependências.** Nenhuma. Alimenta os pares do G-ancora-pythia.
- [orquestrador 00:22] correção pós-falha: .float() antes de quantile/mean no diagnóstico maxcos (bf16 sob autocast); lógica inalterada; reenfileirado como r2_D-penalidade-latente_v2.
