# r4_B-intrabloco — plano (registrado ANTES de rodar, 07/12/2026, rodada 4)

**Ramo:** B. **Nível:** (a) N1 na RTX 3050, com GPT-2 124M em fp16 (≤ 1 GB de VRAM); (b) N0 na CPU, só JSONs já
existentes. Fecha a lacuna 3 da R3 e alimenta a condição do N3-a.

## (a) r4_B-AR-marginal-mesmo-estimador

**Pergunta.** Medido com o MESMO estimador e o MESMO N dos dois lados, o logp marginal do token k dentro do bloco cai
mais rápido com k no CALM do que num LM autorregressivo marginalizado?

**Por que mudou.** A parte (3) do B-grade foi invalidada porque comparava o RB marginal do CALM com o logp condicional
do GPT-2.

**Restrição de implementação, declarada antes.** O RB do CALM, (1/N) Σ softmax(decoder(z_i))[k, t_k], não tem
equivalente exato para o GPT-2 na grade de tokens Llama: o GPT-2 não dá probabilidade a um token Llama. O estimador
comum aos dois lados é então o de **frequência com piso**: p̂_k = #{amostras com token k = t_k} / n, com piso
1/(2·2000). Esse estimador já existe para o CALM, nas mesmas 2000 amostras do RB (`logp_freq_por_token` em
r2_G-busca-x-modelo-v2_{m,l,xl}.json).

**Como estimo o GPT-2 na grade Llama:**
- Tomo N = 2000 continuações a T = 1 puro, de 6 tokens GPT-2 cada, a partir do texto do prefixo. O GPT-2 roda com
  prefixo compartilhado (`gpt2_prefixo.py`), validado contra o forward HF em fp32 (|Δ log p| máx 4e-4).
- Retokenizo com o Llama-3 (`amostrador_lm.retokenizar`, cópia da R3) e conto, por posição k, o acerto do token
  verdadeiro.
- O denominador é o número de amostras válidas (n_v). O piso é 1/(2·2000), igual ao do CALM.

**Dados:**
- Os mesmos 32 prompts e textos humanos do B-grade e do G-busca-v2: 128 tokens de prompt e 64 de continuação.
  Para caber no tempo da 3050, uso os blocos pares (b = 0, 2, …, 14), ou seja, 8 por texto e 256 posições.
  Com o teste rápido, o custo do GPT-2 ficou em ~1 s por posição e semente com N = 2000.
- Lados comparados: CALM M, L e XL (humano, semente S1) contra GPT-2 com a semente A (gerador 4242) e a semente B (gerador
  4343).
- Uma posição só entra se for **consistente**: a retokenização do texto verdadeiro (cauda + 8 tokens Llama seguintes)
  tem de reproduzir o bloco verdadeiro, e n_v ≥ 1000.

**Métrica principal:**
- Para cada texto p e cada k = 1..4, calculo ℓ_X(k) = média nos blocos consistentes de log p̂_k.
- Déficit relativo do CALM: Δ_k = [ℓ_G(k) − ℓ_G(1)] − [ℓ_C(k) − ℓ_C(1)], para k = 2, 3, 4. Positivo quer dizer que o CALM
  perde mais logp ao andar dentro do bloco do que o GPT-2 marginal.
- Também reporto a diferença de inclinação, incl_G − incl_C, com a inclinação por MQO em k = 1..4.
- IC por bootstrap de textos: 32 textos, 5000 réplicas.

**Previsão registrada:**
- Δ_k > 0, crescente de k = 2 a k = 4 (Δ_2 < Δ_3 < Δ_4 nas estimativas pontuais).
- IC de Δ_4 excluindo 0, com Δ_4 ≥ 0,2 nat, no CALM-M.
- Reporto L e XL também. A previsão para XL e L é a mesma, com magnitude menor.

**Controles:**
1. **Nulo entre sementes:** Δ_k calculado com GPT-2 A no lugar de G e GPT-2 B no lugar de C. O IC deve conter 0.
   Também calculo o nulo do lado do CALM: humano S1 contra humano S2 (`logp_freq_por_token` do humano_S2).
2. **Teste de código (reprodução do −0,99 da validação da R3):**
   - Uso o estimador RB marginal por MC do GPT-2 na grade do próprio GPT-2, com a mesma lógica de
     `rodada3/r3_B-grade-ids-verdadeiros/_saida_teste/ctrl_marg_gpt2.py`.
   - Calculo a inclinação de (log p_marg − log p_cond) em k = 1..4, nos 16 blocos × 32 textos, com S = 500 e S = 200.
     O S usado pela validação não foi registrado.
   - Reproduz se a estimativa cair dentro de [−1,10; −0,88] em algum S. Reporto os dois.
   - Se não reproduzir, o item (a) é INVÁLIDO.
3. **Guardas:**
   - mesmos textos e grade do B-grade;
   - fração no piso por k e por lado;
   - fração de posições consistentes e n_v mediano.

**Critério:**
- (a) é a condição do N3-a: déficit crescente com IC excluindo 0, nulo entre sementes com IC contendo 0 e teste de
  código reproduzido.
- Se Δ_4 ≈ 0 com IC contendo 0, a cabeça AR sai do N3-a de vez.

**Custo estimado:** 3050, ~10–12 min (256 posições × 2 sementes × 2000 amostras + teste de código), com pico de 1,4 GB
de VRAM. O custo de 2 min da carteira é otimista.

## (b) r4_B-perfil-intrabloco (N0)

**Pergunta.** O CALM achata a nitidez entre as posições do bloco? A colisão marginal c_k da posição 1 em relação à da
posição 4 é menor que num LM?

**Dados, todos já salvos:**
- CALM-M: `_spark/calm-fila/r3_C-calibracao-orcamento-M.json`. CALM-XL: `r3_E-escala-cabeca-XL.json`. São 1959
  posições, N = 2000, c_k pelo estimador U.
- GPT-2 e Pythia-410m: `fila3050/saidas/r3_E-escala-cabeca-XL_lm.json`. São as mesmas posições na grade Llama, N = 64
  amostras retokenizadas, com c_k pelo estimador U entre as válidas.

**Métrica:**
- Perfil P_X = Σ_pos c_1 / Σ_pos c_4 (razão de somas), nas posições comuns com n_validas do LM ≥ 2.
- Razão de perfis ρ_X,LM = P_CALM / P_LM.
- IC por bootstrap de documentos: 62 documentos, 5000 réplicas.
- Como robustez, também calculo a mediana por posição de log(c_1/c_4) nas posições com c_4 > 0 dos dois lados.

**Previsão registrada:**
- ρ ≤ 0,6 com IC excluindo 1, para M e XL, contra GPT-2 e contra Pythia.
- Σc_1 do M < Σc_1 do GPT-2.
- Razão de perfis XL/M em [0,9; 1,3].

**Guarda:** o resultado tem de se manter no subconjunto com n_validas ≥ 56. Reporto também o número de posições.

**Critério:** ρ ≤ 0,6 com IC excluindo 1, mantido com n_validas ≥ 56, torna (b) candidato de mecanismo ("privilegiar o
1º token") para a R5.

**Custo:** 0 GPU, segundos de CPU.

## Adendo do revisor G3 (R4, 07/12, depois do N0 (b) e antes de qualquer execução de (a))
- **(a) REPROVADO para a fila.** Os dois lados usam estimadores MARGINAIS por posição: no CALM, a fração de amostras com
  argmax = t_k; no GPT-2, acertos_k/n_v em amostras conjuntas. Por isso Δ_k é função só das marginais por posição e não
  enxerga dependência: um modelo com a conjunta perfeita e outro que só multiplica as mesmas marginais dão o mesmo Δ_k.
  Dessa forma o critério "Δ_4 ≈ 0 → a cabeça AR sai do N3-a" levaria a uma conclusão inválida. Além disso, (b) e os números
  da R3 (−0,60 contra −0,99) já mostram o CALM com perfil MAIS plano que o LM, o que antecipa Δ < 0.
- **Desenho válido (R5):** comparar a frequência condicional ao prefixo verdadeiro, p̂(t_k | t_<k) = #(t_1..t_k)/#(t_1..t_{k-1}),
  com as mesmas N = 2000 e o mesmo piso nos dois lados. Isso exige salvar os blocos decodificados por amostra do CALM-M (Spark,
  poucos minutos) e salvar no rodar.py as contagens de prefixo do GPT-2. Também é preciso registrar uma regra para prefixos
  raros (#(t_<k) pequeno).
- (b) foi conferido: os números do JSON batem com o relatório.
