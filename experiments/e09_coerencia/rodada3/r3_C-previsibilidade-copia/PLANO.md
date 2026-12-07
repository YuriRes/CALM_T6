# r3_C-previsibilidade-copia — plano (registrado antes de rodar, 07/12/2026)

**Pergunta.** A concentração da cabeça do CALM-M no passo 16 (r2_E-cascata-controle, log colisão) é função contínua da
previsibilidade do contexto (logp do GPT-2 nos blocos 13–16), dentro de cada tipo de contexto, e a cópia é só o caso
extremo? (R3-EMP-03, lacuna 8.)

**Ramo:** C. **Nível:** N0 (CPU, GPT-2-small sobre os 90 contextos já salvos; 0 GPU).

**Hipótese.** Concentração = f(previsibilidade), não efeito do tipo de contexto.

**Previsão numérica (registrada).** ρ de Spearman parcial (previsibilidade GPT-2 × log colisão no passo 16, controlando tipo
de contexto e cópia de 4-gramas) ≥ 0,5, com IC bootstrap por prompt excluindo 0,3; ρ ≥ 0,4 nos contextos sem nenhum
4-grama repetido. Falsifica se ρ_parcial < 0,2.

**Dados.** `_spark/calm-fila/r2_E-cascata-controle.json`: 90 contextos (humano, humano_rep2, humano_loop: 10 cada; calm_t1_semloop,
pythia_t05, calm_t05: 20 cada) × 16 passos, colisão com N=2000 e o mesmo ruído. Prompt reconstruído como no r2 (documentos
0,3,6,… do WikiText-103 teste, 128 primeiros tokens do CALM), conferido contra o campo `documento`.

**Métricas.**
- Previsibilidade(t) = média do logp GPT-2 (nat/token do CALM, surpresa GPT-2 distribuída por sobreposição de caracteres) nos
  tokens dos blocos t−3..t do contexto, condicionado a prompt + contexto anterior. Passo 16 → blocos 13–16 (registrado).
  Sensibilidade: blocos 12–15 (só informação anterior ao bloco previsto).
- y = log(max(colisão, piso)), piso = 1/(N(N−1)).
- ρ parcial: ranks de x e y, resíduos de regressão linear em dummies de tipo + rank da cópia (repeticao_4gramas do contexto
  inteiro e dos blocos 13–16 com o prompt), correlação dos resíduos. IC: bootstrap por prompt (10 clusters; reamostra prompts
  inteiros, 5000 réplicas). ρ por tipo (Spearman simples, n=10/20) e agregado.
- Nulo: permutação da previsibilidade dentro de cada tipo (5000), p-valor e distribuição de ρ_parcial.
- Repetição nos passos 2 e 8 (blocos 1–2 e 5–8).
- Subconjunto sem nenhum 4-grama repetido (contexto + prompt nos blocos medidos).

**Guardas.** Fração no piso de colisão por tipo relatada; ρ parcial também excluindo pontos no piso; se humano_loop dominar,
relato sem ele.

**Critério.** Diagnóstico. Se confirmado, unifica E-cascata e C-excesso-loop no relatório. O N1 E-cascata-T só vai para a R4
se ρ ficar em [0,2; 0,5).

**Custo.** 0 GPU; ~2 min de CPU.
