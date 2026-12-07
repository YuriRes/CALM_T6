# r4_F-convergencia-brinquedo — plano (registrado ANTES de rodar, 07/12/2026, rodada 4)

**Ramo:** F. **Nível:** etapa 0 é N0 (CPU, só os JSONs da R3). As etapas 1 e 2 são N1 na RTX 3050 (brinquedo, < 1,5 GB
de VRAM por processo). Fecha as lacunas 4 e 5 da R3 e é parte da condição do N3-a.

## Conferência obrigatória (guarda) — definição de `nll_gerador`

Em `rodada3/F-*/brinquedo_r3.py::avaliar`, a definição é
`nll_gerador = mean_i −log p_gerador(b_i | c)`, com b_i as 2000 **amostras do modelo**.
- Isso é a entropia cruzada H(q, p): a média, nas amostras do modelo q, do −log da probabilidade exata do gerador p.
- É uma medida de **PRECISÃO**: pune amostras fora do suporte de p. **Não é cobertura.** Cobertura seria H(p, q), que
  não é calculável com os JSONs salvos.
- Consequência, declarada antes de ajustar retas: `frac_moldes` e `nll_gerador` são duas medidas de precisão, quase
  tautologicamente ligadas. Uma reta "frac_moldes ~ nll_gerador" mede se, para a MESMA log-verossimilhança média sob o
  gerador, o braço concentra mais massa exatamente nos moldes, contra quase-moldes com 1 token de ruído. Ela **não**
  testa "precisão com cobertura igualada".
- Por isso:
  - a etapa 0 é rodada como pedida e rotulada assim;
  - ela é repetida com dois eixos alternativos de contração: `dist_sigma_mediana` (contração em z) e `distintos`
    (diversidade);
  - a cobertura de verdade é medida na etapa 1, onde há amostras: `tv_cobertura_moldes` = TV entre a frequência de cada
    molde entre os acertos e os pesos do gerador; `n_efetivo_moldes` = exp(entropia) dessa frequência. São as métricas
    do `encolhe.py` da validação da R3.

## Etapa 0 — r4_F-precisao-vs-cobertura-brinquedo (N0, CPU)

**Dados:** os braços × 3 sementes × 64 contextos da R3, em `fila3050/saidas/r3_F-objetivo-conjunta_bracos/` e
`r3_F-receita-posto-brinquedo_bracos/`. São 12 braços distintos: o controle `es` aparece duas vezes, uma em cada
diretório.

**Braços ES triviais (ajuste da reta; pré-registro):**
- es (objetivo), es (receita), es_b0.5, alvo_mu, nx32, ruido4, ruido8 e ruido16;
- todos com 2k passos e mudança só de ruído, alvo, nx ou β = 0,5.

**Braços testados (fora do ajuste):** ar, es_b0.25, es_vs, es_lse e passos16k.

**Método:**
- Para cada semente s, ajusto por MQO a reta y = a + b·x nos 8 braços triviais (médias nos 64 contextos).
- Resíduo do braço testado: y − (a + b·x), calculado na semente e depois a média nas 3 sementes.
- IC: bootstrap de contextos (os mesmos índices de contexto para todos os braços e sementes, porque os contextos são
  compartilhados), com refit da reta em cada réplica. São 5000 réplicas.
- Eixos x: (P) `nll_gerador`, o registrado pelo item; (A1) `dist_sigma_mediana`; (A2) `distintos`. Em todos, y é
  `frac_moldes`.
- Também reporto o r de Pearson da reta trivial em cada eixo, e TV e distintos dos braços testados.

**Previsões (do item, registradas):**
- E0-1: resíduo da cabeça AR ≥ +0,05 com IC excluindo 0, no eixo P.
- E0-2: passos16k fica sobre a reta: IC do resíduo contém 0, ou |resíduo| < 0,02.
- E0-3: CV entre contextos de `frac_moldes` do ES ≥ 1,5× o CV do gerador (`referencia_gerador`). A média do CV é
  tomada nas sementes, com IC por bootstrap de contextos.

**Critério:** se o resíduo AR da etapa 0 tiver IC contendo 0 (no eixo P **e** nos eixos A1 e A2), o N3-a perde a última
base.

## Etapa 1 — encolhe.py generalizado (N1, 3050, semente 0)

**Braços:** es, es_b0.25, es_vs e ar. Cada um é retreinado com 2k passos, semente 0, cuda, com o mesmo código da R3; a
reprodução é conferida contra o JSON da R3 (|Δ frac_moldes| < 0,02).

**Medidas:**
- Encolho as amostras em z em torno da média por contexto, z̄ + s·(z − z̄), com s ∈ {1; 0,8; 0,6; 0,4}.
- Em cada s, meço frac_moldes, tv_conjunta, nll_gerador, distintos, **tv_cobertura_moldes** e **n_efetivo_moldes**,
  com 2000 amostras × 64 contextos e o gerador torch semeado em 20000.

**Previsões (registradas):**
- E1-1: encolher NÃO aumenta frac_moldes em nenhum braço (s = 0,8 ≤ s = 1), replicando o es e o ruido4 da R3. Assim o
  ganho dos braços não se reproduz por contração.
- E1-2: o ganho da AR é de precisão sem perda de cobertura: tv_cobertura_moldes(ar) ≤ tv_cobertura_moldes(es) e
  n_efetivo(ar) ≥ n_efetivo(es) em s = 1, com IC de contexto da diferença.
- E1-3: o es_b0.25 ganha precisão às custas de cobertura: tv_cobertura(es_b0.25) > tv_cobertura(es), com IC excluindo 0.

## Etapa 2 — perto da convergência (N1, 3050, semente 0)

**Braços novos:**
- `ar16k`: cabeça AR com 16k passos.
- `es_b0.25_16k`.
- `es_rep8`: ES com 16k passos tirados de um **pool fixo de 2000 lotes**, os mesmos que o controle de 2k vê, gerados
  pelo mesmo `rng(semente)`. O pool é percorrido 8 vezes, com ordem reembaralhada a cada época. Isso separa passos de
  volume de dados: rep8 contra passos16k isola os dados novos, e rep8 contra es-2k isola os passos.

**ES a 16k:** reaproveito o `passos16k` da R3 (mesmo código e dispositivo, sementes 0–2), sem retreinar. Assim o teto de
GPU fica para a AR.

**Avaliação:** a mesma do R3 (`avaliar`), mais a cobertura (etapa 1) em s = 1.

**Métrica principal:**
- Resíduo de frac_moldes do ar16k sobre a reta trivial da semente 0 (eixo P), com bootstrap de contextos.
- Guardas pareadas por contexto contra o passos16k s0:
  - Δ frac_moldes;
  - Δ tv_conjunta;
  - piora relativa do ES de validação, (es_ctrl − es_braço)/|es_ctrl|;
  - Δ distintos;
  - Δ cobertura.

**Previsões (do item, registradas):**
- resíduo AR a 16k ≥ +0,10 com IC > 0;
- TV conjunta do ar16k < TV do passos16k, com IC da diferença < 0;
- ES euclidiano do ar16k no máximo 10% pior que o do passos16k.

Também reporto, sem previsão: es_rep8 contra passos16k e contra es-2k (s0).

**Condição do N3-a:** proposta ao Gustavo, sem implementar. Exige resíduo ≥ +0,10 com IC > 0 a 16k **E** o
r4_B-intrabloco (a) com déficit crescente **E** validação adversarial.

**Teto de custo:**
- A meta é 17 min de GPU. As sementes 1 e 2 de ar16k e es_b0.25_16k NÃO entram na fila: ficam para a R5 ou para CPU.
- O ruido8 a 16k está cortado.
- Tudo roda em paralelo (até 5 processos na 3050). O tempo de parede é dominado pelo ar16k, estimado pelo teste rápido.
- Timeout da fila: 40 min.

## Adendo do revisor G3 (R4, 07/12, antes das etapas 1-2; não altera as previsões registradas)
- Recálculo independente da etapa 0 (médias por semente): no eixo nll, o passos16k tem resíduo +0,034, MAIOR que o da AR
  (+0,027). No eixo de distintos, o passos16k fica em +0,094 contra +0,060 da AR. Só no eixo dist_sigma a AR se destaca
  (+0,066 contra −0,015). Na etapa 2, a leitura decisiva é portanto a **diferença pareada ar16k − passos16k**
  (`etapa2_residuos.<eixo>.ar16k_menos_passos16k`), que o rodar.py já calcula. O resíduo bruto do ar16k ≥ +0,10 só sustenta o N3-a
  se essa diferença também tiver IC > 0, no eixo nll E no dist_sigma.
- A condição do N3-a que depende de "r4_B-intrabloco (a)" fica SEM o componente (a), que foi reprovado por não identificar
  dependência (ver o adendo em B-intrabloco/PLANO.md). Cabe ao orquestrador reformular essa condição.
