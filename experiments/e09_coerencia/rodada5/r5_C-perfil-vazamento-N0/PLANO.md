# r5_C-perfil-vazamento-N0 — perfil do vazamento: entropia do bloco, Brier cego ao vazamento e identidade de colisão

*Rodada 5 · ramo C (sub-hipótese G) · nível N0 (CPU do Linux, só JSONs da R3/R4) · registrado em 07/12/2026 ANTES de rodar.
Fusão de r5_C-vazamento-x-entropia, r5_G-brier-cego-ao-vazamento e r5_C-autoconsistencia-colisao. Escolhas do implementador
marcadas "(impl.)".*

## Pergunta
Três análises de CPU sobre o vazamento reverso da R4 (−20,4 nats/bloco, XL contra Pythia-410m sob Pythia-1b):
(i) o vazamento cresce com a entropia do bloco (PONTE), é plano (PISO) ou é maior nas posições de baixa entropia (MODO ERRADO)?
(ii) colisão c4 e Brier enxergam o vazamento? (iii) o CALM é autoconsistente (E[p(verdadeiro)] = E[Σp²])?

## Fontes (todas já existentes; nenhuma GPU)
- `fila3050/saidas/r4_C-vazamento-reverso.json` → `por_posicao` (500 posições; 300 abertas): medianas por posição do log p
  reverso sob Pythia-1b de 64 amostras de cada gerador (`med_xl`, `med_m`, `med_pythia410m`, `med_gpt2medium`, `med_verdadeiro`),
  contagens OOV por gerador.
- `_spark/calm-fila/r3_E-escala-cabeca-XL.json` (c4 e acc_bloco do XL, N = 2000, 1959 posições ⊃ as 500) e
  `_spark/calm-fila/r3_C-calibracao-orcamento-M.json` (idem para o M), unidos por (doc, j).
- `_spark/calm-fila/r4_E-cobertura-escala-holdout.json` (M, L, XL; N = 2000; 610 posições holdout) e
  `fila3050/saidas/r4_E-cobertura-escala-holdout_lm.json` (Pythia-410m, GPT-2-medium; n = 128 amostras, `n_validas`).

## Definições (impl.)
- **Vazamento** por posição (nats/bloco, positivo = pior): `vaz_XL = med_pythia410m − med_xl`; réplica `vaz_M = med_pythia410m − med_m`.
- **Entropia do bloco** (proxy): `H = −med_gpt2medium` (entropia cruzada das amostras do GPT-2-medium sob Pythia-1b). As amostras que
  medem H (GPT-2m) e as do baseline do vazamento (Pythia-410m) são distintas, como pedido.
- **Brier-4 por posição** (estimador U): `2·acc_bloco − c4`.
- **R** (identidade de colisão) = Σ acc_bloco / Σ c4 (razão de somas nas posições comuns); **R_marg** = Σ Π_k acc_tok_k / Σ c4_embaralhado
  (produto das marginais, via permutação por coluna já salva).

## Previsões (transcritas do seletor)
(i) **PONTE** se ρ_Spearman(H, vaz_XL) ≥ +0,30 com IC>0 **e** vazamento médio no quintil de menor H ≤ 5 nats.
**PISO** se |ρ| < 0,15 **e** quintil baixo ≥ 15 nats. **MODO ERRADO** se ρ ≤ −0,15. Fora disso: intermediário.
(ii) |ρ(c4_XL, vaz_XL)| < 0,30 **e** DP de vaz_XL condicional a c4_XL = 0 ≥ 0,8 × DP global.
(iii) R_XL ≤ 0,5; R_Pythia em [0,7; 1,4]; R_XL/R_Pythia ≤ 0,6 com IC excluindo 1; R_XL/R_M > 1.

## Métricas e conjuntos
- (i) Spearman H × vaz_XL nas posições abertas com as três medianas finitas (esperado 298), bootstrap por documento B = 5000
  (semente 0). Quintis de H por posto. Réplica com vaz_M.
- (ii) Principal (impl.): as 500 posições (os três estratos de c4 do XL, como sorteados), porque nas abertas c4 é ~0 por construção;
  secundária: só as abertas. Também ρ(Brier-4_XL, vaz_XL). DP condicional em c4_XL = 0 contra DP global (mesmo conjunto).
- (iii) 610 posições holdout com `n_validas` da Pythia ≥ 2 (mesmas posições para todos os modelos). O XL é **subamostrado para 128
  amostras**: em cada réplica, acertos ~ Hipergeométrica(K = round(acc·2000), 2000, 128); para c4 uso o estimador U do N = 2000, que é
  não viesado sob subamostragem sem reposição (só a variância muda; impl., declarado). Estratos: tercis de posto do c4 do
  **GPT-2-medium** (empates desfeitos por sorteio fixo, semente 0) — nunca do próprio modelo. R por estrato e global; R_marg idem.
  Bootstrap por documento B = 5000.

## Controles e guardas
- **Placebo (metades A × B das 64 amostras da Pythia)**: o JSON da R4 guarda só a mediana por posição, não o log p por amostra, então
  o placebo registrado **não é calculável agora**. O script aceita `--nativo <JSON do r5_G-pontuador-nativo>`, que regrava o log p
  Pythia-1b por amostra da Pythia-410m; com ele, placebo = ρ(H, med_A − med_B) com |ρ| < 0,1 exigido. Sem esse JSON, (i) sai com a
  guarda "placebo pendente" e não pode promover.
- Réplica no M (mesmas posições).
- Guarda OOV: ρ parcial (H, vaz_XL | fração OOV do XL) por resíduos de posto, e o subconjunto com fração OOV do XL ≤ mediana.
- Em (iii): mesma subamostragem para todos, nenhum estrato definido por desfecho do modelo avaliado.

## Critério de promoção (diagnóstico)
(i) só PONTE com IC>0 **e** placebo |ρ| < 0,1 dá prioridade à família geométrica adiada (convexidade, borrão, latente discreto) na R6.
(ii) se |ρ| < 0,3, registra-se "Brier/acc_bloco não julgam N3". (iii) frase de slide se R_XL/R_Pythia tiver IC excluindo 1.

## Custo
0 GPU; ~1–3 min de CPU (bootstrap de Spearman 5000 × 3).
