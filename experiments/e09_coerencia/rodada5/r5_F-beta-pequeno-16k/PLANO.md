# r5_F-beta-pequeno-16k — plano (registrado ANTES de rodar, 07/12/2026, rodada 5)

**Ramo:** F. **Nível:** N1 (brinquedo, RTX 3050) + duas partes N0 (CPU do Linux). Fusão de: lacuna 2i da R4 (es_b0.25_16k nas
sementes 1–2 + encolhimento), r5_F-paridade-ruido-latente (reclassificado N1: brinquedo novo), r5_F-es-entre-bracos (N0) e
lacuna 6 da R4 (N0). Escolhas do implementador marcadas "(impl.)".

## Pergunta
O ganho do ES com β=0,25 a 16k passos (vencedor não previsto da R4: frac_moldes 0,588 contra 0,530 do β=1, semente 0) é robusto
a sementes, não vem de contração da nuvem, e sobrevive quando o brinquedo usa a razão ruído/latente do CALM real
(noise_size/latente = 0,5 no CALM-M; o brinquedo usa 32/16 = 2)?

## Previsões (registradas)
1. β=0,25 > β=1 (ambos 16k passos, ruído 32) em frac_moldes com IC>0 (bootstrap de 64 contextos) nas 3 sementes, e os moldes
   do β=0,25 não sobem ao encolher (s = 0,8; 0,6; 0,4 ≤ s = 1) em nenhuma semente.
2. Com ruído 8 (razão 0,5), a vantagem Δ8 = moldes(β=0,25) − moldes(β=1) perde < 50% em relação a Δ32 (razão Δ8/Δ32 > 0,5) e
   Δ8 (média das 3 sementes) tem IC>0. Se a razão ≤ 0,5 ou o IC de Δ8 contiver 0, a transferência falha.
   (impl.) Versão estrita também reportada: IC inferior da razão > 0,5.
3. (N0 a) Spearman(perda_es, tv_marginal) ≥ 0,6 entre as cabeças já treinadas, e ρ parcial de Spearman
   (perda_es, tv_conjunta | tv_marginal) com |ρ| ≤ 0,15 e IC contendo 0. perda_es = −es_val (ES β=1 de validação).
4. (N0 b, lacuna 6) Na permutação por coordenada de z, o ΔES por ponto de acc perdido é ≤ 1/5 do da régua marginal "inflar ×1,1".

## Braços (uma mudança por comparação; mesmo AE congelado md5 b52076312d71e9c0b3459a1441fd400c; mesmo código R3/R4)
| braço | β | ruído (noise_size) | passos | sementes | origem |
|---|---|---|---|---|---|
| passos16k | 1 | 32 | 16k | 0–2 | R3 (já existe; mesmos lotes rng(semente)) |
| es_b0.25_16k | 0,25 | 32 | 16k | 0 (reprodução), 1, 2 | R5 parte 1 (s0 da R4 para conferir) |
| passos16k_r8 | 1 | 8 | 16k | 0–2 | R5 parte 2 |
| es_b0.25_16k_r8 | 0,25 | 8 | 16k | 0–2 | R5 partes 1–2 |
Os lotes de treino vêm do mesmo `rng(semente)` em todos os braços (pareamento de dados). Só β ou só noise_size muda por
comparação. Avaliação = `avaliar` da R3 (2000 amostras × 64 contextos, gerador semeado em 20000 + semente) + cobertura e
encolhimento da R4 (`medir_encolhe`, s ∈ {1; 0,8; 0,6; 0,4}).

## Métrica principal
Δ frac_moldes (β=0,25 − β=1) a 16k com ruído 32 e com ruído 8, por semente (IC bootstrap de 64 contextos, 5000 réplicas) e
na média das 3 sementes; razão Δ8/Δ32 com bootstrap conjunto de contextos (mesmos índices em todos os braços e sementes).

## Guardas
- Reprodução do es_b0.25_16k da R4 (semente 0) dentro de ±0,01 em frac_moldes (senão o item é INVÁLIDO para a condição).
- encolhe.py não pode subir moldes (previsão 1).
- nll_gerador do β=0,25 não pior que o do β=1 (média das sementes, ruído 32).
- TV conjunta, TV marginal, distintos, es_val e cobertura dos moldes (tv_cobertura, ruído 8) reportados.

## Partes N0 (CPU, rodadas agora)
- (a) `n0_es_entre_bracos.py`: cabeças distintas da R3 (F-objetivo e F-receita, 3 sementes) e da R4 (ar16k, es_b0.25_16k,
  es_rep8), sem duplicatas (o `es` da receita = `es` do objetivo; os braços 2k da R4 são reproduções da R3). Médias nos 64
  contextos; IC por bootstrap de contextos; nulo por permutação dos rótulos de cabeça dentro do contexto (só a coluna es_val);
  robustez com −frac_moldes e exc_mi_diag no lugar de tv_conjunta, sem as cabeças AR e só R3.
- (b) `n0_lacuna6.py`: fontes = conjunta verdadeira (μ_enc + σ_enc ε de blocos do gerador) e 3 cabeças da R4 (.cabeca.pt);
  braços orig / perm por coordenada / inflar ×1,1 e ×1,2 / ruído 0,3 dp; 1000 amostras × 64 contextos; acc_tok e frac_moldes.

## Critério de promoção
Condição necessária do r5_F-beta-real-pile e do N3-β: (1) passa nas 3 sementes e sobrevive ao encolhimento E (2) não perde
≥ 50% com ruído 8 E guardas (reprodução ±0,01; nll não pior). Sozinho não promove nada a N2 (brinquedo). O veredito vai em
`resultados.veredito` do JSON da parte 2.

## Custo e fila (2 linhas na 3050, < 40 min cada)
Cada treino de 16k leva ~9 min (34 ms/passo medido na R4 com 4–5 processos em paralelo; pico < 0,5 GB por processo).
- Parte 1 (4 jobs em paralelo): ~10–12 min de parede.
- Parte 2 (5 jobs em paralelo): ~11–14 min de parede.
Total ~22–25 min de 3050 (a parte N0 já foi para a CPU). Teste rápido (`--rapido`, 60 passos, 8 contextos): ver seção Resultados.
`3050:r5_F-beta-pequeno-16k_p1|$PY rodada5/r5_F-beta-pequeno-16k/rodar.py --parte 1 --paralelo 4 --dir "$SAIDA/r5_F-beta-pequeno-16k_bracos" --saida "$SAIDA/r5_F-beta-pequeno-16k_p1.json"`
`3050:r5_F-beta-pequeno-16k_p2|$PY rodada5/r5_F-beta-pequeno-16k/rodar.py --parte 2 --paralelo 5 --dir "$SAIDA/r5_F-beta-pequeno-16k_bracos" --saida "$SAIDA/r5_F-beta-pequeno-16k.json"`
(a 2ª linha analisa tudo o que estiver no diretório; é o JSON final.)

## Emenda (antes da execução completa do N0 b; previsões inalteradas)
No teste rápido do `n0_lacuna6.py` (8 contextos, n = 300), inflar ×1,1 quase não muda a acurácia no brinquedo (o decoder
do brinquedo é robusto à inflação: Δacc ≈ 0, às vezes negativo), então a razão contra ×1,1 tem denominador ~0 e fica instável.
A previsão registrada continua sendo contra inflar ×1,1; acrescento réguas extras, reportadas ao lado e rotuladas como
robustez: inflar ×1,3 e ruído isotrópico por coordenada 0,3 e 1,0 dp (estas derrubam a acurácia de forma mensurável).

## Resultados N0 (07/12, CPU; números de resultado_n0_es_entre_bracos.json e resultado_n0_lacuna6.json)
**(a) es_val entre cabeças (P3: FALSIFICADA, em direção inesperada).** 39 cabeças distintas (R3 3 sementes + ar16k, es_b0.25_16k,
es_rep8). Spearman(perda_es, tv_marginal) = 0,807 [0,639; 0,826] (P3a passa). ρ parcial(perda_es, tv_conjunta | tv_marginal) =
−0,414 [−0,475; −0,202], nulo de permutação p = 0,007 (P3b falha: não é ~0, é NEGATIVO: com as marginais fixas, cabeças com ES β=1
pior têm conjunta MELHOR). Robustez: com −frac_moldes −0,435 [−0,455; −0,181]; exc_mi_diag +0,465; sem AR (35) −0,473
[−0,532; −0,059]; só R3 (36) −0,449. Pós-hoc, só cabeças treinadas com ES β=1 puro (22): ρ(es, tv_marg) 0,477 [0,22; 0,67],
parcial −0,307 [−0,49; +0,09] (IC contém 0). Leitura: o sinal negativo vem sobretudo dos braços com outro objetivo (β<1, VS,
LSE, AR), que pioram o ES β=1 e melhoram a conjunta.
**(b) lacuna 6 (P4 passa só formalmente; régua registrada degenerada).** Inflar ×1,1 não derruba acc no brinquedo (Δacc_tok ≈ 0
na conjunta verdadeira e nas 3 cabeças), então sens(inflar) → ∞ e a razão perm/inf10 ≈ 0 (verdadeira −0,001 [−0,004; 0,002]).
Contra réguas de ruído que derrubam acc: perm/ruído 0,3 dp = 0,81 [0,66; 1,01] (acc_tok) e 1,26 [1,06; 1,53] (moldes) na
conjunta verdadeira; 1,03–1,54 (acc_tok) e 2,1–2,5 (moldes) nas cabeças; perm/ruído 1,0 dp = 0,21–0,34. Ou seja: por ponto de
acurácia perdido, destruir a conjunta custa ao ES o mesmo que ruído pequeno e ~1/3–1/5 de ruído grande; "10–20× menos sensível"
depende da régua inflar, que no brinquedo não custa acurácia. Igual para a conjunta verdadeira e para as cabeças.

## Revisão (revisor G4, rodada 5, antes da execução na 3050)
- Acrescentada ao rodar.py a robustez `robustez_contracao_ruido8` (NÃO entra no veredito; previsões inalteradas): β=0,25 (s=1)
  contra o MELHOR encolhimento do β=1 a ruído 8 (max_s moldes), IC por contexto. Motivo: a R3 mostrou ganho ≈ contração
  (r −0,995) e "moldes do β=0,25 não sobem ao encolher" não exclui que um β=1 encolhido alcance o mesmo valor. A ruído 32 o
  controle não é possível sem retreino (o passos16k da R3 não salvou a cabeça). Testado com os JSONs do teste rápido.
- Nota: o critério "não sobe" é estrito (≤ m1 + 1e-12); flutuação mínima no s=0,8 reprova a semente. Ler `dif_0.8_menos_1`
  junto antes de declarar falha por encolhimento.
- Nota N0 (a): o IC do ρ parcial é por bootstrap de CONTEXTOS (39 cabeças fixas); a variabilidade entre cabeças está só no
  nulo de permutação (p = 0,007). A leitura "negativo" depende da mistura de objetivos (com só ES β=1 puro, IC contém 0).
