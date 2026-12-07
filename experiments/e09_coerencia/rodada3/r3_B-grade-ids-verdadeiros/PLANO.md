# r3_B-grade-ids-verdadeiros — plano (registrado antes de rodar, 07/12/2026)

**Pergunta.** Com ids verdadeiros (sem retokenização) e alinhados à grade de 4: (1) o viés de " the" na pos4 existe em
T=1 e a votação o amplifica? (2) a surpresa excedente do GPT-2 no texto do CALM se concentra dentro do bloco (pos2–4) ou
na fronteira (pos1)? (3) o déficit logp_CALM − logp_GPT2 em texto humano cresce com a posição k no bloco?
Fusão de R3-EMP-01 (lacuna 9) + R3-EMP-06 + R3-EMP-07.

**Ramo:** B. **Nível:** N0 (CPU do Linux, GPT-2-small 124M; 0 GPU).

**Hipótese.** (1) viés pos4 já em T=1, amplificado pela votação; (2) excesso de surpresa intrabloco; (3) déficit cresce
com k e encolhe com a escala (cabeça sem dependência AR dentro do bloco).

**Previsão numérica (registrada).**
1. R(T=1) = P(the|pos4)/média P(the|pos1..3) ≥ 1,3 com IC hierárquico (prompt→semente) excluindo 1 em M, L e XL;
   R_vot/R_T1 (M) ≥ 1,5 com IC excluindo 1; R_XL/R_M (T=1) com IC contendo 1.
2. Excesso de surpresa GPT-2 (CALM-M T=1 − humano, mesmo prompt) em pos2–4 ≥ excesso em pos1 + 0,3 nat, IC excluindo 0.
3. Inclinação de d_k = logp_CALM(RB) − logp_GPT2 (humano, k=1..4) ≤ −0,3 nat/posição no M; no XL |inclinação| encolhe ≥ 30%.
Falsifica cada uma se o respectivo IC contiver 1 (razões) ou 0 (diferenças/inclinações) no sentido previsto.

**Dados (ids verdadeiros).**
- T=1: `_spark/calm-fila/r2_G-busca-x-modelo-v2_{m,l,xl}.json` (32 prompts × 3 sementes × 64 tokens; prompt 128 tokens ≡ 0 mod 4;
  gerações inválidas excluídas). Também `humano`, `humano_S2` (outra semente de ruído do RB), `embaralhado` (blocos permutados),
  `pythia_T05` (retokenizado; grade a partir do início da continuação), com logp_rb_por_token do CALM.
- Votação (T=1/2 N=2000, ids verdadeiros): M — `r2_G-ancora-pythia` calm_m (32×160), `r2_D-centroide-medoide` oficial (32×160;
  = oficial do D-penalidade, não duplicado), `r1_B-thethe-fase-decoder` oficial (32×64, campo blocos), `r1_D-filtro-candidatos`
  oficial (32×64, blocos), `r2_E-cascata-controle` calm_t05 (20×64); XL — `r2_G-ancora-pythia` calm_xl (32×160).
  Prompts do G-ancora/D: BOS + múltiplo de 4 (confiro); r1 com campo `blocos`.
- Humano na grade: `humano` do G-busca (ids verdadeiros) e `humanos` do D-centroide (16, ids).

**Métricas.**
(1) R por fonte e agregado; IC por bootstrap hierárquico (reamostra prompts, depois textos/sementes dentro do prompt), 5000
réplicas; R_vot/R_T1 e R_XL/R_M por bootstrap independente (fontes com prompts distintos) — e, para R_XL/R_M em T=1, pareado
por prompt (G-busca usa os mesmos 32 prompts nas 3 escalas).
(2) GPT-2-small pontua prompt+continuação (texto decodificado dos ids, clean_up=False); a surpresa de cada token GPT-2 é
distribuída aos tokens do CALM proporcionalmente à sobreposição de caracteres (principal) — robustez: só tokens do CALM
cujas duas fronteiras coincidem com fronteiras GPT-2. Excesso_k(prompt) = média surpresa_k(variante) − média surpresa_k(humano).
D = média(excesso pos2..4) − excesso pos1. IC hierárquico.
(3) d_k por prompt (média de humano e humano_S2 para o logp RB), inclinação OLS sobre k=1..4; IC por bootstrap de prompts;
XL/M pareado por prompt. Principal: tokens acima do piso RB (logp_rb > log(1/(2N)), N=2000), com a fração no piso relatada;
secundária: todos os tokens.

**Controles e guardas.** humano: R ≈ 1 (IC contém 1 ou max/min ≤ 1,3); embaralhado: R idêntico ao humano (permutação de blocos
preserva a posição) e teto de surpresa (excesso grande na fronteira, D < 0 — a métrica detecta efeito de fronteira);
humano_S2: d_k reprodutível (|Δinclinação| entre S1 e S2 < 0,1); 128 ≡ 0 mod 4 conferido; fração de tokens no piso RB por
posição relatada; Pythia T=0,5 como controle de "texto fluente de outro modelo" para (2).

**Critério.** Diagnóstico. Fecha a lacuna 9 (a regeneração N1 de B-posicao só vai para a R4 se (1) for inconclusivo).
(3) positivo e encolhendo com a escala sustenta o N3 "cabeça AR no bloco" junto com o r3_F-objetivo-conjunta.

**Custo.** 0 GPU; ~5–10 min de CPU (GPT-2-small em ~700 textos curtos).
