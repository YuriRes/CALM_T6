# r5_E-dependencia-escala-N0 — a dependência entre tokens cresce com a escala? (colisões e Brier-n oficial)

*Rodada 5 · ramo E · nível N0 (CPU do Linux, sem GPU) · registrado em 07/12/2026 ANTES de calcular. Fusão de
r5_E-colisoes-condicionais e r5_E-brier-n-dependencia. Escolhas do implementador marcadas "(impl.)".*

## Pergunta
Lacuna 7 da R4: "a dependência intra-bloco cresce M < L < XL" depende do estimador (XL/L por razão de somas c4/Πc_k
0,90 [0,48; 1,70]; por média geométrica 1,63). Duas métricas independentes do lift geométrico com pseudo-contagem decidem?

## Conferências feitas antes (registradas)
1. **Brier-n no código** (`calm_t6/brier.py::brier_de_amostras` e oficial `external/calm/models/modeling_calm.py::eval_brier`,
   ramo patch_size ≥ 4): Ŝ_n = cumprod(x1 = y)_n + cumprod(x2 = y)_n − cumprod(x1 = x2)_n, ou seja, Brier sobre o **prefixo**
   de n tokens, E[Ŝ_n] = 2 q(y_{1:n}) − Σ q(x_{1:n})². Os JSONs gravam `verificacao.diferenca_maxima = 0` contra o oficial.
2. **JSONs**: M `CALM_T6/results/e01_piloto/brierlm_m_bs8192_bf16.json` (RTX 4050), L e XL
   `_spark/calm-fila/e2_{l,xl}_bs8192_s1-10.json` (GB10). Os três: block_size 8192, 35 blocos, sementes 1–10, autocast bf16,
   `por_semente[s].por_bloco` (35 × 4). Mesmos blocos e mesmas sementes nos três.
3. **Colisões condicionais c_{1:k}/c_{1:k−1} NÃO são calculáveis** a partir de `r4_E-cobertura-escala-holdout.json`: o JSON
   grava só a colisão conjunta c4, as marginais por posição c_k (colisão do token k sozinho), o c4 do produto de marginais
   (colunas embaralhadas) e acc_bloco/acc_tok_k; não há colisão de prefixo nem as amostras. c_k/c_{k−1} com as marginais
   não mede dependência. **Substituição (impl., declarada antes de calcular)** por duas métricas de colisão sem pseudo-contagem:
   - **R_emb** = Σ_pos c4 / Σ_pos c4_embaralhado (colisão conjunta sobre a colisão do produto de marginais empírico, mesmas
     2000 amostras), por modelo; razões pareadas XL/L, L/M, XL/M.
   - **R_verd** = Σ_pos acc_bloco / Σ_pos Π_k acc_tok_k (lift no bloco verdadeiro: massa conjunta sobre o produto das
     marginais), por modelo; mesmas razões.
   - Reprodução: Σc4/ΣΠc_k (deve dar XL/L ≈ 0,90).
   O desenho original (colisões de prefixo) exige re-amostrar na Spark guardando c_{1:k}; fica proposto como N1 (~4–8 min).

## Métricas do Brier-n
- Por bloco b e modelo: B_n(b) = média das 10 sementes de Brier-n (sementes agregadas).
- **D_n** (carteira) = (B̄_n / B̄_{n−1}) / B̄_1, n = 2, 3, 4, com B̄ = média sobre os blocos (razão de médias; principal).
- **r_n** = B̄_n / B̄_{n−1} (Brier condicional do token n dado o prefixo, sem normalizar por B̄_1), secundária: separa o efeito
  de B̄_1 subir com a escala (D_n cai mecanicamente se B̄_1 sobe e r_n fica igual).
- Também a média por bloco de D_n(b) (sensibilidade).
- IC95%: bootstrap por bloco (35 blocos, 5000 réplicas, semente 0), o mesmo reamostrado para os 3 modelos (pareado).
  Diferenças pareadas D_n^XL − D_n^L, D_n^L − D_n^M, D_n^XL − D_n^M.
- Nota sobre o nulo: "D_n ≈ 1" não é exatamente o valor sob independência (o termo de colisão e a heterogeneidade entre
  posições k mexem nele); o teste que vale é a comparação pareada entre modelos.

## Métricas das colisões
610 posições holdout (61 docs), 3 modelos, mesmo ruído; IC95% por bootstrap por documento (5000, semente 0), pareado.

## Previsões (registradas antes; da carteira, com a substituição acima)
- **Colisões**: XL > L em pelo menos uma métrica de colisão (R_emb ou R_verd) com IC da razão pareada excluindo 1; L > M em todas.
- **Brier-n**: XL > L em pelo menos um n (D_n), IC pareado da diferença excluindo 0; L > M em todos os n.
- Se XL − L contiver o nulo nas duas famílias, a frase dos slides fica restrita a "M → L".
- **Critério** ("cresce M<L<XL" pode ser dito): XL > L com IC excluindo o nulo em 2 métricas (de famílias diferentes,
  colisões e Brier-n).

## Controles e guardas
- Mesmas posições/blocos/sementes nos 3 modelos; nenhuma pseudo-contagem.
- Precisão: os três Brier em autocast bf16 oficial. Sensibilidade disponível só no agregado do M
  (`r3_C-precisao-bf16.json`: BrierLM fp32 5,661 vs autocast bf16 5,660, Δ −0,0007 ± 0,009 em 10 sementes); por n não há
  dado em fp32 → registrado como limite. As colisões vêm de fp32.
- Hardware diferente (M em RTX 4050, L/XL em GB10): registrado; a paridade de máquinas da R3 deu 99,994%.

## Critério de promoção
Corrige ou confirma uma frase dos slides. Promove "cresce M<L<XL" só com XL > L (IC excluindo o nulo) em 2 métricas.

## Custo
CPU, segundos. Script `analisar.py` → `resultado_n0.json`.

---
## Resultado (calculado DEPOIS do registro acima; `resultado_n0.json`)
- D_n (Brier-n oficial, 35 blocos × 10 sementes): M 1,336/1,615/1,943; L 1,260/1,457/1,775; XL 1,196/1,340/1,514 (n = 2, 3, 4).
  XL − L: −0,064 [−0,086; −0,040], −0,117 [−0,158; −0,070], −0,261 [−0,323; −0,194]; L − M: −0,076, −0,158, −0,168 (IC < 0).
  **D_n CAI com a escala** (sentido oposto ao previsto). r_n = B̄_n/B̄_{n−1}: XL − L +0,036 [0,031; 0,042] (n=2), +0,028 [0,018; 0,039] (n=3),
  −0,004 [−0,018; 0,013] (n=4). O D_n cai porque B̄_1 sobe mais que r_n (confundidor declarado).
- Colisões (610 posições, razão de somas, sem pseudo-contagem): R_emb M 2,78, L 2,62, XL 2,09; XL/L 0,80 [0,56; 1,07], L/M 0,94 [0,65; 1,34].
  R_verd M 2,24, L 1,98, XL 1,71; XL/L 0,86 [0,68; 1,08], L/M 0,88 [0,70; 1,21]. Reprodução Σc4/ΣΠc_k: XL/L 0,81 [0,56; 1,08] (R4: 0,90).
  Sensibilidade (média geométrica nas 285 posições com c4 e c4_emb > 0 nos 3): L/M 2,25 [1,86; 2,75], XL/L 0,87 [0,75; 1,02].
- **Veredito**: nenhuma métrica dá XL > L com IC excluindo o nulo; "cresce M<L<XL" NÃO pode ser dito. Nem L > M é robusto
  (só na média geométrica condicionada a c4 > 0). A frase segura: "a dependência medida não cresce de L para XL; de M para L
  depende do estimador".

---
## Nota do revisor G3 (R5, 07/12)
- N0 recalculado (cópia do script gravando em <DISCO_LINUX>/tmp_rev): brier_n e colisoes idênticos ao resultado_n0.json.
  Brier-n de prefixo conferido em CALM_T6/src/calm_t6/brier.py (cumprod, linhas 56–59).
- Redação corrigida do veredito: o D_n NÃO identifica dependência. Sob independência, B_n/B_{n−1} ≈ Brier marginal do token n,
  e não B_1; com B_1 subindo com a escala, o D_n cai mecanicamente. Logo "D_n cai = sentido oposto" NÃO vale como evidência de
  que a dependência diminui: a família Brier-n é não informativa aqui (registrar como "não identificável", não como "falsificada no sentido oposto").
- Colisões: IC de XL/L contém 1 nas duas métricas → "não se detectou crescimento de L para XL" (ausência de evidência), não "não cresce".
  Ressalva extra: razões tipo c4/Πc_k têm teto 1/Πc_k; modelos mais concentrados (XL) têm teto mais baixo, o que empurra a razão para baixo.
  R_verd usa só 47–78 posições com acc_bloco>0.
- Frase segura para os slides: "não há evidência de que a dependência intra-bloco cresça de L para XL; de M para L o sinal depende do estimador".
- Aprovado como N0 (sem fila).
