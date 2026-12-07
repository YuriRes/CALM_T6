# bk_sensibilidade-ES-escala — o ES é relativamente cego à conjunta? (confirmatório, M/L/XL)

*Backlog · ramo C · N1/N2 · Spark (fp32) · registrado em 07/12/2026 ANTES da execução.*

## Pergunta
Na R4 (r4_C-sensibilidade-ES-a-conjunta + controle do validador, 62 posições, só CALM-M), por ponto de acc_tok perdido,
distorcer as marginais (×1,1–1,2) custou 10 a 21× mais ES do que destruir a conjunta (permutação total, marginais
idênticas). Era exploratório (achado do validador, n pequeno). Aqui o achado vira teste: ~900 posições, controle
marginal em todas, M, L e XL.

## Hipótese e razão-alvo (registradas antes)
- H1 (principal, por modelo): razao = [ΔES_rel(marg)/q(marg)] / [ΔES_rel(perm)/q(perm)], com q = queda relativa de
  acc_tok (1 − Σacc_tok_braço/Σacc_tok_original), fica **≥ 5** com o limite inferior do IC95 (bootstrap por documento,
  5000) ≥ 5, nos dois braços (×1,1 e ×1,2). Previsão pontual: 8–20 no M (o exploratório deu 10–21).
- Falsifica (por modelo): IC95 da razão contém 1, ou limite superior < 3, em qualquer um dos dois braços.
- Intermediário: razão > 1 com IC, mas limite inferior < 5.
- Escala (secundária, sem direção forte registrada): a razão XL/M da razão fica dentro de [0,5; 2] (a cegueira relativa
  não muda de ordem de grandeza com a escala). Se o IC de XL/M ficar todo abaixo de 0,5 → "XL menos cego à conjunta";
  todo acima de 2 → "XL mais cego". Lido em `analisar.py`, com as mesmas réplicas de bootstrap para os três modelos.

## Métricas
- Principal: a razão acima (por documento). Secundárias: a mesma com ES contra μ (es_mu); ΔES, ΔVS, Δacc_tok,
  Δacc_bloco e Δmoda relativos por braço, com IC por documento e por posição.
- acc_bloco NÃO é métrica principal (na R4: 18 posições com acerto, sem poder); só reportada.

## Controle
Pareamento amostra a amostra: mesmo h, mesmo ruído (gerador do r4: 4099·doc + j), as MESMAS N = 2000 amostras nos quatro
braços (original, perm_total, marg_x1.1 = m+1,1(X−m), marg_x1.2 = m+1,2(X−m)); `controle_marginais_max_abs_dif` = 0.
Posições: `posicoes_wikitext(por_doc=15)` ⊂ por_doc=32 (as 1959 do C-calibração); as mesmas nos três modelos.

## Guardas
- fp32 sem autocast e com TF32 desligado (GB10); backbone na GPU da Spark.
- Validade do denominador: a permutação tem de derrubar acc_tok com IC excluindo 0 (senão o veredito é "inválido").
- Reprodução: no M, os sinais de ΔES(perm) (+0,1%) e Δacc_tok(perm) (−24%) devem ficar na mesma ordem de grandeza da R4.

## Custo
Spark, uma linha por modelo (M, L, XL), cada uma ≪ 120 min. Referência: a R4 levou 320 s na 3050 para 372 posições × 3
braços (backbone na CPU). Aqui: ~900 posições × 4 braços. Estimativa na GB10: M ~10–15 min, L ~15 min, XL ~20 min
(o custo por posição é dominado pela cabeça, decoder, cdist 2000² e variograma; o backbone só extrai h uma vez).
Total ≈ 40–50 min de GPU. Análise conjunta (`analisar.py`) em CPU no Linux, segundos.

## Emenda do revisor (07/12, ANTES da execução; não muda hipótese, métrica nem limiares)
O critério passa a ser lido na razão inversa ι = custo_conj/custo_marg = 1/razao (campo `inversa`): confirma se o teto do
IC95 de ι ≤ 1/5 nos dois braços; falsifica se o teto de ι ≥ 1 ou o piso > 1/3 em algum braço; inválido também se o IC de
custo_marg (régua) tocar 0. Com todas as réplicas positivas é exatamente o critério acima (percentis de 1/x). Motivo: se
ΔES_perm ≈ 0 (ES totalmente cego à conjunta, o extremo A FAVOR de H1), a razão troca de sinal e o critério antigo dava
"falsificada" — foi o que aconteceu no teste --rapido (N=300). A razão direta continua reportada. Na escala, `analisar.py`
dá também ι_XL/ι_M (`*_inversa`), com a mesma faixa [0,5; 2].
