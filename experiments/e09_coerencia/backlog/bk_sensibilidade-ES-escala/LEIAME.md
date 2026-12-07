# bk_sensibilidade-ES-escala

**Objetivo.** Tornar confirmatório o achado exploratório da R4: "o ES reage 10–21× menos à destruição da conjunta do que à
distorção das marginais, por ponto de acc_tok perdido". Passa de 62 posições, só no M, para cerca de 900 posições em M, L e XL.
Hipótese e razão-alvo estão em `PLANO.md`.

**Origem.** `rodada4/r4_C-sensibilidade-ES-a-conjunta/rodar.py` (permutação total) e `_val_ctrl_marginal.py` (controle
marginal do validador). As cópias intactas estão aqui como `origem_rodar_r4.py` e `origem_val_ctrl_marginal.py`. `posicoes.py` foi copiado sem mudanças.

**O que mudou (`rodar.py`).**
- Os braços agora são original, perm_total, marg_x1.1 e marg_x1.2. Saíram perm_bloco32 e os braços def/noise do validador.
- `--por-doc 15` dá cerca de 900 posições (antes eram 6, com 372 posições). Todos os braços rodam em todas as posições.
- `--modelo m|l|xl`. O backbone roda na GPU por padrão (`--dispositivo-backbone cpu` para a 3050), em fp32 e com TF32 desligado.
- Métrica principal: a razão [ΔES_rel(marg)/q(marg)] / [ΔES_rel(perm)/q(perm)], com IC por bootstrap de documento
  (o de posição fica como secundário). acc_bloco só é reportada.
- O gerador de ruído é o mesmo do r4 (4099·doc + j). Saíram as métricas c4/distintos.
- `analisar.py` (novo, N0 em CPU) junta M/L/XL com as mesmas réplicas de bootstrap e calcula a razão XL/M e L/M da razão.

**Custo.** Só Spark, uma linha por modelo, cerca de 10–20 min cada (≈ 40–50 min no total). Sem etapa na 3050. A análise
conjunta roda em CPU no Linux, depois do `bin/trazer.sh`:
`cd experimentos/_laco && ../CALM_T6/.venv/bin/python backlog/bk_sensibilidade-ES-escala/analisar.py --entradas ../_spark/calm-fila/bk_sensibilidade-ES-escala_{m,l,xl}.json --saida backlog/bk_sensibilidade-ES-escala/analise.json`

**Revisor (07/12).** `rodar.py`/`analisar.py`: critério lido na razão inversa (ver Emenda no PLANO.md); mesmo critério quando tudo é positivo, mas sem trocar de sinal se ΔES_perm ≈ 0. Reteste --rapido em `_saida_teste/teste_m_revisor.json` (58 s; inválido por régua sem sinal com N=300, esperado).
