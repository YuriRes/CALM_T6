# Decisivo v2 — nota EXPLORATÓRIA (não decide A/B)

Fonte: `_spark/calm-fila/dec_aval.json` (dec_aval_v2, 07/12 17:39; 141 docs inéditos 2026, conferência de manifesto/datas ok). IC95 do próprio JSON.

**Por que é inválida:** controle positivo reprovado. Pythia+leitura BPB 1,653 [1,626; 1,681] vs Pythia-410m completa 0,828 [0,813; 0,842] → C = 2,00 [1,97; 2,03] (critério C ≤ 1,25). Diagnóstico k=1: 6,97 vs 3,93 bits/token (razão 1,77; guarda ≤1,05 falhou). A receita de leitura é fraca demais para medir o backbone; vale para os dois braços.

**R exploratório (mesma receita fraca):**
| conjunto | CALM+leitura | Pythia+leitura | R | C |
|---|---|---|---|---|
| inéditos 2026 | 1,569 [1,545; 1,594] | 1,653 [1,626; 1,681] | 0,950 [0,946; 0,953] | 2,00 [1,97; 2,03] |
| WikiText-103 teste | 1,947 [1,917; 1,976] | 2,152 [2,114; 2,191] | 0,905 [0,898; 0,911] | 2,39 [2,31; 2,46] |

Leitura: com leitura fraca, o backbone do CALM rende ~5–10% menos BPB que o da Pythia — mas ambos ficam ~2× acima da Pythia completa, então R não se transfere para a leitura boa. Sem julgamento cego na v2. Decisão A/B fica para a v3 (Adendo 4), só se C_v3 ≤ 1,25.
