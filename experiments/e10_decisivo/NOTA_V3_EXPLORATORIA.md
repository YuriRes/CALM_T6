# Decisivo v3 — nota EXPLORATÓRIA (não decide A/B)

Fonte: `_spark/calm-fila/dec_aval_v3.json` (dec_aval_v3, 07/12 21:32; 141 docs inéditos 2026, manifesto e datas conferidos; 257 segmentos WikiText-103). IC95 bootstrap do próprio JSON (5000 reamostras); bits por k: bootstrap por segmento (2000), calculado no Linux a partir de `por_segmento`.

**Por que é inválida:** controle positivo reprovado de novo (Adendo 4). Pythia+leitura BPB 1,525 vs Pythia-410m 0,828 → C = 1,84 [1,82; 1,87] (critério ≤ 1,25). k=1: 6,01 vs 3,93 bits/token (razão 1,53; guarda ≤ 1,05 falhou). Experimento INCONCLUSIVO; sem julgamento cego.

**R exploratório = BPB(CALM+leitura)/BPB(Pythia+leitura):**
| conjunto | CALM+leit. | Pythia+leit. | R v3 | R v2 | C v3 |
|---|---|---|---|---|---|
| inéditos 2026 | 1,459 | 1,525 | 0,957 [0,950; 0,962] | 0,950 [0,946; 0,953] | 1,84 [1,82; 1,87] |
| WikiText-103 | 1,767 | 1,964 | 0,900 [0,888; 0,912] | 0,905 [0,898; 0,911] | 2,18 [2,11; 2,25] |

R praticamente igual entre v2 e v3: a âncora no vocabulário melhorou os dois braços (~7–9% de BPB), sem mudar a razão.

**Bits/token por posição k (inéditos 2026)** — atenção: tokenizadores diferentes (CALM 128k vs Pythia 50k), comparar só a forma:
| k | CALM+leit. | Pythia+leit. | Pythia-410m |
|---|---|---|---|
| 1 | 6,47 [6,39; 6,56] | 6,01 [5,94; 6,08] | 3,93 [3,86; 3,99] |
| 2 | 7,18 [7,11; 7,26] | 7,46 [7,37; 7,54] | 3,96 |
| 3 | 7,64 [7,56; 7,72] | 7,73 [7,65; 7,81] | 3,94 |
| 4 | 7,93 [7,85; 8,01] | 7,88 [7,79; 7,96] | 3,95 |
WikiText: k1 6,69 vs 6,66; k2 7,77 vs 9,20; k3 8,36 vs 9,64; k4 8,77 vs 9,83.

Leitura: o CALM perde no k=1 e ganha em k=2–3 (no Wiki até k=4); isso é consistente com o h do CALM codificar o bloco inteiro. Mas com C ≈ 1,8 a leitura ainda está longe de extrair o que o backbone sabe. BrierLM CALM+leitura 4,49 [3,75; 5,25] vs CALM oficial recalculado 5,61 [4,80; 6,47] (sobrepõe; oficial registrado 5,70). A decisão fica para a v4 (sondas lineares, Adendo 5).
