# E5: métricas das regras de amostragem

100 prompts do WikiText-103 (teste), 64 tokens novos. Juiz: Qwen2.5-0.5B. Definições em `experiments/e05_amostragem/julgar.py`; números em `metricas.json`.

| método | PPL do juiz [IC 95%] | Δ NLL vs. T = 1 [IC 95%] | rep-4 | distinct-2 | inícios repetidos | temperatura aplicada | ms/token |
|---|---|---|---|---|---|---|---|
| humano (continuação real) | 14 [13; 16] | – | 1.2% | 0.74 | 2% | – | – |
| T = 1 (oficial) | 2180 [1881; 2514] | – | 0.1% | 0.84 | 0% | – | 20 |
| lote oficial, T = 1/2, N = 200 | 821 [550; 1180] | -0.98 [-1.39; -0.60] | 3.2% | 0.78 | 2% | 19% | 24 |
| lote oficial, T = 1/2, N = 1000 | 93 [62; 135] | -3.16 [-3.55; -2.78] | 10.5% | 0.58 | 2% | 58% | 46 |
| prefixo, T = 1/2, N = 200 | 364 [286; 454] | -1.79 [-2.06; -1.53] | 3.7% | 0.64 | 0% | 52% | 25 |
| prefixo guloso, N = 200 | 261 [201; 335] | -2.12 [-2.38; -1.87] | 4.3% | 0.59 | 6% | – | 25 |
| prefixo top-p 0,9, N = 200 | 1971 [1721; 2250] | -0.10 [-0.28; 0.08] | 0.1% | 0.83 | 0% | – | 24 |
| ruído × 0,5 | 975 [872; 1091] | -0.80 [-0.95; -0.65] | 0.1% | 0.75 | 0% | – | 21 |
| ruído × 0 (determinístico) | 64 [54; 74] | -3.53 [-3.75; -3.32] | 11.9% | 0.17 | 10% | – | 20 |
| medoide de N = 200 | 75 [57; 99] | -3.37 [-3.65; -3.09] | 14.1% | 0.47 | 0% | – | 21 |
| média de N = 200 (controle) | 7 [5; 12] | -5.69 [-6.11; -5.22] | 71.8% | 0.06 | 17% | – | 20 |
| Pythia-410M, T = 1 | 60 [51; 71] | -3.59 [-3.81; -3.35] | 0.7% | 0.84 | 2% | – | 77 |
| Pythia-410M, T = 1/2 | 6 [5; 7] | -5.86 [-6.05; -5.63] | 9.4% | 0.61 | 2% | – | 76 |
