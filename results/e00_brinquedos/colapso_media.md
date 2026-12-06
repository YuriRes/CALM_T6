# E0.1: colapso para a média

Média ± desvio-padrão em 3 sementes, 8000 passos de Adam, 2000 pontos de treino e 2000 de teste. Configuração completa e metadados em `colapso_media.json`.

| Modelo | Energy score β=1 (↓) | Amostras válidas (↑) | NLL (↓) |
|---|---|---|---|
| (a) Regressão por MSE | 0.153 ± 0.000 | 77.1 ± 1.1% | não existe (sem densidade) |
| (a') MSE + σ_ML (gaussiana) | 0.112 ± 0.000 | 47.0 ± 0.1% | -0.213 ± 0.001 |
| (b) MDN, 3 gaussianas (Bishop §6.5) | 0.097 ± 0.000 | 91.5 ± 0.2% | -1.114 ± 0.003 |
| Gerador + energy score, β = 0,5 | 0.099 ± 0.001 | 80.9 ± 1.3% | não existe (sem densidade) |
| (c) Gerador + energy score, β = 1 (CALM) | 0.099 ± 0.000 | 80.2 ± 0.5% | não existe (sem densidade) |
| Gerador + energy score, β = 1,5 | 0.101 ± 0.001 | 65.7 ± 4.4% | não existe (sem densidade) |
| (d) Gerador + energy score, β = 2 | 0.570 ± 0.336 | 4.9 ± 3.3% | não existe (sem densidade) |

Cuidado ao ler "amostras válidas": onde p(x|t) tem um ramo só (a maior parte do eixo t), até a média condicional é válida. Por isso o MSE pontua bem nessa coluna; ela só discrimina na região de 3 ramos.
