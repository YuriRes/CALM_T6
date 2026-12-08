# E8, ampliação para 64 prompts: resumo por modelo

Gerado por `experiments/e08_n_extremo/ampliacao_64.py` a partir dos JSONs desta pasta.

| Modelo | Regra | prompts | ppl GPT-2 | temperatura não atuou | distinct-2 | repetição 4-gramas | "the the"/100 pal. |
|---|---|---|---|---|---|---|---|
| CALM-M | T=1 | 64 | 1909.3 | — | 0.963 | 0.1% | 0.40 |
| CALM-M | T=1/2 N=2000 | 64 | 63.8 | 21.5% | 0.627 | 12.9% | 0.86 |
| CALM-M | T=1/2 N=20000 | 64 | 21.0 | 0.1% | 0.533 | 16.6% | 1.97 |
| CALM-M | T=1/4 N=20000 | 64 | 12.9 | 0.1% | 0.427 | 24.2% | 2.31 |
| CALM-M | *texto humano* | | 29.3 | | | | |
| CALM-L | T=1 | 64 | 2153.2 | — | 0.958 | 0.1% | 0.33 |
| CALM-L | T=1/2 N=2000 | 64 | 43.8 | 15.9% | 0.621 | 12.8% | 0.44 |
| CALM-L | T=1/2 N=20000 | 64 | 16.7 | 0.2% | 0.541 | 16.5% | 0.76 |
| CALM-L | T=1/4 N=20000 | 64 | 11.5 | 0.2% | 0.405 | 26.0% | 1.01 |
| CALM-L | *texto humano* | | 29.3 | | | | |
| CALM-XL | T=1 | 64 | 1989.5 | — | 0.974 | 0.1% | 0.16 |
| CALM-XL | T=1/2 N=2000 | 64 | 23.9 | 11.2% | 0.590 | 13.2% | 0.30 |
| CALM-XL | T=1/2 N=20000 | 64 | 13.3 | 0.1% | 0.523 | 17.6% | 0.39 |
| CALM-XL | T=1/4 N=20000 | 64 | 9.3 | 0.2% | 0.417 | 22.4% | 0.38 |
| CALM-XL | *texto humano* | | 29.3 | | | | |
