# Tendência de Δ_k com o treino das sondas (v4 → v5), N0 na CPU (08/12/2026)

Script: `analise_tendencia_v4_v5.py`. Números: `analise_tendencia_v4_v5.json`. Fontes: `dec_sonda_{calm,pythia}_v{4,5}.json`
e `dec_aval_v{4,5}.json`. A validação final do CALM v5 (passo 3500) foi reconstruída do ponto de 70% e da guarda gravada
no `dec_aval_v5`, e conferida com a cópia da Spark: é idêntica.

## O que dá e o que não dá para estimar
- v4 (N = 700) e v5 (N = 3500) usam cosseno com N diferente. Os pontos intermediários **não** estão na mesma curva: no
  passo 700 a v5 ainda tem lr alto e está pior que a v4 recozida (CALM k = 1: 6,14 contra 5,55 bits). Só os **finais
  recozidos** são comparáveis.
- Por isso há **2 pontos por (braço, k)** para uma lei de 3 parâmetros, a + b·N^(−c). **O expoente c não é
  identificável.** O ajuste livre na cauda da curva da v5 é degenerado (a = 0 ou c ≈ 2 conforme o k): não serve.
- Saída: faixa sobre c ∈ [0,2; 1,0]. É uma **análise de cenários, não um IC estatístico**. O ruído de validação
  (~32 mil blocos) é desprezível perto dessa faixa.

## Números (bits/token)
| | k = 1 | k = 2 | k = 3 | k = 4 |
|---|---|---|---|---|
| Δ teste (inédito) v4, N = 700 | +2,99 | +0,58 | +0,50 | +0,59 |
| Δ teste v5, N = 3500 | +2,62 | +0,41 | +0,31 | +0,39 |
| variação v4 → v5 | −0,37 | −0,17 | −0,19 | −0,20 |
| Δ validação Pile v4 | +2,44 | −0,72 | −0,90 | −0,77 |
| Δ validação Pile v5 | +2,12 | −0,72 | −0,96 | −0,86 |
| Δ teste extrapolado, N = 17 500 (faixa c) | +2,35 a +2,55 | +0,28 a +0,37 | +0,17 a +0,27 | +0,25 a +0,35 |
| Δ teste extrapolado, N → ∞ (faixa c) | +1,64 a +2,53 | −0,05 a +0,36 | −0,20 a +0,26 | −0,13 a +0,34 |

- Queda v4 → v5 na validação. CALM: 0,32 / 0,53 / 0,66 / 0,70. Pythia: 0 em k = 1 (identidade, melhor ponto = passo 0) e
  0,54 / 0,59 / 0,62 em k = 2..4.
- Razão queda no teste ÷ queda na validação. CALM ≈ 1,0–1,15. Pythia ≈ 0,73–0,83.
  - O Δ_{2..4} encolhe **no teste**, mas fica parado **na validação** do Pile.
  - Logo, a melhora do Δ no inédito vem de o ganho da sonda do CALM generalizar melhor para fora do Pile, e não de o
    CALM "alcançar" a Pythia no próprio Pile.
  - A transferência para N → ∞ supõe essa razão constante, o que é uma hipótese a mais.

## Leitura (sem exagero)
- **k = 2..4:** a tendência é de queda. Com 5× mais passos o Δ ficaria em ≈ +0,2–0,4. No limite, entre −0,2 e +0,36,
  conforme o c, que não é identificável. A fronteira do "A" (+0,3) fica **dentro** da faixa: **não dá para afirmar que
  k ≥ 2 converge para A nem que fica acima.**
- **k = 1:** Δ_1 continua ≥ +1,6 em todos os cenários, até em N → ∞ com c = 0,2, que é o cenário mais otimista para o CALM. O veredito
  extrapolado é **intermediário em todos os c** (o A exigiria Δ_1 ≤ 0,3).
- O Δ_1 grande é justamente onde pesa o confundidor da âncora: a E do CALM é a tabela de entrada, e a da Pythia é o
  unembedding treinado. Isso motiva a v6 (Adendo 8).
