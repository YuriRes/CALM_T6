# bk_vazamento-cabeca-decoder-escala — salada de palavras e cabeça × decoder em ~600 posições abertas, M/L/XL

**Objetivo.** Ampliar o r4_C (−20 nats/bloco, M e XL, ~300 abertas) e o r5_B (braços (a)–(f), raio, reprojeção; só M,
60 posições, veredito "intermediário") para ~600 posições abertas NOVAS em M, L e XL.

**Origem.** `rodada4/r4_C-vazamento-reverso/{posicoes.py,posicoes_c.py,posicoes_c.json,rodar_calm.py,pontuar.py,amostrador_lm.py}`
e `rodada5/r5_B-cabeca-vs-decoder/{rodar.py,comum.py,dados.py}` (copiados; rodadas intocadas).

**O que mudou.**
- `posicoes_bk.py` (novo; cópia idêntica no bk_cobertura) → `posicoes_bk_vaz.json`: pool de 847 posições com cauda
  reprodutível em 121 docs (teste + validação), disjuntas de posicoes_c, holdout, R3 e das 3000 do bk_cobertura
  (interseção 0, conferida). sha256 `29686f9b…ba7283`. "Aberta" = c4 do XL com N=2000 < 1e-3 (regra do r4_C), decidido
  depois da Spark; esperado ~76% abertas → ~640; usam-se as 600 primeiras (doc, j).
- `rodar_calm_bk.py` (Spark, fp32): por posição e modelo — (c) 64 amostras com o ruído do r4 (cuda 7000+doc), momentos
  N=2000 + 128 de cobertura numa tiragem (cuda 70000+1000·doc+j), c4 pelas 2000 decodificadas, braços a, b (raio 9,2),
  **b_r (raio da cabeça da própria posição/modelo, novo)**, b2, d, e, f, f_iso, raio, fronteira, reprojeção, cobertura n=128.
  Grava só ids dos blocos e escalares; JSON parcial após cada modelo; timebox corta posições.
- `sigma2_bar.py` → `sigma2_bar.json`: σ̄² do WikiText train igual ao r5_B (média 0,1232, idêntica ao log do r5_B),
  calculado no Linux porque o parquet de train não vai para a Spark.
- `pontuar_bk.py` (3050): Pythia-1b fp16 com o pontuar_blocos do r4_C; `--parte ref` (Pythia-410m/GPT-2-medium, 64 amostras,
  847 posições, sem Spark), `--parte m|l|xl` (braços do modelo nas 600 abertas).
- `analisar_bk.py` (N0): diferenças e vereditos do r5_B por modelo com os mesmos limiares, razão raio/fronteira, escala
  (c_M−c_XL, c_L−c_XL, c−Pythia, raio/fronteira entre modelos), bootstrap por documento.

**Custo.** Spark: ~20–40 min (M fez 14 posições em 11 s na 3050; ~3600 decodificações por posição e modelo), 1 item,
timebox 110 min. 3050: ref ~15 min; m, l, xl ~15–20 min cada (r4_C: 500 posições × 5 geradores em 588 s).
Teste rápido na 3050 (CALM-M, 2 docs = 14 posições): CALM 42 s; ref 49 s; m 22 s; analisar ok; números na faixa do
r5_B (c ≈ −38, verdadeiro ≈ −11,5, d = verdadeiro, razão tr ≈ 4–6).
