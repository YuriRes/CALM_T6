# bk_cobertura-escala-3000 — "mesma massa, metade da cobertura" em 3000 posições novas, M/L/XL, curva em n

**Objetivo.** Ampliar o r4_E (Pythia/XL 2,23 [1,75; 2,94], n=128, 610 posições) para 3000 posições novas em M, L e XL,
com a curva completa de cobertura em n, κ4 e o XL/L pelas 3 agregações (resolver a escala L→XL).

**Origem.** `rodada4/r4_E-cobertura-escala-holdout/{posicoes_holdout.py,rodar.py,lm_ref.py,analisar.py,amostrador_lm.py}` e
`rodada5/r5_E-escala-por-estrato/analisar_escala.py` (só de referência), copiados sem tocar nas rodadas.

**O que mudou.**
- `posicoes_bk.py` (novo, cópia idêntica no bk_vazamento-cabeca-decoder-escala) → `posicoes_bk_cob.json`: 3000 posições,
  121 docs (WikiText-103 teste + validação; a validação veio de EleutherAI/wikitext_document_level rev 6472347, salva aqui
  em `wikitext_document_level-validation.json`), até 25 por doc; disjuntas (conferido por interseção = 0) da R3, das 610 do
  holdout, de posicoes_c e do pool do bk_vazamento. sha256 `b88cda3b…a0adb`. O loader confere sha e bloco a bloco.
- `rodar.py`: posições novas; docs teste/validação intercalados (o timebox corta docs do fim, nunca modelos); grava
  `cob_prefixo` (bloco verdadeiro entre as n primeiras das 2000 amostras, n ∈ {2,…,2000}); timebox padrão 100 min.
  Fora isso, igual (fp32, N=2000, ruído cuda semeado em doc, embaralhado 500000+doc).
- `lm_ref.py`: `--parte k --partes 3` (fatias contíguas, ~1000 posições), `hit_prefixo` para n ≤ 128, semente 4242+k−1.
- `analisar_bk.py` (cópia do analisar.py): junta as 3 partes do LM; acrescenta a curva de cobertura em n (CALM hipergeométrica
  e prefixo empírico; LMs prefixo das válidas), κ4 = Σp_true/Σc4 por modelo e o lift com controle e XL/L, L/M, XL/M por
  razão de somas (Σc4/Σc4_embaralhado), geométrica (a do r4) e mediana, com bootstrap por documento. Mantém todo o original.

**Custo.** Spark: ~50 min (581 s para 610 posições no r4 → ×5), 1 item, timebox 100 min. 3050: 3 partes de ~28 min
(1010 s / 610 posições no r4), SEM dependência da Spark (podem rodar já). Análise N0 (CPU) precisa das duas.
Teste rápido: rodar.py --rapido na CPU do Linux (M, 2 docs, N=200, 49 posições, 135 s); lm_ref --rapido na 3050 (47 s);
analisar_bk no par de testes — ok, hash igual nas duas pontas.
