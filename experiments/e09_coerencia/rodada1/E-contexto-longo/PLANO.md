# r1 E-contexto-longo — plano (registrado antes de rodar, 06/12/2026)

**Pergunta.** Prompt curto (32–60 palavras) é atípico para um modelo treinado em sequências de 2048 tokens; dar
~1000 tokens humanos de contexto antes das mesmas 60 palavras finais concentra a cabeça e melhora a continuação?

**Ramo:** E (backbone/contexto). **Nível:** N1 (CALM-M, ~6 min de GPU).

**Hipótese.** No treino quase toda posição tem centenas de tokens de contexto. Com 1024 tokens de contexto humano antes
das mesmas 60 palavras, a cabeça fica mais concentrada e as continuações mais coerentes.

**Previsão (1024 vs 0 tokens de contexto).** Fração mediana do bloco mais votado (N=2000) **≥2×**; fallback (N=200)
**−≥20 p.p.**; juiz cego prefere a versão longa em **≥65%** dos pares. Com 256 tokens, efeito intermediário.
Com/sem BOS (no contexto de 1024): diferença **<5%** (nula).

**Métrica principal.** Diferença pareada de log(fração mediana do bloco mais votado por passo) 1024 − 0, IC95%
bootstrap sobre prompts (cluster) + preferência do juiz cego (`pares_juiz.c1024_vs_c0`).

**Guardas.** O juiz cego não prefere o curto (IC da preferência não fica abaixo de 50%); repetição de 4-gramas não
sobe >5 p.p.; registra também a cópia de 4-gramas do contexto (o contexto longo dá material para cópia).

**Controle pareado.** 5 documentos longos do WikiText-103 teste (≥1100 palavras, fora dos 3 do E8); prompt = palavras
1000–1059 (crus, como no E8, pois o A-prompt-limpo ainda não terminou; `--limpo` troca por detokenizado nas duas
condições); mesmas sementes 0/1, 4 continuações × 64 tokens, T=1/2. Variam só o contexto anterior (0, 256, 1024
tokens imediatamente antes das 60 palavras) e o BOS. O prompt é cortado no fim até múltiplo de 4 e os contextos têm
256/1024 tokens (múltiplos de 4), então a grade de blocos sobre as 60 palavras é a mesma em todas as condições.
BOS: `c1024_bos` troca o 1º token do contexto de 1024 por <|begin_of_text|> (mesmo comprimento e mesma grade).
Não há `c0_bos`: pôr BOS no prompt curto desalinha a grade ou muda o fim do prompt (limitação registrada).
Condições N=2000: c0, c256, c1024, c1024_bos; N=200: c0, c1024 (fallback).

**Critério de promoção (N2, M/L/XL; contexto longo vira padrão de geração).** Diferença pareada log(fração top)
1024 − 0 com IC95% bootstrap sobre prompts que exclui 0. Guardas acima.

**Custo.** ~6 min (carregar 30 s; 40 lotes N=2000 × ~5 s + 20 lotes N=200 × ~1 s; prefill de ~1100 tokens é barato; GPT-2).
