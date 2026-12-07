# G-metrica-coerencia — rodada 1 (registrado antes de rodar, 06/12/2026)

**Pergunta.** Existe uma métrica automática de coerência que não seja enganada por repetição (a ppl GPT-2 crua
põe o XL T=1/4 N=20.000, ppl 6,0, abaixo do humano, 21,8) e que ordene os textos como os juízes Claude às cegas?

**Ramo.** G (avaliação). **Nível.** N0 (sem GPU; GPT-2 124M em CPU no Linux). **Custo GPU.** 0 min.

**Hipótese.** A ppl GPT-2 calculada só nos tokens "novos" (token GPT-2 cujo 4-grama terminando nele ainda não
apareceu antes no prompt + continuação), reportada junto com a fração de tokens copiados (4-grama já visto) e
distinct-2, ordena os textos como os juízes; a ppl crua não.

**Métrica nova (fixada antes de ver números).**
- `ppl_novos` = exp(média do NLL GPT-2 sobre os tokens novos da continuação, condicionada ao prompt);
- `frac_copiada` = 1 − (tokens novos / tokens da continuação), em tokens GPT-2;
- `distinct2` = bigramas distintos / bigramas, dentro do texto (tokens GPT-2);
- **escore composto** `S = log(ppl_novos) + λ·frac_copiada`, λ = 4 nats (fixo a priori: texto 100% copiado
  custa como multiplicar a ppl por e⁴ ≈ 55). Menor = melhor. Se não houver tokens novos, ppl_novos = ppl crua.
  distinct-2 é reportado, não entra em S.

**Previsões.**
1. Controles sintéticos feitos de continuações humanas do WikiText-103 (teste; prompt = 60 primeiras palavras,
   continuação = 48 palavras seguintes, como no E8; todos os documentos com texto suficiente):
   *loop* = primeira metade (24 palavras) + repetir as últimas 8 palavras dessa metade até 48 palavras;
   *embaralhado* = frases (separadas por " . ") em ordem aleatória (se só houver 1 frase, blocos de 8 palavras);
   *salada* = palavras da continuação em ordem aleatória.
   S põe humano acima de loop em ≥95% dos pares (ppl crua ≤40%); humano acima de embaralhado e de salada em ≥80%.
2. Com S (e com ppl_novos), todas as 8 configurações CALM do E8, nos três modelos, ficam piores que a referência
   humana (média de S por configuração > média humana).
3. 40 textos estratificados (M/L/XL × regras) julgados às cegas: Spearman(−S, nota) ≥ 0,6; ppl crua ≤ 0,3.
   Falsifica se Spearman < 0,4. **Este passo depende do julgamento: aqui só geramos os insumos (textos cegos
   + chave separada) e o script de análise.**

**Métrica principal.** Spearman com a nota dos juízes (IC95% bootstrap, 5.000 reamostras sobre textos) e
acurácia de ordenação nos pares sintéticos (IC95% bootstrap sobre documentos).

**Guardas.** humano > loop em ≥90% dos pares sintéticos; humano melhor que todas as configurações CALM.

**Controle pareado.** Os mesmos textos (320 por modelo no E8 + humanos) pontuados por ppl crua,
repetição de 4-gramas sozinha (frac_copiada) e S. Pares sintéticos vêm da mesma continuação humana.
A amostra julgada é a mesma para todas as métricas. Sementes fixas (embaralhamento: semente 0).

**Critério de promoção.** Vira a métrica oficial de triagem dos N1/N2 se Spearman(S) − Spearman(crua) tiver
IC95% bootstrap pareado que exclui 0 e Spearman(S) ≥ 0,5, com as guardas cumpridas. Se falhar, os juízes às
cegas continuam como único critério de coerência e o resultado vira slide de método.

**Arquivos.** `metrica.py` (N0: sintéticos + E8 + insumos do juiz) → `resultado_n0.json`, `juiz_insumos.json`
(cego), `juiz_chave.json` (não mostrar ao juiz); `analisar_juizes.py notas.json` → `resultado_juizes.json`.
