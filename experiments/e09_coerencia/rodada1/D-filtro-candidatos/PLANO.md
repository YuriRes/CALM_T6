# r1 D-filtro-candidatos — plano (registrado antes de rodar, 06/12/2026)

**Pergunta.** Os loops (4-gramas repetidos, "the the") são causa ou sintoma da incoerência? Um no-repeat no espaço
dos N blocos candidatos corta os loops — e a coerência sobe junto?

**Ramo:** D (amostrador/decodificação). **Nível:** N1 (CALM-M, ~6 min de GPU).

**Hipótese.** Os N=2000 candidatos já são decodificados para a votação. Antes da regra oficial, descartar os que
(a) criam 4-grama repetido em relação ao contexto (prompt + gerado), (b) têm token duplicado adjacente dentro do bloco,
e — variante da emenda (D-emenda-the-the) — (c) têm 1º token igual ao último token anterior. Isso separa os loops
(sintoma) da incoerência (causa).

**Previsão (M, T=1/2, N=2000).** Repetição de 4-gramas de 0,105 (E8) para **<0,03**; "the the" de 1,5 para
**<0,3/100 palavras**; ppl GPT-2 dos tokens novos **≤1,3×** a linha de base. **Previsão principal e falsificável:**
a coerência pelos juízes Claude às cegas **NÃO sobe mais que 0,5 ponto (escala 1–5)**, porque o loop é sintoma.

**Métrica principal.** Diferença pareada da nota de coerência dos juízes às cegas (filtro − oficial; insumos em
`pares_juiz.filtro_vs_oficial` e `textos_para_nota`); guardas: repetição de 4-gramas e ppl.

**Guardas.** Fallback (m=1) sem aumento >10 p.p.; ppl ≤1,3×; fração de passos em que o filtro esgota os candidatos.

**Controle pareado.** Mesmos 4 prompts (3 WikiText do E8 + 1º livre) × sementes 0/1 × 4 continuações × 64 tokens;
oficial N=2000 T=1/2 com e sem filtro; a mesma semente gera os mesmos N candidatos no 1º passo. Condições:
`oficial`, `filtro` (a+b), `filtro_emenda` (a+b+c). Se nenhum candidato sobra, usa o lote sem filtro
(`filtro_esgotado`).

**Critério de promoção (N2, M/L/XL, sobretudo XL).** Diferença pareada da repetição de 4-gramas com IC95% que exclui 0.
Entra como "conserto de coerência" só se a diferença pareada da nota dos juízes também tiver IC que exclui 0.
Guardas: fallback sem aumento >10 p.p. e ppl ≤1,3×.

**Custo.** ~6 min (carregar 30 s; 3 condições × 8 lotes × ~6 s; GPT-2).
