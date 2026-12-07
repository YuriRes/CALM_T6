# C-confianca-antes-do-loop — rodada 1 (registrado antes de rodar, 06/12/2026)

**Pergunta.** Os loops nascem de picos de concentração dos votos da cabeça (excesso de confiança num bloco que
copia o contexto) ou de passos difusos (incerteza)?

**Ramo.** C (cabeça geradora / temperatura). **Nível.** N0 (CSVs por passo existentes). **Custo GPU.** 0 min.

**Dados.** Principal: E03 (`e03_geracao_20261205-231345{.csv,_passos.csv}`), CALM-M e CALM-L, T=1/2 com N=200
e N=2000, 4 prompts × 3 sementes × 4 continuações = 48 gerações por (modelo, N), 16 passos de 4 tokens.
`max_rep` = maior contagem de um bloco entre as N amostras do passo. O log por passo é gravado na ordem
(passo, continuação), 4 entradas por passo → alinhamento por índice. Secundário: E05 (configs "oficial"),
com `repetidas = N − distintos + 1` como medida de concentração (o E05 não gravou max_rep).
O E8 não gravou os passos por geração (só o resumo), por isso não entra.

**Definição de loop (fixada antes).** Tokens da continuação re-tokenizados com o tokenizador do CALM
(o E03 não gravou ids; a re-tokenização pode deslocar ±1 token). Um token i da continuação é "copiado" se o
4-grama que termina nele (no prompt + continuação) já apareceu antes. *Loop (principal)* = primeira sequência
de ≥8 tokens copiados consecutivos (trecho copiado de ≥11 tokens); início = i − 3 do primeiro token da
sequência; passo de entrada = início // 4. Variante *estrita*: além disso algum 4-grama aparece ≥3 vezes.
Variante *frouxa* (como em `empirismo_n0/fronteira.py`): primeiro 4-grama repetido dentro da continuação.

**Hipótese.** O loop começa num passo em que a cabeça concentra votos num bloco (indução/cópia).

**Previsão.** max_rep(passo de entrada) ≥ 3 × mediana(max_rep dos passos anteriores da mesma geração) em ≥70%
dos loops. Se max_rep na entrada ≤ mediana dos anteriores na maioria, os loops nascem da incerteza.

**Métrica principal.** Razão r = max_rep(entrada) / mediana(max_rep anteriores); por loop:
d = log max_rep(entrada) − log mediana(anteriores). Média de d e IC95% bootstrap (5.000) sobre gerações.
Exige ≥2 passos anteriores (entrada ≥ passo 2); loops que entram antes não entram na razão (reportados).

**Guardas / controle pareado.** (a) Dentro da geração: passos anteriores da mesma sequência. (b) Controle:
gerações SEM loop do mesmo (modelo, N): para cada uma, sorteia-se um passo de entrada fictício da distribuição
empírica dos passos de entrada reais do mesmo (modelo, N) (semente 0) e calcula-se a mesma d. O IC de
exp(média d) do controle deve conter 1. (c) Também d no passo seguinte à entrada (+1) e na janela [entrada,
entrada+1], para ver se o pico vem logo depois.

**Critério de promoção.** Promove para N1 (temperatura adaptativa: voltar a T=1 quando a concentração dispara)
se a diferença pareada d tiver IC95% bootstrap que exclui 0 e exp(média d) ≥ 2, com o controle (b) com IC
contendo 1; senão o efeito é tendência ao longo da geração.

**Arquivos.** `analisar.py` → `resultado_n0.json`. Usa `lacos.py` (detecção de loops, cópia idêntica à do
E-escala-local-global).
