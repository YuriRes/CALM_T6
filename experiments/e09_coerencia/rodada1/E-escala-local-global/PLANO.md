# E-escala-local-global — rodada 1 (registrado antes de rodar, 06/12/2026)

**Pergunta.** A escala (M → L → XL) conserta erros locais ("the the" cai ~5x) mas transforma o contexto num
atrator de cópia (mais loops, que começam mais cedo e copiam o prompt)?

**Ramo.** E (backbone/escala). **Nível.** N0 (JSONs do E8). **Custo GPU.** 0 min.

**Dados.** E8: `CALM_T6/results/e08_n_extremo/geracao_m.json`, `_spark/calm-fila/e8_{l,xl}_fp32.json`.
Mesmos 5 prompts, sementes 0/1, 4 continuações, 8 regras (T, N), 64 tokens: 40 gerações por (modelo, regra).

**Definição de loop e fonte (fixadas antes).** Re-tokenização com o tokenizador do CALM (o JSON não guarda ids);
prompt = `prompt_efetivo`. Token i da continuação é copiado se o 4-grama que termina nele (prompt + continuação)
já apareceu antes. *Loop (principal)*: primeira sequência de ≥8 tokens copiados consecutivos; início = i − 3 do
primeiro token da sequência. *Estrita*: algum 4-grama da continuação aparece ≥3 vezes (≥2 ocorrências
anteriores). *Frouxa* (comparável a `empirismo_n0/fronteira.py`): primeiro 4-grama repetido dentro da
continuação. *Fonte do loop*: para cada 4-grama copiado do início do loop ao fim, a ocorrência MAIS ANTIGA está
inteira no prompt? Fonte = prompt se ≥50% deles vêm do prompt (variante: fonte do primeiro 4-grama copiado).

**Hipótese.** A escala melhora a precisão local e torna o contexto um atrator de cópia.

**Previsão.** XL: ≥50% dos loops com fonte no prompt; M: <30%. Início do loop anticorrelacionado com o
tamanho (M=1, L=2, XL=3) a N e T fixos: Spearman ≤ −0,3 (média dos Spearman por regra e Spearman com
início centrado por regra). Se a fonte for igual entre modelos, a escala não muda o mecanismo.

**Métrica principal.** Fração de loops com fonte no prompt, por modelo; início do loop por modelo.

**Controle pareado.** Mesmos prompts, sementes e regras nos três modelos; pareamento por (prompt, semente, regra).
Diferença pareada (XL − M) da fração por célula, IC95% bootstrap reamostrando os 5 prompts (5.000 reamostras;
com só 5 prompts o IC é grosseiro — também reportamos bootstrap sobre células (prompt, semente, regra)).

**Guardas.** O resultado se mantém (i) excluindo a regra T=1/4 e (ii) com a definição estrita (4-grama com
≥2 ocorrências anteriores).

**Critério de promoção.** Entra no slide de escala, e o filtro de candidatos (D) é priorizado no XL no N2, se a
diferença pareada (XL − M) da fração com fonte no prompt tiver IC95% bootstrap sobre prompts que exclui 0, com
as duas guardas.

**Arquivos.** `analisar.py` → `resultado_n0.json`; `lacos.py` (detecção, compartilhada por cópia com o C).
