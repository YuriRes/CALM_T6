# r5_E-sonda-softmax-v2 — o bloco é lido linearmente de h? (sonda softmax redesenhada, lacuna 1)

*Rodada 5 · ramo E · nível N1 (Spark, CALM-M, ~10 min com timebox) · registrado em 07/12/2026 ANTES da execução.
Redesenho do r4_E-sonda-softmax-em-h segundo a revisão do G1 (R4). Escolhas do implementador marcadas "(impl.)".*

## Pergunta
Com o backbone congelado, uma sonda LINEAR softmax lê de h (estado oculto que alimenta a cabeça) a probabilidade do
próximo bloco melhor do que a pipeline oficial cabeça + decoder? Se sim (bem melhor), o gargalo está no caminho latente
(cabeça/objetivo/AE) e o N4 "LoRA no backbone" perde base; se não, o bloco não é lido linearmente de h (o que é coerente
com R² ridge 0,118 ≈ oficial 0,110, mas NÃO prova "limite em h": uma leitura não linear pode extrair mais).

## O que mudou em relação à R4 (motivos do revisor)
1. Principal em escala linear, **sem piso**: E[p(bloco verdadeiro)] da sonda / E[p̂] da cabeça oficial (p̂ = acc_bloco com
   N = 2000, estimador não viesado de p; `r3_C-calibracao-orcamento-M.json`, mesmas 1959 posições).
2. CE em k = 1 contra a Pythia-410m **só nas posições alinhadas** (fronteira de token da Pythia nas duas pontas do token 1).
3. **Convergência exigida**: CE de validação (100 docs do WikiText-103 train, fora do treino) avaliada a cada 250 passos;
   convergiu quando o melhor valor melhora < 0,005 nat/token em 3 avaliações seguidas. Sem convergência dentro do timebox,
   o item é **inconclusivo** (não "limite em h").
4. Veredito negativo escrito como "não lido linearmente de h".

## Sonda (impl.)
logits_k = (W_k ẑ + b_k) Eᵀ + c, k = 1..4; ẑ = h padronizado (média/desvio do treino); E = `embed_tokens` do CALM-M congelado
(saída atada; uma matriz livre H×V por k teria 131M parâmetros); c compartilhado, iniciado no log-unigrama do treino.
p_sonda(bloco) = Π_k p_k(t_k) (fatorada por posição: limite inferior do que um leitor linear com dependência intra-bloco daria;
declarado). AdamW lr 1e-3 (aquecimento 100), lote 1024, autocast bf16 no treino, avaliação em fp32; guarda o estado de
melhor CE de validação. Timebox da sonda real 5 min.

## Dados
Treino: WikiText-103 **train** (3000 docs × 512 tokens Llama, ~381 mil pares (h, bloco); divisão por documento do H-sonda,
excluindo títulos e textos do teste). Validação (convergência): 100 docs do train fora do treino. Avaliação: as 1959 posições
do WikiText-103 teste (`posicoes_wikitext(por_doc=32)`), as mesmas do p̂ oficial. Vazamento conferido (`checar_vazamento`).

## Limiares e previsões (registrados antes)
- **R_p** = E[p_sonda(bloco)] / E[p̂_CALM(bloco)] (razão de médias nas 1959 posições, IC95% por bootstrap por documento).
- **Δ_k1** = CE_sonda(k=1) − CE_Pythia(k=1), nats, só posições alinhadas, IC por documento.
- **"Latente"**: R_p ≥ 2 com IC inferior > 1 **e** Δ_k1 ≤ +0,7 nat (IC superior < +1,5).
- **"Não lido linearmente de h"**: R_p ≤ 1 com IC superior < 2 **e** Δ_k1 ≥ +1,5 nat (IC inferior > +0,7).
- Uma das duas métricas em cada lado: **misto** (registrar qual). Qualquer outra combinação: **intermediário**.
- **Previsão central**: "não lido linearmente de h".
- Secundárias: R_p sem as 20 posições de maior p̂ (cauda pesada: 20 posições somam 70% de Σp̂ no M) e só nas posições com p̂ > 0;
  média por token mean_k p_sonda,k(t_k) contra acc_tok do CALM (média das 4 posições); E[p] da Pythia no bloco (posições
  alinhadas no início e no fim do bloco); CE por k = 1..4.

## Controle e guardas
- **Placebo**: a mesma sonda treinada com os rótulos (blocos) embaralhados entre posições (permutação fixa, semente 99),
  mesmos passos da real (teto de 2,5 min). Deve cair ao nível do acaso: CE_k1 de teste do placebo ≥ CE_k1 da sonda só-viés
  (log-unigrama, sem h) − 0,1 nat, e E[p] do placebo ≤ 1,5 × E[p] da só-viés. Senão o item é **inválido**.
- Convergência (acima); curva de validação gravada.
- Mesmas posições de avaliação para sonda, cabeça oficial e Pythia; backbone congelado; treino separado do teste
  (nenhum documento do teste no treino, `vazamento` no JSON).
- p̂ oficial em fp32 (r3_C), N = 2000; sonda avaliada em fp32.

## Critério de promoção
Diagnóstico que decide se o N4 LoRA no backbone ganha ou perde base. Promove se o veredito sair com IC excluindo o limiar
oposto (embutido nas definições acima), com convergência atingida, placebo ao nível do acaso e sem vazamento.

## Custo
Spark: dados + carga ~1 min, extração ~1 min, Pythia ~1 min, sonda real ≤ 5 min, placebo ≤ 2,5 min, avaliação ~0,5 min:
≤ ~11 min (estimado; o item da carteira previa 6). Teste rápido na CPU do Linux (`--rapido`).

## Comando (fila Spark)
`spark:r5_E-sonda-softmax-v2|python3 <RAIZ_SPARK>/_laco/rodada5/r5_E-sonda-softmax-v2/rodar.py --parquet <RAIZ_SPARK>/_laco/rodada2/H-sonda-cabeca/dados_wikitext/wikitext-103-raw-v1-train.parquet --calm-json "$SAIDA/r3_C-calibracao-orcamento-M.json" --saida "$SAIDA/r5_E-sonda-softmax-v2.json"`

---
## Nota do revisor G3 (R5, 07/12)
- Alinhamento h↔bloco conferido: estados_ocultos devolve L/K−1 estados e os blocos são ids[:, 1:] (mesmo nº de linhas); teste em h[j−1] → bloco j.
- Vazamento 0 no teste rápido; arquivos com sha256 igual no Linux e na Spark; parquet e r3_C-calibracao-orcamento-M.json presentes em $SAIDA.
- Ressalvas: (a) o placebo tem timebox de 2,5 min contra 5 da real, então pode parar com MENOS passos que a real. Isso o deixa mais fraco
  e facilita "placebo ao acaso"; o JSON grava os passos dos dois, e o analista deve conferir. (b) A velocidade no GB10 não foi medida
  (estimativa ~0,1–0,2 s/passo → 1.500–3.000 passos em 5 min), então "inconclusivo" é um desfecho plausível. (c) Custo de 11 min contra 6 na carteira:
  o ramo E soma ~16 min nesta rodada (sonda 11 + escala 1 Spark + 4 na 3050). O orquestrador deve conferir o teto de 40%.
- Aprovado.
