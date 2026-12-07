# r4_F-dominio-continuacao — subtreino ou adaptação de domínio? Braço de continuação no Pile

*Rodada 4 · ramo F · nível N1 (rebaixado de N2) · Spark · registrado em 07/12/2026 ANTES de qualquer execução na Spark.
Hipótese, previsões e critério do seletor; escolhas do implementador marcadas "(impl.)". O código é uma cópia do rodar.py do
r4_C-subtreino-cabeca-M, rodado com `--modo dominio`.*

## Pergunta
Um ganho do r4_C-subtreino (continuação em WikiText) confunde "cabeça subtreinada" com "cabeça adaptada ao WikiText".
Um braço (c), continuado em pile-uncopyrighted com o mesmo lr, os mesmos passos, o mesmo número de vetores/tokens e a mesma
semente, separa as duas leituras. (a) e (b) vêm do item C; só (c) é custo novo.

## Previsões (registradas antes)
- **Domínio:** no WikiText teste, o ganho de (c) é ≤ 1/3 do de (b), e no holdout do Pile (b) não melhora (IC contém 0).
- **Subtreino:** (c) obtém ≥ 50% do ganho de (b) nos dois conjuntos, com IC > 0.
- Outra combinação: inconclusivo.

## Métricas
- **Principal:** razão de ganhos pareados (c−a)/(b−a) em acc_bloco e em lift geométrico com controle (ℓ = log C4 − log C4_emb,
  mesma definição do item C; razão de somas pareada nas posições com C4 e C4_emb > 0 nos 3 braços), no WikiText teste (1959
  posições do C-calibração) e num holdout do Pile (500 posições = 125 documentos × 4 blocos sorteados, semente 7 + índice);
  bootstrap por documento (2000), mesmas reamostras no numerador e no denominador.
- Ganho de (b) no holdout do Pile (acc_bloco e lift, IC).
- Secundárias: as comparações completas b×a e c×a nos dois conjuntos (ES, R², BrierLM aproximado, distintos).
- (impl.) O veredito usa a razão em acc_bloco; a razão em lift é reportada ao lado (a versão "lift" pode ter denominador ~0).

## Controle
(a) oficial nas mesmas posições, com o mesmo ruído e os mesmos alvos. No WikiText, (a) e (b) são lidos do JSON do item C
(`por_posicao_wikitext`, mesmo gerador por posição); reprodução checada reavaliando (a) nas 200 primeiras posições (|Δ ES| < 1e-3
e |Δ acc_bloco| < 0,01; senão INVÁLIDO). No Pile, (a), (b) e (c) são avaliados nesta execução com o mesmo ruído. Paridade
do item C como pré-condição (se o item C for INVÁLIDO, este também é).

## Dados (impl.)
`monology/pile-uncopyrighted`, conversão parquet do HF (`refs/convert/parquet`, `default/partial-train/0000.parquet`, 262 MB),
baixado NO NÓ DE COMPUTAÇÃO pelo próprio rodar.py. É o início do shard train/00, que o CALM não viu (o treino oficial do CALM
usou os shards 02–29; 00–01 foram do autoencoder), então (c) é Pile não visto pela cabeça. Lido em ordem (o Pile já vem
embaralhado): documentos com ≥ 512 tokens Llama (BOS incluso, texto cortado em 12000 caracteres) → os primeiros 4000 para
treino (≈ 508 mil vetores, igual ao (b)), 100 para validação, 125 para o holdout.
O shard de 2,9 GB com zstd não é usável (sem `zstandard` no ambiente); o parquet foi verificado no Linux em 07/12 ~04h30.

## Guardas
- Se o download/leitura do Pile falhar, NÃO trocar de corpus: grava JSON com `veredito: nao_rodou` e sai com erro.
- BrierLM (aproximado) de (c) não piora mais de 1% no WikiText.
- Mesmo número de tokens em (b) e (c) conferido no JSON (`guardas.mesmos_tokens_b_c`); passos, lote, lr, semente, aquecimento,
  docs de treino e N de avaliação copiados do JSON do item C.

## Critério de promoção
N3-s só fica justificado se a razão for ≥ 0,5 nos dois conjuntos com IC > 0 E houver validação adversarial. Se a razão for
≤ 1/3, o N3-s não é recomendado e o slide diz "adaptação de domínio".

## Custo
~10 min de Spark (treino de (c) com os passos do (b) ~7 min; download/tokenização ~1 min; avaliações: (c) no WikiText ~50 s,
(a) em 200 posições, 3 braços × 500 posições no Pile). Acima dos 8 min estimados pelo seletor. Teste rápido na 3050: 44 s
(download do parquet OK, reprodução de (a) exata, tokens b = c).

## Comando (fila Spark; DEPOIS do r4_C-subtreino-cabeca-M)
`r4_F-dominio-continuacao|python3 <RAIZ_SPARK>/_laco/rodada4/r4_F-dominio-continuacao/rodar.py --modo dominio --ref-json "$SAIDA/r4_C-subtreino-cabeca-M.json" --cabeca-b "$SAIDA/r4_C-subtreino-cabeca-M_cabeca_final.pt" --saida "$SAIDA/r4_F-dominio-continuacao.json"`

## Revisão (revisor G1, R4, antes de qualquer execução na Spark)
- Gate acrescentado no rodar.py (as duas cópias, md5 910a3088…, sincronizado na Spark): fora do `--rapido`, se o veredito do
  item C começar com "INVALIDO" ou se o ganho de acc_bloco de (b) no WikiText (`comparacoes[passos].dif_acc_bloco`) não tiver
  IC > 0, o braço (c) NÃO é treinado e o JSON sai com `veredito: nao_aplicavel` (sem denominador, a razão (c−a)/(b−a) não tem
  sentido; economiza ~10 min de GPU). Testado na CPU do Linux com a saída rápida do C (`_saida_teste/gate_revisor.json`).
- Ressalva para a análise: (b) e (c) usam o mesmo número de vetores por construção (passos × lote), então a guarda de tokens
  só confirma a configuração. O holdout do Pile vem do shard 00, que o autoencoder viu no treino (igual para os 3 braços).
