# bk_e8-m-64

**Objetivo.** Rodar a mesma geração do bk_e8-xl-64 para o CALM-M: 64 prompts × 4 continuações, regras 1:1, 2:2000,
2:20000 e 4:20000, 1 semente. Serve para a escada de escala M < L < XL no juiz com âncora, sob a melhor decodificação e com controle de repetição.

**Origem.** `gerar.py` é cópia byte a byte de `backlog/bk_e8-xl-64/gerar.py` (md5 9e18169068a48c9bd52d19b5c0c026fa no momento da cópia).
Aquele arquivo, por sua vez, copia `CALM_T6/experiments/e08_n_extremo/gerar.py`, e o CALM_T6 não foi alterado. Também foram copiados de lá
`prompts_320.json` (a lista do bk_T1-juiz-320, conferida por sha256 dentro do gerar.py), `confund.py`,
`montar_lote_r4.py` e `montar_pares.py`. `pares_escada.py` é novo e reúne a normalização do r4, os confundidores do
bk_T1-juiz-320/confund_lm.py e o lote do r5_D.

**O que mudou.** Nada no gerar.py. Muda só a linha de comando: `--modelo m --sementes 0`, as regras do item e 2 partes por
`--inicio 0/32 --n-prompts 32`, com `--timebox-min 110` como rede de segurança (corta prompts, nunca regras). Pesos fp32 e
cálculo em autocast bf16, iguais ao E8 histórico (`e8_{l,xl}_fp32`) e ao bk_e8-xl-64.

**Etapa 3050 (`pares_escada.py`, ~5 min).** Calcula os confundidores das gerações do M (rep4, the_the e NLL GPT-2/Pythia-1b,
bruta e dedup). Depois monta os pares cegos M×L e M×XL para cada regra, no mesmo prompt e na mesma continuação.
Por padrão há 1 continuação por prompt (64 pares por regra e comparação; `--cont-por-prompt` aumenta), mais 3+3 controles.
Os ids são canônicos, então o par M×L sai com o mesmo id no lote do bk_e8-m-64 e no do bk_e8-l-64 (deduplicar no W2).
Depende das saídas da Spark do próprio item e também das de L e XL. Quando faltar alguma, o par entra em `pendentes`.

**Custo.** Spark: estimado em ~55 min no total (M mais barato que o L) → ~28 min por parte de 32 prompts. As 2 partes são só por segurança.
3050: ~5 min (GPT-2 e Pythia-1b em fp16 sobre 1024 textos).

**Teste rápido.** M na 3050 (`--rapido`: 2 prompts, 8 tokens, regras 1:1 e 2:64) passou em 9 s. `pares_escada.py` foi testado
em CPU, com um "L" falso copiado do M e textos longos, nos dois caminhos (par descartado por ser curto e par normalizado).

**Revisor (07/12).** `pares_escada.py`: lote do nll_lote 16→4 (memória da 3050 com Pythia-1b fp16; resultado igual). A etapa 3050 só roda depois de `bin/trazer.sh` com as saídas da Spark de M, L e XL (`bk_e8-xl-64_p1/_p2`).
