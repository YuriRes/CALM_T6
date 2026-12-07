# G-ancora-pythia: âncora intermediária Pythia-410m e pares de escolha forçada

*Rodada 2 do laço. Ramo G (avaliação), nível N0 (CPU no Linux) mais um item curto na fila (~3 min de GPU).
Registrado em 06/12/2026, antes de executar. Aqui só se PREPARAM textos e pares. O julgamento fica para o
próximo workflow.*

## Pergunta
Um LM discreto de ~400M (Pythia-410m) fica entre o humano e o CALM na coerência julgada? Se ficar, ele dá
escala à nota ~1,4 do CALM e tira o juiz do piso (lacunas 1 e 7 do relatório da rodada 1).

## Hipótese e previsão (registradas para o próximo workflow)
Escolha forçada pareada, 96 palavras, ordem A/B embaralhada, 32 pares por comparação:
- humano > Pythia top-p 0,9 em ≥ 85% dos pares;
- Pythia top-p 0,9 > CALM-XL oficial (T=1/2, N=2000) em ≥ 75%;
- Pythia > CALM-M oficial em ≥ 85%;
- CALM-XL > CALM-M em ≥ 65%.
**A âncora funciona** se humano > Pythia > CALM-XL, com o IC95% de Wilson excluindo 50% nas duas comparações.

## Métrica principal
Taxa de preferência por par, com IC95% de Wilson (calculada no workflow seguinte). O produto deste item é o
arquivo de pares (`pares/pares.jsonl`), com o gabarito separado em `_chave/gabarito.json`.

## Controle (pareado)
- **Prompts: 16 do WikiText-103 teste, limpos** (`detok_wikitext` do g3_comum). São 3 da família A/B/D da
  rodada 1 (E8: docs 0, 20, 40, início do documento), os 5 do E-contexto-longo (a partir da palavra 1000) e
  8 extras (docs d%3 == 2, do fim do conjunto, fora dos prompts do G-v2).
  - *Desvio registrado*: os prompts livres da rodada 1 (livre0/livre1) ficam fora porque não têm continuação
    humana. A rodada 1 não tinha 16 prompts comuns a A/B/D/E: tinha 4 + 5.
  - Prompt = BOS + tokens do CALM até o maior múltiplo de 4 ≤ 80 cujo token seguinte começa palavra. Assim o
    corte não parte uma palavra, o que denunciaria o humano.
- **2 sementes por prompt, 32 pares por comparação.** O humano é o mesmo texto nas duas sementes.
- **Pythia-410m em CPU** (fp32), com `min_new_tokens = max_new_tokens = 200` (sem EOS precoce) e `top_k = 0`,
  em duas configurações: T=1 com top-p 0,9 (`pythia_p09`, a que entra nos pares) e T=0,5 (`pythia_T05`,
  guardada). A entrada é o texto decodificado do prompt do CALM.
- **CALM-M e CALM-XL oficiais**: T=1/2, N=2000, generate() oficial com `calm_t6.temperatura`, nos mesmos 16
  prompts × sementes 0/1, com 160 tokens.
  - *Desvio*: o pedido era 128. 160 tokens garantem ≥ 96 palavras. O CALM-M é gerado aqui também, para não
    depender dos prompts do D-centroide-medoide.
- **Pythia T=0,5 para o G-v2**: nos 50 prompts do G-busca-x-modelo-v2 (128 tokens crus, sem BOS, como o G-v2), retokenizada
  no tokenizador do CALM e cortada em 64 tokens → `pythia_T05_gv2.json`.
- **Limpeza ÚNICA** para todo texto mostrado (`montar_pares.py`):
  - destokenização WikiText (@-@, '= T =', pontuação);
  - todo espaço em branco vira um espaço;
  - corte em 96 palavras na fronteira de palavra. Se um lado tiver menos, os dois lados são cortados no
    mesmo número de palavras.
- **Ordem A/B** sorteada com semente fixa (sal `calm-r2-ancora-pares-20261206`). Ids opacos (sha256) e
  ordem global embaralhada.

## Comparações preparadas (8 conjuntos)
H-P, P-XL, P-M e XL-M saem deste item. Os outros quatro dependem de JSONs dos itens D:
- D-centroide-oficial e D-medoide-oficial (do D-centroide-medoide);
- D-pen0.5-oficial e D-pen1-oficial (do D-penalidade-latente).

Esses quatro são pareados dentro do arquivo D (`--d-arquivo`, `--d-pares nome:condA:condB`).

## Guardas
- Os dois lados de cada par têm ≥ 96 palavras ou foram cortados igualmente. A contagem de cortes vai para
  `resumo_pares.json`.
- Formatação indistinguível: zero `@`, `=`, quebra de linha, `<|`, espaço duplo e espaço antes de pontuação,
  em todas as condições (diff de caracteres especiais por condição). Caracteres não-ASCII são só relatados.
- O gabarito fica fora de `pares/`, a pasta que os juízes leem.
- O JSON tem metadados: modelo, T, top-p, semente, prompt e commit do HF.

## Critério de "pronto para julgamento"
Os 8 conjuntos com 32 pares e as guardas acima passando. Enquanto faltar o JSON da fila ou o dos itens D, os
conjuntos correspondentes ficam como `conjuntos_pendentes`.

## Custo
- CPU: Pythia ~10–20 min no Linux (é mais com a máquina carregada).
- GPU: um item de fila com M e XL (carga de 30 s + 60 s; 4 lotes × 40 passos com N=2000) ≈ 3 min.

## Dependências
Nenhuma para H-P. P-M, P-XL e XL-M dependem do item `r2_G-ancora-pythia`. Os pares D dependem de
D-centroide-medoide e D-penalidade-latente. O `pythia_T05_gv2.json` alimenta o G-busca-x-modelo-v2 (e o
E-cascata-controle).

## Arquivos
`preparar.py` (Linux, CPU), `rodar.py` (Spark), `montar_pares.py` (Linux, depois da fila) e `g3_comum.py`
(cópia de rodada1/A-prompt-limpo).


## Nota do revisor (rodada 2, antes da fila)
- Custo: pelo E8 (N=2000: ~52 tok/s no XL, 60 no L), 16 prompts × 2 sementes × 160 tokens ≈ 1,5–2 min de geração por
  modelo, mais as cargas: ~5 min no total, não 3.
- O humano é o MESMO texto nas duas sementes: em H-P, cada texto humano aparece em 2 pares. No julgamento, cada par
  deve ir para um juiz/contexto separado (ou os dois pares de um prompt não podem cair no mesmo lote), e o IC deve
  ser por prompt (cluster, n=16) além do Wilson com n=32.
