# r5_F-beta-real-pile — plano (registrado ANTES de rodar, 07/12/2026, rodada 5)

**Ramo:** F. **Nível:** N1 (treino curto, CONDICIONAL). **Máquinas:** Spark (treino + amostras + cobertura + guardas) e 3050
(pontuação reversa Pythia-1b + veredito). Lacuna 2ii da R4. Escolhas do implementador marcadas "(impl.)".

## Condição de execução
Só roda se o r5_F-beta-pequeno-16k cumprir (1) 3 sementes + encolhimento e (2) ruído 8 sem perder ≥ 50% (campo
`resultados.veredito` começando com "PASSA" no JSON final dele). O rodar.py confere isso sozinho (`--condicao`); se a
condição falhar ou o arquivo não existir na Spark, grava `veredito: nao_aplicavel` e sai sem usar GPU (~10 s).
**O orquestrador precisa rodar `bin/sincronizar.sh` depois que o JSON final do F-beta-pequeno existir** (ele vai junto em
`_laco/fila3050/saidas/`), ou simplesmente não enfileirar este item se o veredito lá não for PASSA.

## Pergunta
Se o ganho de β pequeno no brinquedo for robusto e transferível, uma continuação curta da cabeça oficial do CALM-M com ES β=0,25
melhora a precisão reversa (amostras menos implausíveis) sem perder cobertura, contra β=1 nos mesmos passos e dados?
Dados = Pile (shard partial-train/0000, não visto pela cabeça), para não repetir o artefato de domínio do r4_F-dominio.

## Previsões (registradas)
- Vazamento reverso β=0,25 − β=1 ≥ +3 nats/bloco com IC>0 nas 60 posições abertas (média das diferenças pareadas das
  medianas por posição, bootstrap por documento).
- Razão de cobertura n=128 (β=0,25 / β=1) com IC contendo ou excedendo 1 (IC superior ≥ 1).
- Se o ganho for < 1 nat/bloco, o N3-β fica sem base.

## Braços e controle
- (a) oficial sem treino (referência); (b) β=1 e (c) β=0,25: cópias da oficial, 2000 passos, lr 1e-5, lote 512, 8 amostras de
  treino, 100 alvos ruidosos, AdamW (0,9; 0,95), wd 0,1, clip 1, aquecimento 100, autocast bf16 no treino, semente 0.
  O gerador de lotes e ruído é semeado igual nos dois braços (mesmos lotes, mesmo ruído). Só β muda.
- Perda β: 2·E‖X−y‖^β − E_{i≠j}‖X_i−X_j‖^β (β=1 chama a perda oficial reimplementada do r4, idêntica).
- Paridade do C-subtreino: Δforward oficial × nosso laço < 1% (`checagem_forward_oficial`) e hash das três cabeças no passo 0
  idêntico. Curva de validação (ES β=1 e β=0,25 no Pile val, 11 pontos) registrada para os dois braços.

## Avaliação (fp32; mesmo ruído para as 3 cabeças em cada posição)
1. **Vazamento reverso**: as 60 posições abertas do controle do validador da R4 (`posicoes_c.json`, estrato "aberta", cauda
   reproduzível, `default_rng(1).choice(…, 60)`); 64 amostras por cabeça, argmax do decoder. Pontuação na 3050 com Pythia-1b
   (fp16), mesma função `pontuar_blocos` do r4_C-vazamento-reverso; mediana por posição (≥ 8 válidas). (impl.) O laço de
   pontuação é o do r4 (o do r5_C-vazamento-cabecas é do mesmo pontuador; se ele for validado antes, a 3050 pode reusar
   os blocos gravados aqui).
2. **Cobertura n=128**: 610 posições holdout do r4_E-cobertura (hash conferido), N = 1024 amostras por posição e cabeça;
   cobertura = 1 − C(N−k,128)/C(N,128) por posição; razão de somas, bootstrap por documento (2000).
3. **Guardas**: ES e BrierLM aproximado (`avaliar`/`comparar` do r4) no WikiText teste (posicoes_wikitext(por_doc=8)) e no
   holdout do Pile (125 docs × 4), β=0,25 contra β=1 e cada braço contra a oficial.

## Métrica principal
Δ pareado de log p reverso (Pythia-1b, nats/bloco) β=0,25 − β=1. Guarda principal: razão de cobertura n=128.

## Critério de promoção
Se Δ ≥ +3 nats com IC>0, cobertura sem perda (IC superior da razão ≥ 1), BrierLM sem piora > 2% e ES sem piora > 1% (nos dois
conjuntos), vira a proposta N3-β (1–2 h) para o Gustavo, com juiz de 2 juízes. Guardas: paridade no passo 0; curva de
validação registrada; checkpoints finais em $SAIDA (2 cabeças do M, bem < 10 GB; tamanho gravado em `checkpoints_gb`).

## Custo
Spark ~15 min (estimativa acima dos 10 do seletor): Pile + extração ~3 min; 2 × 2000 passos ~4 min cada (0,13 s/passo medido
no r4_C-subtreino); avaliação ~3 min (3 cabeças × [60×64 + 610×1024 + ~490×512 + 500×512 amostras]). 3050: ~3 min (Pythia-1b,
60 posições × 3 × 64 blocos).

## Fila (2 linhas, a 2ª depende da 1ª e de `bin/trazer.sh`)
`spark:r5_F-beta-real-pile|python3 <RAIZ_SPARK>/_laco/rodada5/r5_F-beta-real-pile/rodar.py --condicao <RAIZ_SPARK>/_laco/fila3050/saidas/r5_F-beta-pequeno-16k.json --saida "$SAIDA/r5_F-beta-real-pile.json"`
`3050:r5_F-beta-real-pile_pont|$PY rodada5/r5_F-beta-real-pile/pontuar.py --spark ../_spark/calm-fila/r5_F-beta-real-pile.json --saida "$SAIDA/r5_F-beta-real-pile_pont.json"`

## Teste rápido (3050, 07/12; --rapido --forcar: 24 docs, 20 passos, 4 posições de vazamento, 2 docs de cobertura)
29 s; paridade OK (Δforward 0,0; hash das 3 cabeças no passo 0 idêntico, dc16089b…); curva de validação gravada; checkpoints
2 × 0,11 GB; pico 3,32 GB (fp32 do M inteiro na 3050 — só teste; o item real roda na Spark). pontuar.py rodou sobre a saída
rápida (Pythia-1b; mediana do bloco verdadeiro −14,1 contra −35,5 das cabeças, como no r4). Gate da condição testado: arquivo
ausente → nao_aplicavel; veredito PASSA → roda.

## Revisão (revisor G4, rodada 5; código não alterado, md5 rodar.py 42388ccf… igual no Linux e na Spark)
- Enfileirar a linha spark: SÓ depois que o JSON final do r5_F-beta-pequeno-16k existir com veredito PASSA e bin/sincronizar.sh
  tiver rodado (sincronizar copia fila3050/saidas; o padrão excluído é "*/_saida*"). A fila da Spark não espera a da 3050:
  enfileirado antes, o item grava nao_aplicavel e se perde. Se o veredito não for PASSA, não enfileirar nenhuma das 2 linhas.
- Poder: com lr 1e-5 e 2k passos a cabeça pode quase não se mover; um Δ < 1 nat só significa "sem base" se a curva de validação
  mostrar que o braço β=0,25 de fato melhorou o próprio ES β=0,25 em relação ao braço β=1 (ler validacao_es_beta1_beta025
  antes de declarar "N3-β sem base"; se não se moveu, o resultado é inconclusivo, não negativo).
- Precisão reversa sobe também por colapso da nuvem; a guarda contra isso é a cobertura n=128 (e distintos_* por posição).

## EXECUÇÃO FORÇADA (07/12 ~10:45) — decisão explícita do Gustavo
A condição registrada (r5_F-beta-pequeno-16k = PASSA) NÃO foi cumprida: transferência para razão ruído/latente 0,5 perdeu 86% do ganho
(14% [8; 21]), critério era perder <50%. O Gustavo decidiu rodar o teste no Pile mesmo assim. Roda com --forcar, saída separada
(r5_F-beta-real-pile_forcado). Qualquer resultado deve ser reportado como "contra o critério pré-registrado"; não promove sozinho.
Previsão honesta do orquestrador antes de rodar: ganho de vazamento reverso β=0,25−β=1 < +1 nat/bloco (efeito nulo), dado o brinquedo.
