# Diário de bordo

O que foi feito, em ordem, com as decisões e os becos sem saída. Serve para quem continuar o projeto
não repetir erros. Entradas novas vão no fim, com data. Os resultados completos estão nas
[fichas](experimentos.md).

## 05/12/2026: montagem do repositório e piloto

**Ambiente**
- O código oficial exige `transformers==4.43.0` (issue #16), que exige `tokenizers` 0.19.x. Essa
  versão não tem pacote para Python 3.13 no Windows. **Decisão:** um Python 3.11 só para o projeto,
  instalado pelo uv (`setup_env.ps1`).
- O script oficial fixa `attn_implementation="flash_attention_2"`, que não existe para Windows.
  **Decisão:** carregar as mesmas classes com atenção `sdpa`, que faz a mesma conta
  (`src/calm_t6/upstream.py`).
- O `config.json` dos checkpoints públicos aponta o `ae_path` para o servidor dos autores.
  **Decisão:** trocar pelo caminho local ao carregar.
- O código oficial entrou como submódulo git com commit fixado (`external/calm` @ 0249935). Os
  checkpoints entraram com revisões do Hugging Face fixadas (`scripts/baixar_checkpoints.py`).

**E1, BrierLM do CALM-M**
- O `eval_brier` oficial monta os logits de todas as posições de uma vez, ≈ 4 GB. Não cabe nos
  6 GB junto com o modelo. **Decisão:** decodificar em pedaços (`src/calm_t6/brier.py`). O decoder age
  bloco a bloco, então o resultado é o mesmo, conferido com `--verificar` (diferença 0,0).
- Resultado: **5,713 ± 0,058** em 10 sementes (paper: 5,72).
- **Achado:** o bootstrap dos 35 blocos dá IC 95% de [4,89; 6,58], uma incerteza do conjunto de
  teste bem maior que o ruído das sementes. Daí a regra de comparar modelos de forma pareada.
- Com block_size 1024, o BrierLM cai para 3,97 (−30%), como na issue #20.

**E1b, E1c e E1d**
- O autoencoder reconstrói 99,987% dos tokens e aguenta ruído até s ≈ 0,5 no latente, com perda
  desprezível.
- A geração do CALM-M saiu ilegível com T = 1, 1/2 e 1/3. Suspeitamos de bug no nosso uso do
  `generate()`.
  - **Teste:** comparar o estado oculto da geração com o da avaliação no mesmo contexto. Deram
    iguais, então o código está certo.
  - O diagnóstico do E1d mostrou a causa real: com N = 200, em 67% das posições as 200 amostras são
    blocos todos diferentes, e a temperatura cai para T = 1.
  - Isso também explica por que T = 1/2 e T = 1/3 geraram o mesmo texto em 4 dos 5 prompts.

**E0, brinquedos ligados ao Bishop**
- **E0.1, primeira versão** (4000 passos, 2 camadas ocultas, 8 amostras por exemplo): o gerador com
  energy score ficou subtreinado, com energy score 0,121, pior que a gaussiana (0,113). Concluir daí
  que "o energy score é pior" seria um erro de otimização, não de modelo.
  - **Decisão:** 8000 passos, 3 camadas ocultas e 16 amostras, iguais para todos os modelos.
  - Resultado: gerador β = 1 com 0,099, contra 0,097 da MDN.
- **E0.2:** a correlação de Spearman entre CE e Brier saía negativa quando as duas concordavam (uma é
  "menor é melhor", a outra "maior é melhor"). **Decisão:** calcular sobre −CE, para que ρ > 0
  signifique concordância.

**Correções ao resumo do grupo** (detalhes no README)
- Os 371M do CALM-M não incluem o autoencoder.
- Usar T ≤ 0,5 não conserta o texto.
- O BrierLM depende do block_size.
- O código oficial devolve o BrierLM em [0, 1], e o paper multiplica por 100.

**`lm_head` desamarrado**
- O `from_pretrained` do CALM inteiro carrega a matriz de saída do decoder do autoencoder como uma
  cópia separada do embedding. Os valores são iguais, mas:
  - a contagem de parâmetros saía errada (autoencoder com 141,5M em vez de 75,8M; total de 513M em
    vez de 447,6M);
  - a cópia gastava 0,26 GB de GPU.
- **Decisão:** reamarrar depois de carregar, conferindo antes que os valores são iguais.
- O E1 foi rodado de novo: os valores ficaram idênticos bloco a bloco, e o pico de memória caiu de
  3,77 para 3,51 GB.

**Repositório**
- Commits sem coautoria, a pedido do grupo. Os três primeiros commits locais foram reescritos antes
  do primeiro push.
- **Registro padronizado (`src/calm_t6/registro.py`):** todo JSON passou a ter `meta` (commit,
  versões, hardware, comando) e `config` (todos os parâmetros). `requirements-lock.txt` guarda o
  ambiente exato.
- Todos os experimentos foram rodados de novo a partir do commit limpo `078f9be`, com os resultados
  no commit `1a07b68`. Os números conferem bit a bit com os anteriores: valores por semente, por
  bloco e os textos gerados.
- **Aviso para quem rodar na GPU do notebook:** uma execução do E1 caiu com
  `CUDA error: CUBLAS_STATUS_EXECUTION_FAILED`. Repetida logo depois, rodou normalmente e com os
  mesmos números. Parece uma falha transitória da GPU, que é dividida com outros programas (launchers
  de jogos e overlays). Se acontecer, feche esses programas e rode de novo; não é bug do código.
- Repositório publicado em <https://github.com/YuriRes/CALM_T6>.

## Próximas entradas

Ao continuar, registre aqui:
- a data e o que foi rodado (com o commit);
- decisões e o motivo;
- o que não funcionou e por quê.

O próximo passo planejado é o E2 ([plano](plano-de-experimentos.md)).

## 06/12/2026: E8, N extremo (Gustavo)

- Início da investigação **"por que o CALM não gera texto coerente"** (E8–E12, combinado com o Yuri para não
  colidir com E6 e E7). Evidência pública: nem o paper nem o blog mostram gerações; a única amostra do autor
  (issue #14, CALM-XL, T = 1/2) degrada depois de ~2 frases; o repositório acoliver/why-calm-doesnt-work chegou
  ao mesmo "200 de 200 blocos únicos" do E1d.
- Antes, o Gustavo explorou fora do repo regras de amostragem alternativas (o E5 do plano: temperatura por
  token e ruído da cabeça reduzido). Em teacher forcing, a votação por token atinge a acurácia do oficial com
  N = 2.000 gastando ~10× menos; na geração livre, o texto continua ilegível. Decisão sobre trazer isso ao repo:
  pendente.
- **E8:** novo módulo `src/calm_t6/temperatura.py`, a regra oficial do `temperature_sampling` com as N amostras
  da cabeça oficial sorteadas em pedaços (com N = 20.000 e 4 continuações, o código oficial montaria ≈ 80 GB de
  logits) e diagnóstico por passo.
- O CALM-L em fp32 não cabe numa RTX 3050 de 4 GB (falta de memória mesmo com lote 1). **Decisão:** CALM-L com
  pesos bf16 só como checagem de escala, registrado no JSON e na ficha.
- Ficha e hipótese escritas antes de rodar; código commitado antes da execução, conforme as convenções.

## 06/12/2026: E8, resultados (Gustavo)

- Execução com o repositório limpo (commit 23eaa40), 91 min numa RTX 3050 Laptop 4 GB, pico de 2,96 GB.
- Com N = 20.000 a temperatura atua em ~100% dos passos e o texto do CALM-M fica **gramatical, mas sem conteúdo**
  (genérico, repetitivo, com rodapés da Wikipédia). A perplexidade GPT-2 cai de 1.197 (N = 200) para 25,6 (humano:
  21,8), em parte por repetição. Custo: 1,8 tokens/s, ~460× mais lento que T = 1.
- **CALM-L cancelado** antes de rodar (decisão: focar no CALM-M); a ficha registra.
- Detalhe operacional: a figura foi gerada à mão (`figuras.py`) porque a etapa do L e a das figuras foram canceladas
  juntas no script de execução.
- Próximo: referência discreta (Pythia-410M) com os mesmos prompts e métricas, para separar "problema do CALM" de
  "comportamento normal de um modelo deste tamanho".

## 07/12/2026: E8 com o CALM-L e o CALM-XL (Gustavo)

- O CALM-L e o CALM-XL rodaram numa DGX Spark (GB10), em fp32, com as mesmas regras e sementes do M e o
  repositório limpo no commit 23eaa40 (L 29 min, XL 32 min). Isso substitui o L em bf16 que tinha sido cancelado.
- Única edição nos arquivos de resultado: o prefixo pessoal do caminho de saída foi retirado do `comando`.
- Resultado: com a escala, a temperatura atua com N menor (fallback com N = 2.000: 26% → 15% → 8%) e a
  perplexidade cai mais rápido (127 → 30 → 17), mas o texto continua genérico, com erros factuais e repetição alta
  com T ≤ 1/3. O "the the" cai com a escala.

## 07/12/2026: E2, comparação pareada (Gustavo)

- As avaliações rodaram numa DGX Spark (GB10) em 06/12, com o `avaliar_brierlm.py` sem mudança no commit 23eaa40:
  CALM-M com 840 sementes (aproveitando a GPU ociosa entre outros trabalhos), CALM-L e CALM-XL com as sementes 1 a 10.
- Novo `experiments/e02_barras_de_erro/comparar.py`, só de análise: bootstrap pareado dos blocos, com o controle de
  blocos independentes.
- Resultado: pareado, o IC da diferença L − M é [+0,77; +0,96], 13× mais estreito que o não pareado, que inclui o
  zero. As diferenças do paper se reproduzem dentro de 0,03. Com 840 sementes, o ruído de Monte Carlo é ±0,055.
- As sementes 1 a 10 do M dão 5,664 na Spark e 5,713 na 4050: o sorteio não é igual bit a bit entre GPUs. Por isso
  só se pareiam execuções da mesma máquina.
- Falta a curva BrierLM × block_size do plano.

## 07/12/2026: E9, investigação de coerência (Gustavo)

- Entre 06/12 à tarde e 07/12 de manhã, um laço automático investigou **por que o CALM não gera texto coerente**, em 5
  rodadas e 68 itens. Cada item teve a hipótese registrada antes de rodar (`PLANO.md`), controle pareado, juízes Claude cegos e
  validação adversarial. Rodou fora do repositório, com a biblioteca `calm_t6` no commit 23eaa40 (DGX Spark para o CALM;
  RTX 3050 e CPU do Linux para referências, brinquedos e N0).
- Conclusão: o déficit está na distribuição do modelo, não na busca (Pythia-410m T = 1 vence o CALM-XL T = 1 por 59-0-1 com
  2 juízes, e vence o XL com voto N = 20.000). As amostras são combinações implausíveis de palavras válidas desde o 1º bloco;
  não é bug, temperatura nem acúmulo. Nenhuma intervenção chegou a N2. Síntese em
  [investigacao-coerencia.md](investigacao-coerencia.md); ficha em [experimentos.md](experimentos.md#e9-investigação-de-coerência).
- **O que entrou no repositório** (branch `gustavo/e9-coerencia`, em 3 commits: código, resultados, leitura):
  - `experiments/e09_coerencia/`: o código como executado, os `PLANO.md`, carteiras, análises, linhas de fila, julgamentos com
    gabarito e as pastas de validação citadas nos relatórios;
  - `results/e09_coerencia/`: os JSONs da Spark e da 3050 com os nomes originais, e as saídas de N0 em `n0/`;
  - os `RELATORIO.md` das rodadas, o `ESTADO_LACO.md` (correções pós-validação, que prevalecem) e o `CONTEXTO.md` (método).
- **Decisões:**
  - Ficaram fora do git os JSONs > 5 MB (7, incluindo um de 163 MB do backlog), as cabeças e tensores `.pt` e os `.npy`/`.npz`.
    `results/e09_coerencia/MANIFESTO_fora_do_git.md` traz nome, tamanho, sha256 e máquina de cada um.
  - Também ficaram fora: saídas de teste (`_saida_teste*`, `_teste*`), caches (Hugging Face, `__pycache__`, `_cache_*`), backups,
    entradas de texto > 1 MB, a orquestração dependente das máquinas (`bin/`, `.sh` da fila, logs da fila) e `decisivo/`.
  - Pastas com `_` inicial que só têm evidência (análises, validações, revisões e gabaritos dos juízes) entraram sem o `_`.
  - As saídas de N0 que estavam junto do código dos itens foram para `results/e09_coerencia/n0/`, para manter "código em
    `experiments/`, resultados em `results/`".
  - **Sanitização:** os caminhos absolutos das duas máquinas viraram `<RAIZ_SPARK>` e `<RAIZ_LINUX>` (e `<DISCO_LINUX>` e
    `<USUARIO_SPARK>` em 2 casos cada). Fora isso, nenhum conteúdo foi editado. O README da pasta registra as trocas e a
    lista das pastas renomeadas.
- **Cuidado de registro:** os commits vieram depois da execução. O registro prévio está no texto dos `PLANO.md` (data no
  cabeçalho); a hora de modificação dos arquivos não serve de prova.
- **Em andamento:** `decisivo/` (leitura discreta treinada sobre o backbone congelado do CALM-M contra a mesma leitura sobre a
  Pythia-410m) e o backlog de ampliação de amostra (7 itens; só `bk_T1-juiz-320` e `bk_vazamento-cabeca-decoder-escala`
  têm resultado, ainda sem análise, e `bk_cobertura-escala-3000` tem só parte da referência LM).

## 08/12/2026: E10, experimento decisivo (Gustavo)

- Entre 07/12 às 11h e 08/12 de manhã rodou o experimento decisivo, a continuação do E9. A pergunta: **(A)** a cabeça não
  expressa o que o backbone sabe, ou **(B)** o h do CALM é pobre? Uma leitura de h direto para tokens foi treinada sobre o
  backbone congelado do CALM-M e, com a mesma receita, sobre a Pythia-410m (controle positivo), e avaliada em texto inédito
  de 2026. Cada versão entrou no `PLANO.md` como adendo gravado antes de rodar. Tudo rodou numa DGX Spark, fora do
  repositório, com a biblioteca `calm_t6` no commit 23eaa40 (≈ 15 h de GPU da v2 à v6).
- **Resultado até a v6:**
  - a v2 e a v3 (leitura autorregressiva) tiveram o controle positivo reprovado (C = 2,00 e 1,84) e ficaram exploratórias;
  - v4, v4b, v5 e v6 (sondas lineares por posição) dão **intermediário**;
  - em k = 1 o gap é robusto (≥ +2,3 bits/token) e a âncora treinável não o explica;
  - em k = 2..4 o gap encolhe a cada melhoria da sonda (até +0,08 a +0,18 na v6) e, por byte, empata;
  - o julgamento cego exploratório 9a preferiu a leitura fraca do CALM à cabeça oficial (0,86 e 0,97 nos 2 juízes), com as notas
    absolutas no piso.
- **O que entrou no repositório** (branch `gustavo/e10-decisivo`, em 3 commits: código, resultados, leitura):
  `experiments/e10_decisivo/` (código como executado, PLANO inteiro com os Adendos 1 a 9 e 9a, LEIAME, notas, julgamento
  9a, scripts e metadados do conjunto inédito), `results/e10_decisivo/` (os `dec_*.json`) e o relatório.
- **Decisões:**
  - **v7 fora:** está em andamento; os `*_v7.py` e a `fila_dec_v7.txt` entram depois, num PR próprio. O PLANO e o LEIAME
    entram inteiros, com o Adendo 9, porque são registro prévio.
  - **`dados_ineditos/textos.jsonl` fora:** são 205 textos de terceiros (notícias de The Conversation, Global Voices, Grist,
    KFF Health News, mais Wikipedia e Wikinews), com licenças de terceiros. Foi para o manifesto com sha256. Entraram o
    `manifesto.json` (fontes, URLs, datas e sha256 por documento), o `prompts.json` e os scripts que recriam o conjunto.
  - Também ficaram fora `_saida_teste/`, os downloads brutos, `__pycache__`, a leitura `.pt` da v2, o checkpoint de retomada
    e `dec_dados/*.npy` (no manifesto).
  - **Sanitização:** caminhos como `<RAIZ_SPARK>` e `<RAIZ_LINUX>`; o e-mail de contato do User-Agent do `baixar.py` virou
    `<EMAIL_CONTATO>`. Fora isso, nada foi editado.
  - Commits sem coautoria, pela regra do grupo.
- **Em andamento:** a v7 (Adendo 9: leitura com decoder pré-treinado, com piso sem h e teto com contexto).

## 08/12/2026: E9, análise do backlog (Gustavo)

- `bk_sensibilidade-ES-escala` (922 posições, M, L e XL) e `bk_cobertura-escala-3000` (3.000 posições novas) terminaram na
  Spark depois do snapshot do E9. As análises N0 rodaram pelo próprio repositório (scripts do E9 sem mudança, repositório
  limpo), e os números saíram idênticos aos de um ensaio feito antes fora do repositório.
- **Sensibilidade:** confirma nos três modelos o achado exploratório da R4. Por ponto de acerto por token perdido, distorcer
  as marginais custa ao energy score de 8 a 22× mais que destruir a combinação dos tokens, e isso não muda com a escala.
- **Cobertura:** confirma "mesma massa, metade da cobertura" (Pythia/XL 2,35) e mostra M < L < XL. A previsão de déficit
  maior no 1º token falhou: o déficit cresce do token 1 ao 4.
- **Correção:** a parte 3 da referência LM da cobertura (`_lm3`) e as gerações `bk_e8-xl-64` já existiam em 07/12 e ficaram
  de fora do E9 por engano. A `_lm3` entra agora; as gerações do E8 com 64 prompts vão para a ampliação do E8.
- Seguem sem análise: `bk_T1-juiz-320` e `bk_vazamento-cabeca-decoder-escala`.

## 08/12/2026: E8, ampliação para 64 prompts (Gustavo)

- As gerações do E8 com 64 prompts (backlog do E9: `bk_e8-{l,xl}-64`) entraram em `results/e08_n_extremo/ampliacao_64/`,
  com o agregador novo `experiments/e08_n_extremo/ampliacao_64.py`.
- O padrão do E8 se mantém: com N = 20.000 a temperatura atua em ~100% dos passos e a ppl GPT-2 fica abaixo da do texto
  humano (L 16,7, XL 13,3 contra 29,3); com T = 1/4 cai mais, por repetição. O XL fica à frente do L em todas as regras.
- O CALM-M (`bk_e8-m-64`) ainda está rodando na Spark e entra quando terminar.

## 08/12/2026: E10, v7 com decoder pré-treinado (Gustavo)

- A v7 do experimento decisivo trocou a leitura do zero por um LM pré-treinado no mesmo tokenizer do CALM (Llama-3.2-1B
  congelado, LoRA e h como prefixo) e passou a medir F, a fração do caminho entre a leitura sem h (piso) e o Llama completo com
  contexto (teto) que o h do CALM-M entrega. Rodaram a v7 (2.000 passos), a v7L (corrida longa até o platô, complemento 3), o
  braço Llama (o vetor do próprio Llama pela mesma leitura) e os julgamentos cegos das gerações da v7 e da v7L (complemento 4).
  Tudo na DGX Spark, fora do repositório, com a biblioteca no commit 23eaa40 (≈ 4,5 h de GPU).
- **Resultado:** intermediário pelo critério registrado. F_calm = 0,627 [0,621; 0,633] na v7L (platô), logo abaixo da Pythia-70m
  (0,656); a Pythia-410m tem 0,887. O mesmo h com a leitura gera texto preferido ao da cabeça oficial em 97–100% (v7) e 98–100%
  (v7L) dos pares, mas ainda perde para a Pythia em ~91%. O vetor do Llama, pela mesma leitura, dá F = 0,745 (ainda melhorando):
  a diferença −0,140 não qualifica.
- **Decisões:**
  - Os scripts da v7 e o PLANO entraram nas versões anteriores ao complemento 6, guardadas pelo orquestrador em
    `_saida_teste/v7/antes_complemento6/`. Foram essas que rodaram; as cópias atuais já trazem o complemento 6 (CALM-L e CALM-XL),
    que ainda não rodou e entra num PR próprio, com a `fila_dec_v7L_escala.txt`.
  - O PLANO ganhou os complementos 3, 4 e 5, marcados "ANTES" de rodar ou de julgar. Uma linha antiga foi editada no laço (o
    horário do complemento 2, de 10:40 para ~10:12); a ficha registra. O `LEIAME.md` não mudou desde o PR anterior.
  - Ficou fora a corrida longa da referência (`dec_leit7L_llama`, `dec_aval_v7L_llama`), ainda rodando; entra num complemento. A
    fila dela entrou, como registro do comando. Nenhum `.pt` da v7 está na cópia local (o manifesto registra).
  - Ao conferir o quadro do orquestrador, a frase "parte da lacuna é do formato" ficou "do formato e da própria leitura": no 1º
    token, a leitura sobre o vetor do Llama fica 0,78 bit atrás do Llama completo.
  - Commits sem coautoria.
- **Em andamento:** a referência longa do Llama e o complemento 6 (a mesma leitura sobre o CALM-L e o CALM-XL).

## 08/12/2026: E8, CALM-M com 64 prompts (Gustavo)

- O `bk_e8-m-64` terminou na Spark (as duas partes, com a ppl GPT-2) e entrou na ampliação do E8; o resumo foi regerado
  pelo `ampliacao_64.py`, sem mudança no código.
- Com N = 20.000, M 21,0, L 16,7 e XL 13,3 de ppl GPT-2 (humano 29,3): a escada M > L > XL aparece em todas as regras com
  temperatura, e o "the the" cai com a escala (1,97 → 0,76 → 0,39 por 100 palavras).

## 08/12/2026: regras de amostragem (E5) e o K do autoencoder (E13 e E13b) (Yuri)

**Integração com o trabalho do Gustavo**
- O E5 e o estudo do K foram feitos num clone que não tinha os 26 commits do Gustavo (E2, E8–E10). O estudo do K
  nasceu com os nomes provisórios **E8 e E8b**, que colidiam com a faixa E8–E12 reservada à investigação de coerência.
  **Decisão:** renumerar para **E13** (o K do autoencoder) e **E13b** (o K e a temperatura). As propostas novas
  ficaram com E14–E16.
- Ao ler o E9, duas ideias do nosso plano saíram da lista por já estarem cobertas: o filtro pela confiança do
  decoder (≈ B-reprojecao-ciclo) e o acerto por posição com texto deslocado (≈ B-intrabloco, A-fase-grade). O E9 também
  testou o medoide e o centróide com juízes cegos (não melhoram a coerência), o que entra na leitura do E5.
- **Registro:** as rodadas de 08/12 foram feitas **antes** de commitar o código e com os nomes provisórios (pastas
  `experiments/e08_k_autoencoder/`, `results/e08_k_autoencoder/`, `checkpoints/e08/`). O código deste commit é o
  mesmo, só com os nomes trocados. Para seguir a regra do grupo, o E5, o E13b e a avaliação do E13 rodam de novo
  com o repositório limpo; os resultados entram num commit separado.

**E5**
- As regras novas ficaram em `src/calm_t6/amostragem.py`, com um laço de geração próprio. Antes de medir, conferimos
  que ele reproduz o `generate()` oficial token a token, com a mesma semente (T = 1 e lote T = 1/2; 6 de 6 idênticos).
- **Avaliação:** o BrierLM só vale para T = 1, então a qualidade foi medida por um juiz externo (Qwen2.5-0.5B) e sempre
  ao lado de repetição e diversidade. Sem isso, a "média das amostras", que só repete "the the the", pareceria a
  melhor regra (PPL 7, abaixo do texto humano).
- **Beco:** o documento 28 do WikiText-103 (teste) tem só 34 tokens. A primeira rodada caiu nele, e documentos curtos
  passaram a ser pulados.
- **Diagnóstico:** na primeira versão, o efeito do ruído igual para todo contexto podia ser só o ruído do alvo do VAE
  (z = μ + σ·ε). Acrescentamos a variância do posterior nos blocos verdadeiros para comparar: 16,6 contra 46,5, então
  o efeito é real.
- Baixados o Qwen2.5-0.5B (juiz) e o Pythia-410M (referência discreta), com revisões fixadas em
  `scripts/baixar_checkpoints.py` (`juiz`, `pythia`).

**E13 (pedido do grupo: testar outros K)**
- O paper varia K só no sistema completo. Não existe backbone público com K ≠ 4, e treinar um é inviável no
  notebook. **Decisão:** estudar o K onde ele age diretamente, no autoencoder (a mesma receita para todo K, partindo
  do oficial). O efeito na temperatura fica com o E13b, que usa um LM discreto como distribuição "perfeita" dos blocos.
- Dados de treino: WikiText-103 (treino, raw, por documento), revisão fixada em `calm_t6.data.WIKITEXT_TREINO`,
  tokenizado em cache (`data/cache/`, fora do git).
- **Conferido no paper** (HTML do arXiv, v1):
  - K ∈ {1, 2, 4, 8} com latente l = 32K (§7.1);
  - K = 2 custa quase metade com pouca perda, e K = 8 perde mais (§7.2);
  - a reconstrução por K não é mostrada;
  - "escalar o ruído da cabeça" aparece só como trabalho futuro (§8).

  O E13 mantém l = 128 para todo K, de propósito: isola "mais tokens no mesmo vetor".
- **Conferido no repositório oficial:** nenhuma issue treina outro K. A #20 (de um terceiro) estuda quantização com
  d_z = 128 e K ∈ {4, 8, 16}. Nenhuma issue mede latência real nem fala do [PAD] no fim do prompt.
- **Beco (E13b):** a primeira rodada (pesos fp32 com autocast, lotes de 100) passou dos 6 GB da GPU. O Windows não dá
  erro nesse caso: passa o excesso para a memória compartilhada (3,2 GB de RAM via PCIe), e tudo fica ~12× mais lento.
  Foram 4 h 17 min sem terminar, até interrompermos.
  - **Como notar:** contador `\GPU Process Memory(*)\Shared Usage` no PowerShell.
  - **Correção:** pesos bf16, lotes de 50 e `torch.cuda.set_per_process_memory_fraction(0.8)` nos scripts do E13,
    que passam a dar OOM em vez de vazar. A rodada nova levou 44 min.
- **Treino do E13:** 1000 passos de 16 384 tokens por K, a ~17 mil tokens/s depois do aquecimento (o lm_head de 128k
  palavras domina). São ~17 min por K, em sequência: K = 4 (controle), 2, 8, 16, 1 e 3. No passo 1000, K = 8 e K = 16
  ainda melhoravam. Por isso entra uma rodada extra de K = 8 com 3000 passos (`--rotulo _longo`), com o repositório
  limpo.
- A opção `--rotulo` e o padrão `--passos 1000` foram acrescentados ao `treinar_ae.py` durante a varredura. Isso não
  mudou nenhuma rodada, porque todas passaram `--passos 1000` e nenhuma usou rótulo.

**Rodada limpa e K = 8 com 3000 passos** (noite de 08/12)
- Com o código no commit cb0db49 e o repositório limpo, rodaram de novo a avaliação do E13, o E13b e o E5 (gerar,
  julgar, diagnóstico). Os números saíram **idênticos** aos da rodada provisória, bit a bit; só os tempos mudaram.
- Nessa rodada, outro programa usava a GPU ao mesmo tempo, e tudo levou ~2× mais (E5: 43 min para gerar, contra 22;
  E13b: 61 min, contra 44). As fichas trazem os tempos dos JSON e avisam disso.
- **K = 8 com 3000 passos** (limpo, 100,7 min a ~8 mil tokens/s): os 1000 primeiros passos repetem a rodada curta bit a
  bit. No teste, 99,771% por token e 98,3% dos blocos inteiros (eram 99,095% e 93,4%); com s = 0,5, 97,7% (K = 4:
  99,8%); com s = 1,0, 49,7%, um pouco abaixo dos 54,1% da rodada curta. Parte da queda de K = 8 era orçamento, mas,
  mesmo vendo 1,5× os blocos do K = 4, ele fica atrás.
- Resultados no commit f7b55e3 (gerados no cb0db49).

## 09/12/2026: E10 concluído, referência longa, escala e conferência humana (Gustavo)

- Na noite de 08 para 09/12 terminaram as últimas corridas do experimento decisivo, na DGX Spark, fora do repositório, com a
  biblioteca no commit 23eaa40 (≈ 5,8 h de GPU): a referência longa do Llama (complemento 5) e a mesma leitura da v7L sobre o h
  do CALM-L e do CALM-XL (complemento 6), mais os julgamentos cegos das gerações do L e do XL. O job da Spark se encerrou
  sozinho. Com isso, o E10 passa a **concluído**.
- **Resultado:** o veredito pelo critério registrado continua intermediário. A referência longa dá F_llama = 0,775 [0,769; 0,780]
  (o nível da Pythia-160m), e F_calm(v7L) − F_llama = −0,148 não qualifica. Na escala, F_M 0,627 < F_L 0,666 < F_XL 0,719 <
  F_llama 0,775: o h melhora com o tamanho, mas o XL fica 0,056 abaixo do Llama, na fronteira da margem de 0,05, sem atingi-la.
  Em texto, só o XL se distingue do M (0,66 [0,57; 0,74]; o L empata, 0,52), e todos perdem para a Pythia-410m.
- **Conferência humana pela turma** (formulário on-line, textos em tradução literal para o português): parcial, com 15
  respostas e 60 julgamentos, sem o bloco 2. Leitura × cabeça oficial 16–1 (0,94 [0,73; 0,99]); leitura × Pythia 6–12 (0,33
  [0,16; 0,56]), menos severo que os juízes (0,08–0,09); controles corretos. Recalculei tudo a partir das respostas e do mapa
  com `experiments/e10_decisivo/conferencia_humana/analisar.py`; os números batem com o registro do laço.
- **Decisões:**
  - Os scripts da v7 passam à versão do complemento 6, que rodou o L, o XL e a referência longa; a versão que rodou a v7, a v7L e o
    braço Llama de 2.000 passos fica no histórico do git. A diferença é só a do complemento 6.
  - **Conferência humana sem dados pessoais:** do mapa saíram o identificador do formulário, os links e os identificadores das
    perguntas (trocados por chaves `bNpM`); das respostas saíram a hora de envio e qualquer identificação, e a data de coleta
    ficou só como data. O formulário ficou na conta pessoal do Gustavo, e o link não vai para o repositório.
  - Ficaram fora os lotes `bk_e8-{l,m}-64_x` (pares montados, não julgados), `_saida_teste/` e os caches. Nenhum `.pt` dessas
    corridas está na cópia local (o manifesto registra).
  - As partes do Yuri (E5, E13, E13b e as propostas E14 a E16) não foram tocadas; só a ficha, as linhas e a seção do E10 mudaram.
  - Commits sem coautoria.
