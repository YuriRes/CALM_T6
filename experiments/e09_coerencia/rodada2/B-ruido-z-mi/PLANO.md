# B-ruido-z-mi — z verdadeiro + ruído reproduz a razão de MI 0,31?

*Rodada 2 do laço · ramo B (autoencoder) · nível N0 (CPU no Linux, só autoencoder) · registrado em 06/12/2026, antes de qualquer execução.*

## Pergunta
A falta de dependência entre as 4 posições do bloco nas amostras da cabeça (razão de excesso de MI por pares
0,314 [0,254; 0,381] da referência, r1_C) vem só de z ruidoso (~3,4σ) decodificado posição a posição pelo
decoder, ou a cabeça gera "pontes entre modos"?

## Desenho
Para cada uma das **227 posições do r1_C que têm referência** (mesmas posições: `posicoes_wikitext(por_doc=5)`,
classe = último token antes do bloco com ≥ 2000 ocorrências no WikiText-103 de treino):
1. sorteiam-se **2000 blocos reais** do treino que seguem o mesmo token anterior (o mesmo desenho da referência
   do r1_C; semente fixa por posição) — é a "distribuição verdadeira" R da posição;
2. cada bloco é codificado pelo encoder do autoencoder (μ, σ por dimensão) e recebe ruído gaussiano isotrópico
   na unidade σ do E01: z = μ + k·σ⊙ε, com ε ~ N(0, I) **igual em todos os níveis** (ruído pareado);
3. z é decodificado por argmax (decoder oficial, fp32) → blocos D_k;
4. excesso de MI por pares e excesso de TC (Miller-Madow, sobre o controle de colunas permutadas) com
   `medidas.py` (cópia de rodada1/C-quimeras-pmi), em D_k e em R, com o MESMO N e as mesmas amostras-fonte.

Razão do nível k = Σ_pos excesso_MI(D_k) / Σ_pos excesso_MI(R) (a mesma estatística de razão-de-somas do r1_C).

Níveis: k ∈ {0; 0,5; 1,5; 3,4; σ*}. σ* = nível em que a acurácia por token de D contra o bloco-fonte iguala a
acurácia por token das amostras da cabeça (r1_F, a = 1) **nas mesmas 227 posições = 0,107**; σ* é escolhido
num piloto separado (as 30 primeiras posições da ordem embaralhada, N = 200, k ∈ {3; 3,4; 4; 4,5; 5; 5,5; 6; 7},
interpolação linear de acc em k) e registrado em `piloto_sigma.json` antes da execução principal.

**Custo de CPU (medido: ~200 decodificações/s com 12 threads)** obriga a um recorte em N, registrado agora:
* k = 3,4 e k = σ* (os níveis que decidem): **N = 2000** (o mesmo N do r1_C);
* k = 0; 0,5; 1,5 (sanidade e monotonicidade): **N = 500** (as 500 primeiras amostras-fonte).
* A curva monotônica é comparada toda em N = 500 (os níveis 3,4 e σ* também são medidos nas suas 500
  primeiras amostras). A referência é sempre recalculada no MESMO N de cada comparação.
* Comparação com a cabeça: 0,314 (r1_C, N = 2000, referência de 5 sorteios); e, pareado em N = 500, a razão
  da cabeça excesso_CALM(N=500) / excesso_R(N=500) com os mesmos blocos-fonte desta rodada.

## Hipóteses e previsões (numéricas, registradas antes)
* **"dispersão + decoder"** (H_d): razão a 3,4σ ∈ [0,20; 0,45] com IC95% contendo 0,314; razão a 0σ ≥ 0,9;
  queda monotônica em 0 / 0,5 / 1,5 / 3,4σ; razão em σ* com IC contendo 0,314.
* **"cabeça"** (H_c): razão ≥ 0,6 a 3,4σ e em σ*.

## Métrica principal
Razão de excesso de MI por pares D_k / R em k = σ* e k = 3,4 (N = 2000), IC95% por bootstrap sobre posições
(10.000 reamostras); IC por documento relatado como secundário. TC (excesso) relatada junto.

## Guardas
* razão a 0σ ≥ 0,9 (sanidade da medida e do autoencoder);
* acurácia por token em σ* dentro de ±10% de 0,107 (0,096–0,118) na execução principal;
* mesmo N entre D e R em toda razão; excesso de MI de R > 0 (IC exclui 0).

## Controle pareado
Mesmas posições, mesmos blocos-fonte e o mesmo ε em todos os níveis; a referência R é exatamente o conjunto de
blocos que gerou D (D_0 ≈ R por construção). Diferenças entre níveis por bootstrap pareado sobre posições.

## Critério de promoção (decide a leitura do C-quimeras-escala e do pedido de N3)
* IC da razão em σ* contém 0,314 e exclui 0,6 → leitura **"dispersão/decoder"**: um termo de CE que puxe as
  amostras para dentro da margem ataca a causa.
* Razão em σ* ≥ 0,6 → leitura **"cabeça"**.
* Outro resultado (p. ex. razão em σ* bem abaixo de 0,2, ou entre 0,45 e 0,6) → inconclusivo, relatado como tal.
* Só vale se as guardas passarem.

## Ressalvas registradas antes
* A acurácia da cabeça (0,107) é contra o bloco VERDADEIRO do texto de teste e mistura a incerteza da
  distribuição condicional com o erro de amostragem; aqui a acurácia é contra o bloco-fonte e mede só o ruído.
  σ* iguala a perda de identidade por token, não a geometria da nuvem.
* Ruído isotrópico não é a forma da nuvem da cabeça (que fica a 3,4σ com acc 0,107, enquanto o E01 dá 55% de
  acc a 3σ): a cabeça erra em direções que trocam o bloco. Por isso σ* (≈ 5σ esperado) é o teste justo, e 3,4σ
  é o teste de "mesma distância".
* A referência condiciona só no token anterior (como no r1_C).

## Custo
0 min de GPU. CPU: piloto ~4 min; principal ≈ 227 × (3×500 + 2×2000) ≈ 1,25 M decodificações ≈ 100 min.
Resultado em `resultado_n0.json` (gravado de forma incremental). Dependências: nenhuma.

## Adendo 1 (06/12/2026, ~21h, depois do piloto e ANTES da execução principal; nenhuma razão foi vista)
* A CPU do Linux ficou saturada por outros processos do laço (load average 38–66, memória livre ~0) e caiu a
  ~40 decodificações/s: a execução principal (≈ 1,25 M decodificações) levaria ~8 h. A RTX 3050 não está
  disponível (`torch.cuda`: "No CUDA GPUs are available"). Por isso a **execução principal vai para a GPU da
  Spark** (custo estimado ~2 min de GPU: o r1_C fez 1,24 M decodificações em ~90 s), com o MESMO desenho, níveis,
  N e sementes registrados acima. O desenho continua "só autoencoder" (o backbone e a cabeça não são carregados).
* Para a Spark não precisar do treino tokenizado (~600 MB), os 2000 blocos-fonte de cada uma das 227 posições
  foram exportados no Linux (`fontes/fontes.npz`, sementes idênticas às do código) junto com os valores da cabeça
  por posição (r1_C, r1_F) e a referência do r1 (`fontes/fontes_meta.json`).
* σ* vem do piloto em CPU (`piloto_sigma.json`), já concluído; é passado explicitamente na linha da fila.

## Adendo 2 (06/12/2026, ~22h, registrado DEPOIS da execução — o que de fato rodou)
* O Linux reiniciou às ~21h58 (a execução preliminar em CPU, `resultado_n0_cpu40.json`, parou em 20 posições;
  fica só como checagem). Depois do reinício a RTX 3050 voltou a ser vista pelo torch e ficou livre (CPU também).
* Execução N0 que vale: **RTX 3050, primeiras 100 posições da ordem embaralhada fixa** (subconjunto aleatório das
  227), desenho idêntico (níveis, N, sementes, σ* = 4,82 do piloto). 134 s de parede (≈ 100 s de decodificação na
  GPU), dentro do teto de ≤ 2 min de GPU do Linux. Resultado: `resultado_n0.json`.
* As 227 posições completas ficam para a Spark (linha de fila r2_B-ruido-z-mi, ~2 min de GPU), como confirmação.
