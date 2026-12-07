# G-busca-x-modelo-v2: busca × modelo redesenhado, com estimador sem piso, em M/L/XL

*Rodada 2 do laço. Ramo G, nível N2. Registrado em 06/12/2026, antes de executar.
Código derivado de rodada1/G-busca-x-modelo/rodar.py.*

## Pergunta
O CALM concentra massa no texto humano mais do que no próprio ruído T=1? A pergunta é relativa: ele separa
humano de T=1 tanto quanto um LM discreto separa os mesmos textos? Na rodada 1, a diferença humano − T=1 deu
−0,19 [−0,97; 0,33] nat/tok no CALM-M e +3,8 / +4,7 no GPT-2 / Pythia. Só que o estimador de frequência
punha ~38% dos tokens no piso log(1/4000).

## Hipótese
Se o limite é do modelo, o CALM separa humano de T=1 muito menos que um LM discreto, nas três escalas, mesmo
com um estimador sem piso.

## Previsão (numérica)
- **"Modelo"**: R = Δ_CALM(humano − T=1) / Δ_LM(humano − T=1) < 1/3 em M, L e XL, com o limite superior do
  IC95% < 0,5. Δ_LM é a média de GPT-2 124M e Pythia-410m.
- **"Busca"**: R ≥ 2/3 em pelo menos uma escala.
- **Inconclusivo**: entre os dois.
- **Secundárias**:
  - Sanidade do estimador: humano − embaralhado no CALM ≥ 1/2 do mesmo Δ nos LMs.
  - Se a escala ajudar, R cresce com a escala (R_XL − R_M > 0).
  - Autopreferência: o sinal de PLL(Pythia T=0,5) − PLL(humano) concorda entre CALM e GPT-2 em ≥ 70% dos
    prompts.

## Métrica principal
Diferença pareada de log-verossimilhança, humano − T=1, com T=1 = média de 3 sementes. O estimador é
Rao-Blackwell (`rb_comum.py`):

p̂(t_k) = (1/N) Σ_i softmax(decoder(z_i))[k, t_k], com N = 2000 amostras da cabeça e ruído comum por passo.

- R usa nat **por caractere**: soma dos log p da continuação dividida pelo nº de caracteres do texto
  decodificado. Isso alinha os tokenizadores do CALM e dos LMs (é o "alinhamento por caractere"). O por token
  também é relatado.
- IC95% por bootstrap sobre prompts. O IC de R vem de bootstrap pareado: os mesmos prompts reamostrados no
  numerador (CALM) e no denominador (LMs).

## Controle (pareado)
- **Prompts**: documentos do WikiText-103 teste na ordem (d % 3, d). Os 20 primeiros são exatamente os 20 da
  rodada 1 (0, 3, …, 57). O teste tem só 60 documentos, por isso a ordem continua em 1, 4, … Cada prompt usa
  os 128 primeiros tokens, **sem BOS**.
  - *Desvio registrado*: o item pedia "com BOS", mas o tokenizador do CALM não põe BOS sozinho. A rodada 1, que
    dizia "com BOS", na verdade rodou sem BOS. Mantemos sem BOS: os 20 primeiros prompts ficam idênticos aos da
    rodada 1 e o texto Pythia T=0,5 (já gerado) bate com o prompt. A rodada 1 (A-prompt-limpo) não viu efeito
    do BOS.
- **Mesmas candidatas em M/L/XL** (64 tokens = 16 blocos):
  - humano, nas sementes de ruído S e S';
  - T1_s0, T1_s1 e T1_s2: T=1 da própria escala, generate() oficial, sementes 0/1/2;
  - embaralhado: blocos humanos com permutação fixa;
  - pythia_T05: de G-ancora-pythia, retokenizada no CALM e cortada em 64 tokens.
  - *Retirados*: o loop (não entra em nenhuma previsão nova) e a geração N=20000 (era autoconsistência).
- **Números aleatórios comuns**: um tensor de ruído por passo, igual para todas as candidatas e prompts.
- **Referência GPT-2 e Pythia-410m** (`rodar_lm.py`): CPU no Linux, depois do JSON da Spark, nos mesmos
  textos decodificados (como na rodada 1). Só os tokens da continuação são pontuados, condicionados ao
  prompt decodificado.

## Guardas
1. Fração de tokens com p̂_RB < 1/(2N) ≤ 10%, relatada por candidata. Na rodada 1, o estimador de frequência
   tinha 38% no piso.
2. humano(S) − humano(S'): IC contém 0.
3. Embaralhado abaixo do humano, com IC que exclui 0 nas três escalas.
4. Sensibilidade, só em M: 10 prompts, N=20000, humano e T1_s0. Spearman por prompt entre N=2000 e N=20000
   (Δ humano − T1_s0) ≥ 0,9, e |ΔR| < 0,1.
5. O estimador de frequência com piso também é relatado, nas mesmas amostras, para comparar com a rodada 1.

## Critério de promoção
A conclusão "limite do modelo" vai para os slides se R < 1/3 nas três escalas, com IC superior < 0,5, e
todas as guardas passarem.

## Custo e redução registrada
Na rodada 1, cada pontuação (16 blocos × N=2000) levou 0,93 s na Spark (130 s / 140). O RB acrescenta
log-softmax e gather sobre V=128k (estimativa: ~1,2 s por pontuação).

- Com 50 prompts × 7 pontuações × 3 escalas = 1050 pontuações, seriam ~21 min, mais cargas e sensibilidade:
  ~27 min, acima de 13 min.
- **Pela regra registrada no item, o padrão passa a 32 prompts** (`--prompts 32`), mantendo o desenho:
  32 × 7 × ~1,2 s ≈ 4,5 min por escala.
- Por item: M ≈ 4,5 + 0,5 (carga) + 4 (sensibilidade: 20 pontuações × 10) ≈ 9 min; L ≈ 5,5 min; XL ≈ 6 min.
  **Total estimado ≈ 20 min.**
- O tempo real por pontuação fica gravado em `resumo.tempos_s.por_pontuacao`. Se M passar de 1,5 s por
  pontuação, L e XL podem rodar com `--prompts 24`.
- A geração T=1 (3 sementes, lote) custa segundos.

## Dependências
G-ancora-pythia (`../G-ancora-pythia/pythia_T05_gv2.json`, sincronizado junto). Sem esse arquivo, o script
roda sem a candidata pythia_T05 e avisa. A referência LM roda em CPU depois dos 3 JSONs.

## Arquivos
- `rodar.py` (Spark, um item por escala);
- `rb_comum.py` (estimador RB, cópia idêntica em A-fase-grade);
- `rodar_lm.py` (Linux, CPU, calcula R e as guardas que dependem dos LMs).


## Nota do revisor (rodada 2, antes da fila)
- O "RB" estima E_z[softmax(decoder(z))[t]], não E_z[1(argmax = t)], que é a probabilidade sob a geração oficial
  (argmax). É uma grandeza suavizada, comparável entre candidatas, mas não é a Rao-Blackwellização do estimador da
  rodada 1. Ver docstring de `rb_comum.py`.
- Guarda (1): com esse estimador, tokens abaixo de 1/(2N) são probabilidades pequenas de verdade, não piso. O teste
  rápido sugere que ela vai falhar. Ela fica como registrada (impede a promoção), mas a validade numérica do
  estimador é testada de fato pela guarda (4) (N=2000 contra N=20000). Ler os dois juntos.
- São 8 pontuações por prompt (7 candidatas + humano_S2), não 7: ~5 min por escala com 32 prompts; total ~22 min.
  Somado ao G-ancora (~5 min), o ramo G fica perto de 27 min. Se isso passar de 40% da GPU da rodada, rodar L e XL
  com `--prompts 24` (registrado aqui antes de rodar).
