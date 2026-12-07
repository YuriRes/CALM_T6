# r2 E-cascata-controle — plano (registrado antes de rodar, 06/12/2026)

**Pergunta.** A concentração ×~2500 da cabeça no contexto gerado (r1_E-cascata: +7,84 [+4,06; +11,10] em log(colisão)
no passo 16, M) vem de cópia de blocos repetidos ou de autoconsistência (a cabeça reconhece o próprio estilo)?

**Ramo:** E (backbone/contexto). **Nível:** N1 (só CALM-M, ~5 min de GPU).

**Hipótese.** Autoconsistência: a concentração aparece também em contexto gerado pelo CALM sem loop, e não em texto
fluente de outro modelo (Pythia).

**Previsão numérica (registrada).**
- Padrão "autoconsistência": contexto CALM T=1 sem loop − humano ≥ +2 em log(colisão) no passo 16, com IC95% excluindo 0,
  e contexto Pythia − humano com |Δ| < 1.
- Padrão "cópia": humano com 2 blocos repetidos inseridos − humano ≥ +3, e CALM T=1 sem loop com IC contendo 0.
- Minha aposta: autoconsistência (é a hipótese do item).

**Métrica principal.** log(colisão) no passo 16, diferença pareada contra o contexto humano do mesmo prompt (média das
sementes por prompt), IC95% por bootstrap sobre prompts. Junto: entropia plug-in e log(número de blocos distintos), média
dos passos 13–16, versão sem loop e colisão nas primeiras 1000 amostras (comparável ao r1).

**Contextos (64 tokens = 16 blocos depois do prompt).**
1. `humano` — continuação real;
2. `humano_rep2` — humano com 2 blocos repetidos inseridos (cópia do bloco 3 na posição 6 e do bloco 9 na posição 12; o resto
   desliza; 16 blocos);
3. `humano_loop` — auxiliar (controle positivo forte de cópia): blocos 1–8 humanos + cópia dos blocos 1–8;
4. `calm_t1_semloop` — CALM-M T=1 filtrado sem loop: amostragem por rejeição (o 1º de 64 candidatos que não cria 4-grama já
   visto nem duplicação adjacente no bloco), sementes 0/1;
5. `pythia_t05` — Pythia-410m a T=0,5 (sem top-k/top-p, EOS suprimido) a partir do texto do prompt, retokenizado no CALM
   (64 primeiros tokens), sementes 0/1. Gerado DENTRO do item, nos mesmos prompts (o G-ancora-pythia usa outros prompts),
   o que elimina a dependência de execução;
6. `calm_t05` — CALM-M T=1/2 N=2000 regra oficial, com loops (réplica do r1), sementes 0/1.

**Controle pareado.** Os mesmos 10 prompts do r1 (documentos 0, 3, 6, ... do WikiText-103 teste, 128 tokens com BOS).
Medição com N = 2000 amostras da cabeça (era 1000 no r1, para baixar a fração no piso) e o MESMO ruído (semente 777) em todos
os contextos e passos.

**Critério de decisão.** Decide o mecanismo (vai para os slides e orienta o D-penalidade) quando um dos dois padrões se
cumpre com IC. Guardas: fração no piso de colisão ≤ 40% em cada contexto no passo 16 (era 60% no humano com N=1000);
as três métricas concordam em sinal (log colisão ↑, entropia ↓, distintos ↓). Se Pythia tiver muito loop (rep ≥ 0,25),
relato também sem loop.

**Custo.** ~5 min de GPU: Pythia (download ~0,9 GB no nó, geração 20 × 96 tokens), carga M 30 s, gerações (2 × 2 sementes),
medida 9 contextos-semente × 16 passos × 10 prompts × 2000 = 2,9 M decodificações.

**Dependências.** Nenhuma de execução (Pythia gerado aqui). Conceitual: G-ancora-pythia (mesmo modelo e temperatura).
