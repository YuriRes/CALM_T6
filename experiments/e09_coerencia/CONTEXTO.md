# Laço de investigação do CALM — contexto para todos os agentes (rodada 1, 06/12/2026)

## Objetivo
Descobrir POR QUE o CALM (Shao et al., arXiv 2510.27688; checkpoints públicos M/L/XL) não gera texto
coerente, e o que melhora isso, testando hipóteses em TODA a pipeline, das mais baratas às mais caras.
Prazo: investigação até ter 08/12; slides 09/12; apresentação 10/12.

## O que já se sabe (ler os relatórios antes de propor)
- E01 (`experimentos/E01-autoencoder-ruido/RELATORIO.md`): autoencoder reconstrói 99,99%; margem ~1,5σ de ruído em z, queda abrupta depois.
- E02/E03: geração ilegível com T=1; temperatura não atua em ~80% dos passos com N=200 (fallback); N=2000 dá frases gramaticais sem sentido a ~45x o custo.
- E04/E05 (`experimentos/E04-amostragem-teacher-forcing/`, `E05-amostragem-geracao/`): métodos A (votação por token) e B (ruído encolhido) igualam a acurácia do oficial N=2000 em teacher forcing com ~10x menos custo, mas não viram texto coerente.
- E8 (N extremo; M em `experimentos/CALM_T6/results/e08_n_extremo/geracao_m.json`, L e XL em `experimentos/_spark/calm-fila/e8_{l,xl}_fp32.json`; figura `experimentos/_spark/figuras/e8_n_extremo_m_l_xl.png`):
  fallback→0 com N=20.000; ppl GPT-2 cai e fica ABAIXO do humano (21,8) por repetição; texto gramatical mas sem coerência;
  qualidade satura em N≈2000 (XL) / 5000 (L); "the the" cai ~5x de M para XL; T baixo → loops. Mais provável: limite do modelo depois do platô.
  O bloco mais votado tem só ~0,3–1% de N: ainda não vimos o "modo" verdadeiro.
- BrierLM (protocolo oficial, block_size 8192): M 5,699±0,055 (840 sementes), L 6,528±0,034, XL 8,450±0,071 (10 sementes).
- Guia da investigação: `experimentos/INVESTIGACAO-coerencia.md` (E06–E11 planejados); evidência pública: `literature/notes/geracao-texto-calm.md`.
- Repositório do grupo (Yuri): `experimentos/CALM_T6` — biblioteca `calm_t6` (upstream, data, brier, temperatura, registro), fichas em `docs/experimentos.md`, plano em `docs/plano-de-experimentos.md`. NÃO alterar arquivos versionados dele, NÃO commitar, NÃO dar push.

## Ramos (toda a pipeline)
A entrada/dados (formato do prompt, artefatos do WikiText "@-@", corte em múltiplos de 4 tokens, BOS, contexto) ·
B autoencoder (decodificação, re-projeção z→tokens→z, fronteira entre blocos) · C cabeça geradora (ruído, temperatura, energy score) ·
D amostrador/decodificação (método A, densidade em z, medoide, penalidade de repetição latente, proibir blocos repetidos) ·
E backbone/escala (M/L/XL, contexto) · F treino (fine-tune só da cabeça, CE pelo decoder, CALMs de brinquedo) ·
G avaliação (métrica de coerência que não seja enganada por repetição; teste "busca × modelo": p(texto humano) vs p(texto degenerado)).

## Níveis de custo
N0 sem GPU (minutos): análise de JSONs existentes, leitura de código/issues, caça a bugs, validação de métrica.
N1 ≤10 min de GPU na Spark (inferência, poucos prompts, CALM-M). N2 30–60 min (vencedores do N1 em M/L/XL, ~50 prompts).
N3 horas (treino pequeno: cabeça, brinquedos) e N4 (LoRA/autoencoder) SÓ com aprovação do Gustavo — não implementar nesta rodada.

## Regras (obrigatórias)
- Hipótese registrada ANTES de rodar, em `PLANO.md` na pasta do experimento: pergunta, ramo, nível, hipótese e previsão
  numérica, métrica principal, métricas de guarda, controle pareado (mesmos prompts/sementes), critério de promoção, custo estimado.
- Uma mudança por vez, com controle e barras de erro (sementes/prompts). Todo resultado em JSON com metadados
  (use `calm_t6.registro.metadados` / `salvar_json` quando fizer sentido) — números do relatório só saem de JSON.
- Exploração obrigatória: todo ramo aberto recebe ≥1 hipótese barata por rodada; nenhum ramo >40% da GPU da rodada.
- Coerência é julgada por subagentes Claude às cegas (no workflow de julgamento), não por ppl GPT-2 sozinha.

## Onde e como
- Linux (`ssh linux`): projeto `<RAIZ_LINUX>`. Código NOVO só em `experimentos/_laco/rodada1/<id>/`.
  Ambiente do CALM_T6 no Linux: `experimentos/CALM_T6/.venv/bin/python` (Python 3.11, torch 2.5.1+cu124, transformers 4.43; `import calm_t6` funciona).
  GPU do Linux (RTX 3050, 4 GB): só teste rápido (≤2 min, CALM-M, 1 prompt) e só se `nvidia-smi` mostrar a GPU livre. Nunca matar processos de outros.
  Disco: use só `<DISCO_LINUX>` (o disco do sistema vive cheio).
- Spark (GB10, 1 GPU, job flex 4217 até seg 08/12 12:05): área `P=<RAIZ_SPARK>`;
  cópia do CALM_T6 em `$P/CALM_T6` (checkpoints M, L, XL e autoencoder em `$P/CALM_T6/checkpoints/`), código do laço em `$P/_laco` (após sincronizar).
  Auxiliares (no Linux): `experimentos/_laco/bin/spark.sh "cmd"` (shell no login; NUNCA python no login), `bin/sincronizar.sh` (copia `_laco` para a Spark),
  `bin/trazer.sh` (traz `$P/saidas/calm-fila` para `experimentos/_spark/calm-fila`).
- Fila da GPU (só o orquestrador enfileira): `$P/ctl/fila_calm.txt`, linhas `<id>|<comando>`; o comando roda em `$P/CALM_T6` com
  `PYTHONUSERBASE=$P/pyuser/calm-t6` (transformers 4.43 + torch 2.14 da imagem, GB10) e deve gravar em `"$SAIDA/<id>..."` (SAIDA=`$P/saidas/calm-fila`).
  Ex.: `r1_a1|python3 $P/_laco/rodada1/a1/rodar.py --saida "$SAIDA/r1_a1.json"`. O cache de disco é liberado antes de cada item.
- Custos medidos na Spark: carregar M ~30 s, XL ~60 s; BrierLM M ~5 s/semente; E8: geração com N=20.000 ~42–47 s (L/XL), N=2000 ~5 s.

---
## RODADA 2 (06/12/2026, noite) — LER TAMBÉM `experimentos/_laco/rodada1/RELATORIO.md`
- Código novo da rodada 2 em `experimentos/_laco/rodada2/<id>/`; ids de fila com prefixo `r2_`; caminhos na Spark: `<RAIZ_SPARK>/_laco/rodada2/<id>/`.
- A carteira de partida é a seção 6 do RELATORIO da rodada 1 (exploração obrigatória, teto 40% de GPU por ramo, ~45–60 min de GPU no total).
- Experimento novo pedido pelo Gustavo (ramo C/F, "H-sonda-cabeca"): com o backbone CONGELADO, extrair pares (h, z) — h = estado oculto do backbone, z = média do encoder
  do autoencoder para o próximo bloco — num conjunto de TREINO separado da avaliação (nunca o WikiText-103 teste usado no BrierLM; ex.: WikiText-103 train
  baixado no nó de computação, que tem internet) e treinar sondas h→z de capacidade crescente: linear (ridge), MLP, e cabeça geradora maior (mesmo energy
  score da cabeça oficial, 2–4× mais parâmetros), avaliando num conjunto separado: R² da média, energy score e acurácia de decodificação do bloco
  (argmax do decoder de amostras/médias), comparando com a cabeça OFICIAL nas mesmas posições. Pergunta: uma cabeça maior extrai mais do MESMO h?
  Se sim → gargalo na cabeça; se não → limite no próprio h. Treino pequeno e curto (minutos na Spark), aprovado pelo Gustavo.
- Juiz: escolha forçada pareada às cegas (subagentes Claude) e âncora intermediária (Pythia-410m) para escapar do piso.
- N3 (fine-tune da cabeça ES+λ·CE no CALM-M) e N4: NÃO implementar; só propor com base nos N0 B-ruido-z-mi e F-brinquedo-ES-vs-CE e na H-sonda.

---
## MODO NOTURNO (a partir de 06/12 23:40; autorizado pelo Gustavo) — vale para rodadas 3, 4, 5…
- Rodadas autônomas em sequência: Workflow 1 (3 proponentes: engenharia, teoria, empirismo → seletor → implementadores → revisores) e Workflow 2
  (juiz cego Claude → analistas → validadores adversariais → crítico de completude → sintetizador). Princípios da proposta original valem À RISCA:
  exploração obrigatória (todo ramo aberto ≥1 hipótese barata), teto 40% da GPU por ramo, promoção só com efeito pareado (IC exclui 0) + validação
  adversarial + guardas, congelar (não abandonar) ramo com 2 rodadas sem nada, hipótese registrada antes, uma mudança por vez.
- Níveis permitidos à noite: N0, N1, N2. N3/N4 e novo job de 2 dias: NÃO implementar — deixar proposta pronta para o Gustavo decidir de manhã.
- Máquinas: (1) Spark/GB10 via fila_calm.txt (prefixo rN_); (2) RTX 3050 do Linux via fila `experimentos/_laco/fila3050/fila.txt`
  (linhas <id>|<cmd>; roda em experimentos/_laco com $PY = python do CALM_T6 e $SAIDA = _laco/fila3050/saidas; ≤3 GB VRAM: GPT-2/Pythia-410m,
  brinquedos, pontuações; timeout 40 min; a 3050 já travou uma vez — nada de CALM-L/XL nela); (3) CPU do Linux para N0; (4) o Mac só orquestra.
  O implementador indica a máquina de cada item no campo comando (prefixo "spark:" ou "3050:"); só o orquestrador enfileira.
- Estado do laço (rodadas, decisões, ramos congelados): `experimentos/_laco/ESTADO_LACO.md` — ler antes de propor.

---
## ATUALIZAÇÃO 06/12 ~23:55 — Gustavo autorizou N3 (fine-tuning) e "o que mais for importante testar"; laço independente
- N3 LIBERADO: fine-tune da cabeça e/ou objetivo (ex.: ES + λ·CE pelo decoder) no CALM-M, sondas maiores, CALMs de brinquedo, etc. N4 (LoRA no backbone,
  novo treino do autoencoder) também pode, se a evidência das rodadas justificar e couber no tempo de GPU (job 4217 até 08/12 12:05).
- Treinos na Spark: cada item de fila ≤ 2 h; checkpoints intermediários em $T (temporário) e o final pequeno em $SAIDA (cota: < 10 GB por rodada);
  sempre com controle pareado (ex.: mesma quantidade de passos com ES puro) e avaliação no protocolo (BrierLM, teacher forcing, juiz cego) contra a cabeça oficial.
- Os demais princípios continuam: exploração obrigatória em todo ramo aberto (o N3 não pode monopolizar a rodada: itens baratos de outros ramos rodam na
  3050/CPU em paralelo), promoção só com efeito pareado + validação adversarial + guardas, crítico de completude, hipótese registrada antes.
