# r5_B-cabeca-vs-decoder — separar cabeça × decoder (braços posterior e recentrado, decomposição do raio, reprojeção)

*Rodada 5 · ramo B (braço f condicional: C) · nível N1 (3050, CALM-M fp32 e depois Pythia-1b fp16) · registrado em
07/12/2026 ANTES da fila. Escolhas do implementador marcadas "(impl.)".*

## Pergunta
Lacuna 4 do crítico da R4 (prioridade 1). As amostras do CALM nas posições abertas são salada de palavras válidas
(−20 nats/bloco contra a Pythia). Isso vem da LOCALIZAÇÃO da nuvem da cabeça (centro longe de μ_true), do TAMANHO
(dispersão que cruza a margem do decoder) ou da FORMA (direções em que a cabeça espalha)?

## Insumos já fixados antes de rodar
- **r5_C-alvo-modo-treino** (N0, feito): o alvo do treino (encoder em train() + autocast bf16) difere do eval fp32 por
  mediana 0,012·‖σ‖ [0,0121; 0,0125], |Δlog σ| 0,002, 0% de mudança no argmax dec(μ) → **μ_true = encoder eval fp32**.
- **r5_B-quase-acerto-hamming** (N0, feito): veredito "intermediário" nos dois modelos. Sem excesso de Hamming 1 no topo
  (E1 M 1,04 [0,96; 1,15]; XL 0,83 [0,74; 0,92]: o topo é "tudo ou nada", H=0 e H=4 acima da independência); excesso
  modesto no intermediário (M 1,25 [1,11; 1,61], XL 1,22 [1,10; 1,42]); o erro em k=4 (~70% dos H=1) é o esperado pelas
  marginais. Aberto: P(H≥3) = 0,98 (M) e 0,96 (XL). **Previsão registrada que ele fixa para este item:** a leitura
  "dispersão que cruza a margem por posição" perde força; registramos como previsão principal que **(e) fica perto de
  (c)** (a localização não explica sozinha) e que **(b) isotrópico fica melhor que (c)** (a forma/tamanho da nuvem da
  cabeça importa mais que o raio). Isso contraria parte da previsão do seletor (abaixo), que fica registrada também.
- **Dado já existente que contradiz uma previsão do seletor (declarado antes):** o r3_C-calibracao-orcamento-M (1.959
  posições, N=2.000, a mesma conta) dá mediana tr Σ_cab/tr Σ_post = 6,29 e fração de viés mediana 0,46. A previsão
  "razão em [0,7; 1,4]" deve falhar. Pela correção da R3, isso NÃO é "inflação": a nuvem preditiva deve conter a incerteza
  sobre qual bloco vem (Var(μ|h)), então tr Σ_cab ≫ tr Σ_post é esperado mesmo numa cabeça calibrada. A regra registrada
  "≥2 com IC>1,4 → dispersão excessiva" é aplicada mecanicamente, mas o analista deve lê-la com essa ressalva.
- Teste rápido (6 posições, 07/12 ~08:05) rodou o código inteiro; os números dele não entram em nenhum critério.

## Posições, amostras e pontuador
- As **60 posições abertas** do controle de métrica do r4_C (`_validacao_metrica/controle.py`: abertas com cauda
  válida, `default_rng(1)`), conferidas contra o `controle.json` salvo (aborta se não bater); sha256 do `posicoes_c.json`.
- (c) = as 64 amostras do r4_C, regeneradas com o mesmo ruído (gerador cuda semeado em 7000 + doc, forma do r4).
  Guarda: fração de blocos idênticos aos do JSON da Spark, por posição (no teste rápido deu 0,67: GB10 × 3050 não são
  bit a bit; a fronteira a partir de m_cab fica a ~0,7 de distância, então ruído numérico troca tokens). O polo (c) é
  sempre o regenerado na 3050, nunca o número da R4.
- Momentos da cabeça: N=2.000 amostras extras por posição (cuda, 70000 + 1000·doc + j): m_cab, Σ_cab.
- Pontuador: Pythia-1b fp16, `pontuar_blocos` do r4_C (validado), contexto = texto do prefixo, últimos 256 tokens com BOS;
  blocos com id especial ou vazios ficam fora (fração gravada). Mediana por posição com ≥ 8 válidos (1 para (a) e o
  verdadeiro). A Pythia só é carregada depois de liberar o CALM-M (mesmo processo, sequencial).

## Braços (64 z por posição, salvo (a); decodificados por argmax)
(a) dec(m_cab); (b) μ_true + 9,2·u, u uniforme na esfera; (b2) (impl., secundário) μ_true + N(0, tr Σ_cab/D·I);
(c) amostras da cabeça; (d) μ_true + σ_true⊙ε; (e) μ_true + (x_i − m_cab); (f) condicional: x' = m + (x−m)·√max(0,
1 − σ̄²_post,d/var_cab,d), com σ̄²_post,d = média de σ² sobre 2.000 blocos do WikiText-103 train (os mesmos do
r5_C-alvo-modo-treino; não usa o bloco verdadeiro, então é implementável); (f_iso) régua: m + (x−m)·s̄, s̄ = média sobre
d do fator de (f) na posição.

## Métricas
- **Principal**: log p reverso (nats/bloco), mediana por posição; diferenças pareadas (e)−(c), (d)−verdadeiro, (b)−(c),
  (b2)−(c), (a)−(c), (f)−(c), (f)−(f_iso): média das diferenças das medianas, IC95% bootstrap por documento (5.000).
- Decomposição por posição: E‖x−μ‖² = ‖m−μ‖² + tr Σ_cab; razão tr Σ_cab/‖σ_true‖² (mediana e razão de somas, IC por doc);
  fração de viés ‖m−μ‖²/E‖x−μ‖²; Spearman(var_cab,d, σ²_true,d) sobre as 128 dimensões (média por posição); razão de
  participação (tr Σ)²/tr Σ² com N=2.000. Controle interno: 2.000 amostras de μ_true + σ_true·ε (viés ≈ 0, razão ≈ 1).
- Fronteira do decoder (cópia do r4_B-saida-ae) a partir de μ_true e de m_cab, 8 direções da cabeça + 8 aleatórias.
- Reprojeção: Spearman intra-posição entre ‖x − μ_enc(dec(x))‖ e log p reverso das amostras (c); média por posição com
  IC por doc; também agrupado.
- (f): cobertura n=128 (bloco verdadeiro ao menos uma vez em 128 amostras) nas 500 posições, oficial × (f) × (f_iso);
  Δrep4 (rep4 por palavras, mesma definição do `confund.py` da R4) em 32 prompts (64 tokens iniciais dos 32 primeiros
  documentos), 16 blocos, mesmo ruído nos dois braços.

## Previsões do seletor (registradas)
(d) recupera o bloco exato em ≥ 95% e fica a ≤ 1 nat do verdadeiro. (e) ≥ 10 nats acima de (c) com IC>0 ("localização");
(e) a ≤ 3 nats de (c) falsifica "localização". (b) a ≤ 5 nats de (c). Raio: razão em [0,7; 1,4] (ver ressalva acima),
Spearman ≥ 0,5, viés ≥ 50%; razão ≥ 2 com IC>1,4 → "dispersão excessiva". PR ≤ 64. Reprojeção: Spearman < 0 com IC
excluindo 0. (f): +3 nats com IC>0 e cobertura ≥ 0,8× da oficial; falsifica se o ganho < 1 nat ou igual à régua.

## Regra de veredito (a)–(e) (registrada; aplicada no código)
- "localização": (e)−(c) ≥ 10 com IC inferior > 0.
- "dispersão + decoder": (e)−(c) ≤ 3 e |(b)−(c)| ≤ 5.
- "forma": (e)−(c) ≤ 3 e (b)−(c) > 5 com IC inferior > 0.
- senão "intermediário". O veredito só vale se (d) confirmar o pontuador (≥ 95% exato).

## Critério de promoção
(a)–(e): diagnóstico de mecanismo se o veredito sair com IC excluindo 0 e (d) ≥ 95% exato. Reprojeção com IC excluindo
0 → filtro por reprojeção vai a N1 na R6. (f) só roda se a mediana de tr Σ_cab/tr Σ_post ≥ 0,7 (gate no código);
candidata a N2 na R6 se ≥ +3 nats com IC>0, superar (f_iso) com IC>0, cobertura n=128 ≥ 0,8× e Δrep4 ≤ +0,05.

## Guardas
Tokens Pythia por bloco, OOV e fração de inválidos por braço; posições conferidas; amostras r4 idênticas (fração);
validação do passo NeoX; pico de VRAM gravado (≤ 3 GB).

## Custo
3050: ~12–15 min (teste rápido: carga + h de 62 docs ~50 s; 6 posições ~15 s; a cobertura em 500 posições e a geração
são o grosso). Estimativa do seletor 11 min.

## Nota do revisor G1 (07/12, antes da fila; não muda previsão nem veredito registrados)
- O braço (b) usa o raio fixo 9,2 (mediana global do r4_B-saida-ae), mas nas abertas a nuvem tem ‖x−m‖ ≈ 10 e
  ‖x−μ‖ ≈ 13,6 (teste rápido). A comparação "forma × isotrópico" no MESMO tamanho é (e) − (b2) (b2 tem variância
  tr Σ_cab/D, raio ≈ √tr Σ_cab). Acrescentadas as diferenças secundárias (e)−(b2) e (b)−(b2); o veredito registrado
  continua usando (b)−(c). Se "forma" sair por (b)−(c) mas (e)−(b2) tiver IC contendo 0, a leitura "forma" deve vir com
  a ressalva de que o raio de (b) é menor que o da nuvem. Cópia do código anterior em rodada5/_revisao_G1/cabeca_rodar.py.orig.
- Custo: o PLANO diz 12–15 min e a entrega diz 6–7; usar 12–15 min como teto de orçamento (timeout da fila 40 min).
