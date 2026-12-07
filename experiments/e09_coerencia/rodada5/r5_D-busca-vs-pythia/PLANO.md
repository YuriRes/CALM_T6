# r5_D-busca-vs-pythia — plano (registrado ANTES de rodar, 07/12/2026, rodada 5)

**Ramo:** D (congelado para GPU: aqui nada gera com o CALM). **Nível:** N0 (CPU do Linux) + juízes (W2). Fusão de
r5_D-melhor-decodificador-vs-Pythia (lacuna 8 da R4), r5_D-busca-fecha-lacuna-reversa e r5_G-juiz3-outro-modelo.
Escolhas do implementador marcadas "(impl.)".

## Pergunta
"O déficit não está na busca" vale além de T=1? (a) O CALM-XL com a melhor busca do E8 (voto com N=20.000) ainda perde para a
Pythia-410m T=1 no juiz cego? (b) Quanto da lacuna de NLL_dedup (Pythia-1b) entre CALM T=1 e Pythia T=1 cada regra de busca do
E8 fecha?

## Previsões (registradas)
- (a) Pythia T=1 vence o XL com voto N=20.000 em ≥ 0,85 dos não-empates (Wilson inferior > 0,7), nos 2 juízes. Juiz 3 (outro
  modelo Claude) concorda ≥ 0,7 com os juízes da R4 nos conjuntos difíceis (XL-MG, Pp09).
- (b) G ≤ 0,5 na melhor regra do XL, com IC superior < 0,7, e saturação a partir de N=2000 (G(20k) − G(2k) com IC contendo 0).
  Se G ≥ 0,8, o slide fica restrito a T=1.

## (a) Lote de juízes (montar_lote.py; julgado no W2)
- **D-votoXL-PyT1** (30 pares): CALM-XL regra "T=1/2 N=20000" do E8 (`_spark/calm-fila/e8_xl_fp32.json`) × Pythia-410m T=1
  (`gerar_pythia.py`, mesmos prompts `prompt_efetivo`, mesmas unidades semente × continuação). (impl.) Seleção fixa: 5 prompts ×
  sementes {0,1} × continuações {0,1,2} = 30. (impl.) A regra principal é T=1/2 com N=20.000 (a de maior N com T=1/2, a mesma
  temperatura das regras N<20.000); T=1/3 e T=1/4 com N=20.000 entram como conjunto secundário D-votoXL-T13/T14 (10 pares
  cada: 5 prompts × semente 0 × continuações {0,1}) para não depender da escolha.
- Normalização: regras do r4_G-juiz2-normalizado (`normalizar_par`: limpeza de artefatos, frase completa com razão ≤ 1,15, senão
  reticências simétricas; lado < 12 palavras descarta o par). Prompt mostrado = últimas 40 palavras do prompt limpo.
- Controles: humano × loop (continuação humana dos 3 prompts WikiText × loop sintético do mesmo comprimento) e par idêntico;
  fração de A nos não-empates em [0,4; 0,6]. A/B por hash.
- **Juiz 3** (lote separado `lote_juiz3/`): os itens julgados na R4 dos conjuntos CRU:XL-MG, G-P1puro-Pp09-N e CRU:G-P1puro-Pp09
  (mesmos textos e mesma ordem A/B, ids novos) + 6 controles da R4; instrução com nota por lado (coerencia_A, coerencia_B, 1–5).
  O W2 deve usar um modelo Claude DIFERENTE do dos juízes da R4 (o modelo usado fica registrado em `notas_juiz3.json`).
- Análise (`analisar_juizes.py`, depois do W2): fração de vitórias da Pythia (não-empates) com Wilson e com bootstrap por prompt
  (cluster: só 5 prompts, reportado como tal); concordância do juiz 3 com cada juiz da R4 (3 categorias) e κ; notas por lado.

## (b) G por regra (pontuar_g.py, CPU)
- Textos: E8 M/L/XL × 8 regras × 40 unidades; Pythia-410m T=1 (40); continuação humana (24 unidades WikiText, âncora).
- Normalização única: `limpar_artefatos` + corte comum por unidade em W = min(palavras, 48); textos < 12 palavras descartados
  (contados).
- NLL_dedup: Pythia-1b (fp32, CPU), entrada <|endoftext|> + prompt + " " + continuação; média de −log p nos tokens cujo 4-grama
  (terminando no token) é 1ª ocorrência na continuação.
- G(regra) = (L_T1 − L_regra)/(L_T1 − L_Pythia), por modelo; IC95% bootstrap de unidades (principal) e de prompts (cluster).
  "Melhor regra" = maior G pontual entre as 7 regras de busca (viés de seleção declarado).
- Guardas: fração de tokens descartados pela dedup por regra (G não pode vir de texto encurtado); mesmo W em todas as condições
  da unidade; texto normalizado igual para todos.

## Controle
Mesmos prompts, sementes e continuações em todas as regras, pareados; âncoras no mesmo pontuador (humano e Pythia-410m T=1);
controles do juiz (humano × loop, par idêntico, fração de A).

## Critério de promoção
Diagnóstico para os slides; o D segue congelado para GPU qualquer que seja o resultado. (a) promove "não está na busca para
qualquer decodificação testada" se ≥ 0,85 com Wilson inferior > 0,7 nos 2 juízes. (b) confirma se G ≤ 0,5. Guardas: dedup por
regra; controles do juiz limpos; texto normalizado igual nos dois lados.

## Dependência
O seletor citou o dedup.py corrigido do r5_G-reverso-como-juiz. (impl.) Para não esperar, `pontuar_g.py` implementa a dedup
do zero com as correções pedidas na R4 (sem NaN: unidade/texto sem tokens sai e é contada; não há empate aqui porque G é
contínuo). Se o r5_G-reverso-como-juiz mudar a definição, o G é recalculado com ela (segundos de CPU).

## Custo
0 GPU. CPU: Pythia-410m 40 gerações (~2 min); Pythia-1b ~1060 textos (~8–10 min). Juízes: lote (a) ~45 itens × 2 juízes;
lote juiz 3 ~101 itens × 1 juiz.

## Notas de implementação (antes de qualquer resultado)
- Pythia-410m: as 8 unidades de cada prompt saem de um só generate (num_return_sequences=8, manual_seed(1000 + prompt)) por
  causa da CPU saturada (load ~13); linha r → semente r//4, continuação r%4.
- Continuação humana: o prompt_efetivo do E8 tem espaçamento de pontuação diferente do WikiText cru; alinho ignorando espaços.
- nll_lote (lote com padding à direita) conferido contra nll_tokens: diferença máx 1,3e-5 nats.
- Lotes montados: lote/ 56 itens (30 + 10 + 10 experimentais, 3 humano×loop, 3 idênticos; 0 descartes; 18/30 frase completa);
  lote_juiz3/ 101 itens (32 CRU:XL-MG, 31 G-P1puro-Pp09-N, 32 CRU:G-P1puro-Pp09, 3+3 controles).

## Resultados (b) — N0 (07/12; resultado_n0_G.json; 40 unidades, Pythia-1b CPU, 2266 s)
L (NLL_dedup, nats/token): Pythia-410m T=1 3,57; humano 2,05 (24 unidades WikiText); CALM T=1: M 7,91, L 7,91, XL 8,14.
G do XL: N=200 0,21 [0,09; 0,32]; N=2000 1,04 [0,96; 1,14]; N=5000 1,03; N=10000 1,15; N=20000 1,16 [1,08; 1,26];
T=1/3 1,21; T=1/4 1,22 [1,15; 1,31] (melhor regra). M: N=2000 0,53, N=20000 0,89, T=1/4 1,00. L: N=2000 0,78, N=20000 1,01.
Saturação XL G(20k) − G(2k) = +0,12 [0,04; 0,21]. Dedup descarta 4–6% dos tokens em T=1/2 e 17–21% em T=1/3–1/4 (XL), contra
~0 no T=1. **Previsão (b) FALSIFICADA**: G ≥ 0,8 já em N=2000 (XL) — pela regra registrada, o slide "não está na busca" fica
restrito a T=1. Ressalva de leitura: G compara busca de baixa temperatura com Pythia AMOSTRADA a T=1 (NLL 3,57 vs humano 2,05);
NLL baixa sob a Pythia-1b mede plausibilidade local, não coerência — o juiz (a) é o teste decisivo.

## Revisão (revisor G4, rodada 5)
- G recalculado a partir de L_T1, L_regra e L_pythia do JSON: XL T=1/2 N=20000 = (8,143 − 2,838)/(8,143 − 3,570) = 1,160 (confere).
- Pelo menos 4 itens do lote/ têm marcação de citação do Pile (ex.: "\[[@B7-sensors-…") que limpar_artefatos não remove; nos
  lados da Pythia isso pode baixar a nota dela. Se a Pythia ficar abaixo de 0,85, refazer a análise sem esses pares antes de
  concluir.
- Nos controles humano×loop o humano está sempre em A (3/3), então eles não testam viés de posição; esse viés só é lido nos
  conjuntos experimentais (A = XL em 17/30).
- G compara busca de baixa temperatura com Pythia AMOSTRADA a T=1, sob um pontuador da mesma família da Pythia. O viés
  favorece a Pythia, o que torna G ≥ 0,8 conservador para o CALM; mesmo assim, NLL local não mede coerência.
