# Investigação de coerência (E9): por que o CALM não gera texto coerente?

Síntese para quem não acompanhou o laço de 06 e 07/12/2026. A ficha resumida está em
[experimentos.md](experimentos.md#e9-investigação-de-coerência); o código, os planos e os relatórios de cada rodada, em
[experiments/e09_coerencia/](../experiments/e09_coerencia/); os resultados, em
[results/e09_coerencia/](../results/e09_coerencia/).

Todo número abaixo vem dos relatórios das rodadas (`experiments/e09_coerencia/rodadaN/RELATORIO.md`), do
[ESTADO_LACO.md](../experiments/e09_coerencia/ESTADO_LACO.md) ou dos JSONs. Quando o texto original de um relatório e
uma correção posterior divergem, vale a correção. Os ICs são de 95%, por bootstrap pareado (por prompt, documento ou
posição), salvo indicação.

## A pergunta

O E1c mostrou texto ilegível. O E8 mostrou que, com N = 20.000 amostras por passo, a temperatura passa a atuar e o
texto fica gramatical, mas sem conteúdo. Faltava saber **onde** está o defeito: na entrada, no autoencoder, na cabeça
geradora, no amostrador, no backbone, no treino ou na forma de avaliar. E se algo barato o corrige.

## O método

- **Ramos da pipeline:** A entrada/dados, B autoencoder, C cabeça geradora, D amostrador/decodificação, E backbone e
  escala, F treino/objetivo, G avaliação. Todo ramo aberto recebe ao menos uma hipótese barata por rodada, e nenhum
  ramo passa de 40% da GPU da rodada. Ramo com 2 rodadas sem nada é congelado (pode ser reaberto).
- **Níveis de custo:** N0 sem GPU (análise de JSONs, CPU); N1 até ~10 min de GPU (inferência, poucos prompts, CALM-M);
  N2 de 30 a 60 min (vencedores do N1 em M, L e XL). N3 (treino pequeno) e N4 (LoRA, novo autoencoder) só com
  aprovação; foram liberados na madrugada, mas nenhum passou nos critérios.
- **Hipótese registrada antes:** cada item tem um `PLANO.md` gravado antes de rodar, com pergunta, ramo, nível, previsão
  numérica, métrica principal, guardas, controle pareado (mesmos prompts e sementes) e critério de promoção.
- **Uma mudança por vez, com controle pareado** e barras de erro. Os números do relatório só saem de JSON.
- **Juízes cegos:** subagentes Claude julgam os textos às cegas, com ids opacos e posição A/B balanceada. Da R2 em
  diante, por escolha forçada pareada, com âncoras (humano × loop, pares idênticos, Pythia-410m como referência
  intermediária).
- **Validação adversarial:** analistas aplicam o critério registrado; validadores independentes (lentes de bug, de métrica
  e de recálculo) tentam derrubar cada conclusão; um crítico de completude lista as lacunas; um sintetizador escreve o
  relatório e a carteira da rodada seguinte. "Promove" exige efeito pareado com IC excluindo 0, guardas respeitadas e
  validação sem refutação.

As máquinas foram uma DGX Spark (GB10) para o CALM (M, L e XL), a RTX 3050 de 4 GB do Linux para GPT-2, Pythia-410m e
brinquedos, e a CPU do Linux para o N0.

## As cinco rodadas

**Rodada 1 (06/12, 14 itens, 48 min de GPU na Spark).** Varredura larga e barata. Excluiu bug de KV-cache, formato do
prompt, BOS e contexto longo. Mostrou que as amostras da cabeça caem longe do z verdadeiro (mediana 3,38σ, além da margem
de ~1,5σ do autoencoder) e que os 4 tokens do bloco têm pouca dependência entre si. Nenhum amostrador (KDE, filtros de
reprojeção e de repetição) melhorou a coerência; o KDE piorou. O juiz ainda estava no piso (nota média 1,47 em 1–5).
Placar: 3 promovem com ressalva, 7 não promovem ou ficam inconclusivas, 4 falsificadas.

**Rodada 2 (06–07/12, 12 itens).** Deu escala ao juiz com uma âncora: humano > Pythia-410m > CALM-XL > CALM-M. Centróide e
medoide das amostras perderam para a regra oficial. Uma cabeça 4× maior treinada sobre o mesmo h não mudou o energy score,
e o próprio energy score se mostrou cego à decodificabilidade. Caíram duas leituras da R1: o teste "busca × modelo" não
discriminava (o GPT-2 também "falha" nas próprias amostras), e o estimador de informação mútua saturava. A frase "limite
do modelo" saiu. Placar: 2 promovem, 5 falsificadas, 4 não promovem, 1 inválida.

**Rodada 3 (07/12, 14 itens).** Fechou a pergunta da busca pela via exata: com amostragem exata a T = 1 dos dois lados, a
Pythia-410m vence o CALM-XL em 59 de 60 pares (1 juiz). Mostrou que a engenharia está limpa (paridade entre máquinas
99,994%, autoencoder embutido igual ao avulso, bf16 sem efeito agregado) e que a cabeça está calibrada no agregado. Um
oráculo Pythia prevê pouco da média de z (R² 0,162). No brinquedo, treinar mais pesou mais que trocar o objetivo. Placar:
2 promovem (diagnósticos), 5 falsificadas, 6 não promovem, 1 inconclusiva.

**Rodada 4 (07/12, 14 itens, 73 min de GPU).** Tornou o déficit concreto: as amostras do CALM-XL são combinações
implausíveis de palavras válidas (~20 nats por bloco abaixo das da Pythia), com a mesma massa no bloco verdadeiro mas
metade da cobertura, e o déficit já existe no 1º bloco. O 59-0-1 se manteve com 2 juízes. As duas rotas de treino da cabeça
caíram: continuar o treino era adaptação de domínio ao WikiText, e a cabeça autorregressiva não superou o energy score no
brinquedo. Placar: 5 promovem (diagnósticos ou instrumentos), 2 falsificadas, 5 não promovem, 2 não rodaram.

**Rodada 5 (07/12, 14 itens, 53,6 min de GPU).** Separou cabeça e decoder. Decodificar o mesmo z em conjunto pelo encoder
não aproxima os blocos do contexto: o argmax por posição saiu como suspeito principal. O centro da nuvem da cabeça e a
forma dela (espalhada nas direções em que o decoder é sensível) erram, cada um sozinho, e interagem. A Pythia T = 1 vence
também o XL com voto N = 20.000. A rota de β pequeno não passou no brinquedo. Placar: 4 promovem, 4 falsificadas, 8 não
promovem, 1 não aplicável. Nenhuma intervenção chegou a N2 em nenhuma rodada.

Depois da R5, foram enfileirados 7 itens de **backlog** (ampliação de amostra dos achados principais) e um experimento
**decisivo** (leitura discreta treinada sobre o backbone congelado). O decisivo virou o E10 (seção "Continuação: E10").
Do backlog, a sensibilidade do energy score e a cobertura em escala foram analisadas em 08/12 e entram abaixo.

## O que ficou estabelecido

- **O déficit está na distribuição do modelo, não na busca.** Com T = 1 exato dos dois lados, a Pythia-410m vence o CALM-XL
  por 59-0-1 nos 2 juízes, com texto normalizado (Wilson inferior 0,939; ~0,89 com cluster por prompt)
  ([r3_G-T1-exato-referencia](../experiments/e09_coerencia/rodada3/r3_G-T1-exato-referencia/),
  [r4_G-juiz2-normalizado](../experiments/e09_coerencia/rodada4/r4_G-juiz2-normalizado/)). Ela vence também o XL com a
  melhor busca do E8 (voto T = 1/2, N = 20.000): 27-2-1 e 28-2-0, 0,93 (Wilson [0,78; 0,98]), e 19-1-1 e 20-1-0 nos
  pares sem loop ([r5_D-busca-vs-pythia](../experiments/e09_coerencia/rodada5/r5_D-busca-vs-pythia/), 5 prompts).
- **As amostras do CALM são combinações implausíveis de palavras válidas, desde o primeiro bloco.** Nas posições abertas,
  a amostra típica do XL vale −20,4 [−21,0; −19,7] nats/bloco a menos que a da Pythia sob a Pythia-1b (~−4,7 por token),
  em 298/298 posições, e −18,4 [−19,6; −17,2] em blocos com todas as palavras no léxico
  ([r4_C-vazamento-reverso](../experiments/e09_coerencia/rodada4/r4_C-vazamento-reverso/)). Sob o Llama-3.2-1B com o
  tokenizer nativo do CALM, −19,6 [−20,3; −18,9]; contra o texto humano, −24,9 [−25,7; −24,0], pior em 100% das
  posições abertas ([r5_G-pontuador-nativo](../experiments/e09_coerencia/rodada5/r5_G-pontuador-nativo/)).
- **Mesma massa, metade da cobertura.** Com n = 128 amostras, a Pythia acerta o bloco verdadeiro ao menos uma vez 2,23×
  [1,75; 2,94] mais que o XL, com massa média igual dentro do IC (0,93 [0,70; 1,36]). A razão depende de n: 1,36 [1,06; 1,87]
  com n = 8 ([r4_E-cobertura-escala-holdout](../experiments/e09_coerencia/rodada4/r4_E-cobertura-escala-holdout/)).
  **Confirmado no backlog**, em 3.000 posições novas de 121 documentos ([bk_cobertura-escala-3000](../experiments/e09_coerencia/backlog/bk_cobertura-escala-3000/)): na métrica
  principal do item, Pythia/XL = 2,35 [2,11; 2,64], com massa Pythia/XL = 0,88 [0,75; 1,04]. A cobertura cresce com a
  escala: L/M 1,18 [1,10; 1,28] e XL/L 1,43 [1,32; 1,56]. A previsão de que o déficit seria maior no 1º token do bloco
  falhou: Pythia/XL vai de 1,17 [1,14; 1,19] em k = 1 a 1,51 [1,45; 1,56] em k = 4.
- **O energy score é muito menos sensível à combinação dos tokens do que às marginais** (backlog, critério registrado,
  922 posições de 62 documentos, M, L e XL; [bk_sensibilidade-ES-escala](../experiments/e09_coerencia/backlog/bk_sensibilidade-ES-escala/)). Por ponto de acerto por token
  perdido, distorcer as marginais custa ao energy score 8,4 [6,5; 11,5] (×1,1) e 19,3 [15,0; 26,6] (×1,2) vezes mais
  que destruir a conjunta (permutação, com as marginais intactas) no M; 9,4 e 21,9 no L; 10,6 e 22,0 no XL. O critério
  confirma nos três modelos (teto do IC da razão inversa ≤ 1/5 nos dois braços), e a razão XL/M fica dentro de
  [0,5; 2] (0,80 [0,61; 1,05] e 0,87 [0,65; 1,18] na inversa): a cegueira relativa não muda com a escala. Na R4 isso
  era exploratório (62 posições, só no M).
- **O erro não se acumula.** No controle com blocos permutados, a lacuna CALM − Pythia é plana ao longo da geração:
  fim/início 0,99 [0,74; 1,36] ([r4_G-deriva-geracao](../experiments/e09_coerencia/rodada4/r4_G-deriva-geracao/)).
- **A votação com N = 200 quase nunca age.** Com o padrão oficial, as 200 amostras são blocos todos diferentes em 66,6% das
  posições (E1d) e a temperatura não atua em 79,8% dos passos (E8). Nenhum amostrador do laço melhorou a coerência:
  centróide 0,033 [0,008; 0,063] e medoide 0,20 [0,11; 0,29] de preferência contra o oficial
  ([D-centroide-medoide](../experiments/e09_coerencia/rodada2/D-centroide-medoide/)); KDE −0,39 [−0,67; −0,11] na nota
  ([D-densidade-sigma](../experiments/e09_coerencia/rodada1/D-densidade-sigma/)); penalidade latente com repetição igual
  3V/6D/11E e voto por texto canônico sem nenhuma fusão ([r4_D-pares-e-voto](../experiments/e09_coerencia/rodada4/r4_D-pares-e-voto/)).
- **Não é bug.** Paridade Spark × 3050 de 99,994% [99,98; 100] dos blocos
  ([E-paridade-maquinas](../experiments/e09_coerencia/rodada3/E-paridade-maquinas/)); KV-cache igual ao forward (erro
  máximo 8,5e-7 em fp32) ([E-kvcache-vs-forward](../experiments/e09_coerencia/rodada1/E-kvcache-vs-forward/));
  autoencoder embutido igual ao avulso ([B-ae-embutido-vs-avulso](../experiments/e09_coerencia/rodada3/B-ae-embutido-vs-avulso/));
  tokens especiais em 0,13% dos blocos ([B-saida-ae](../experiments/e09_coerencia/rodada4/B-saida-ae/)).
- **Cabeça 4× maior não melhora.** Com o backbone congelado, energy score 4×/1× = 0,998 [0,9975; 0,9984], sob ES e 2.500
  passos ([H-sonda-cabeca](../experiments/e09_coerencia/rodada2/H-sonda-cabeca/)).
- **Treinar mais a cabeça era adaptação de domínio.** Continuar a cabeça oficial no Pile dá só 0,058 [0,011; 0,120] do ganho
  de acc_bloco obtido no WikiText (lr 1e-5, 2.000 passos; a leitura "domínio" foi arbitragem posterior, declarada)
  ([r4_F-dominio-continuacao](../experiments/e09_coerencia/rodada4/r4_F-dominio-continuacao/)). A cabeça adaptada sobe
  acc_bloco 1,22× [1,12; 1,47] sem mudar a plausibilidade (−0,07 [−0,46; 0,32] nats/bloco)
  ([r5_C-vazamento-cabecas](../experiments/e09_coerencia/rodada5/r5_C-vazamento-cabecas/)).
- **Na R5, o decoder por argmax foi descartado como gargalo.** Decodificar em conjunto pelo encoder ganha +2,42 [2,00; 2,79]
  nats/bloco, mas +2,31 [2,00; 2,61] disso aparece sem contexto; o ajuste ao contexto (PMI) fica em +0,13 [−0,14; 0,37]
  ([r5_B-decodificacao-conjunta](../experiments/e09_coerencia/rodada5/r5_B-decodificacao-conjunta/); controle exploratório).
- **Centro e forma da nuvem da cabeça erram e interagem.** No mesmo traço, a nuvem da cabeça recentrada acerta o bloco
  exato em 12% das amostras, contra 41% do ruído isotrópico (60/60 posições), e a fronteira do decoder fica mais perto
  nas direções da cabeça (7,7 contra 9,9; 60/60). Decodificar só o centro custa −11,8 [−14,2; −9,7] nats/bloco; recentrar a
  nuvem no z verdadeiro recupera só +3,09 [2,07; 4,15]
  ([r5_B-cabeca-vs-decoder](../experiments/e09_coerencia/rodada5/r5_B-cabeca-vs-decoder/), CALM-M, 60 posições).

## O que foi descartado

- **Entrada e formato:** limpeza do prompt (+2,9 p.p. [−4,7; +10,7]; juiz 0,00) ([A-prompt-limpo](../experiments/e09_coerencia/rodada1/A-prompt-limpo/)),
  fase da grade de 4 tokens ([A-fase-grade](../experiments/e09_coerencia/rodada2/A-fase-grade/)), fronteira de palavra
  (0,84 [0,61; 1,17]) ([r4_A-fronteira-palavra](../experiments/e09_coerencia/rodada4/r4_A-fronteira-palavra/)) e contexto
  longo ([E-contexto-longo](../experiments/e09_coerencia/rodada1/E-contexto-longo/)).
- **Espalhamento que cresce no contexto gerado:** o sinal é o oposto, concentração (+7,84 [+4,06; +11,10] em log de colisão no
  M) ([E-cascata-escala](../experiments/e09_coerencia/rodada1/E-cascata-escala/)), por autoconsistência
  ([E-cascata-controle](../experiments/e09_coerencia/rodada2/E-cascata-controle/)).
- **Amostradores e pós-processamento:** centróide, medoide, KDE, filtros, penalidade latente, voto canônico e
  desconvolução (f − f_iso +0,04 [−0,02; 0,10], só encolhimento médio)
  ([r5_B-cabeca-vs-decoder](../experiments/e09_coerencia/rodada5/r5_B-cabeca-vs-decoder/)).
- **"Inflação" da dispersão da cabeça:** corrigido o erro da média, o excesso de dispersão é 0,981 [0,972; 0,991]
  ([C-calibracao-orcamento-M](../experiments/e09_coerencia/rodada3/C-calibracao-orcamento-M/)).
- **Rotas de treino da cabeça (N3), pelos critérios registrados:** ES + λ·CE ingênuo no brinquedo (fração de moldes 0,217 →
  0,021 com λ = 0,1 e 0,035 com λ = 1) ([F-brinquedo-ES-vs-CE](../experiments/e09_coerencia/rodada2/F-brinquedo-ES-vs-CE/));
  continuar a cabeça (domínio); cabeça autorregressiva no bloco (resíduo −0,014 [−0,020; −0,008] a 16k passos)
  ([F-convergencia-brinquedo](../experiments/e09_coerencia/rodada4/F-convergencia-brinquedo/)); ES com β = 0,25 (Δ8/Δ32 =
  0,14 [0,08; 0,20]) ([r5_F-beta-pequeno-16k](../experiments/e09_coerencia/rodada5/r5_F-beta-pequeno-16k/)).
- **NLL reversa como substituta do juiz:** −0,045 [−0,104; 0,010] contra a regra híbrida
  ([r5_G-reverso-como-juiz](../experiments/e09_coerencia/rodada5/r5_G-reverso-como-juiz/)).

## O que segue aberto

- **h pobre ou cabeça que não lê h?** Um oráculo Pythia-410m alcança R² de 0,162 [0,143; 0,182] na média de z, contra 0,118
  da cabeça do M ([F-teto-oraculo](../experiments/e09_coerencia/rodada3/F-teto-oraculo/)). A sonda linear em h é
  intermediária e perde para o CALM onde ele tem massa (0,74 [0,63; 0,85]; efeito de Simpson)
  ([r5_E-sonda-softmax-v2](../experiments/e09_coerencia/rodada5/r5_E-sonda-softmax-v2/)).
- **"Forma errada" ou dispersão legítima para outros blocos plausíveis?** O teste de Var(μ|h) não rodou (lacuna 4 da R5).
- **A escala ajuda pouco e o quanto depende do estimador.** No aberto, XL − M = +2,46 [1,99; 2,96] nats/bloco, ~12% da
  lacuna; no topo, o XL repete o bloco verdadeiro em 30% das posições ([r5_E-escala-por-estrato](../experiments/e09_coerencia/rodada5/r5_E-escala-por-estrato/)).
  O juiz dá XL > M_G em 0,82 (2 juízes), só como direção. "A dependência cresce M < L < XL" não está estabelecido
  ([r5_E-dependencia-escala-N0](../experiments/e09_coerencia/rodada5/r5_E-dependencia-escala-N0/)).
- **Contaminação nunca controlada:** o WikiText está no Pile, e todas as réguas foram medidas em texto possivelmente visto
  no treino. O teste com texto posterior ao corte foi proposto para a R6 e não rodou.
- **Treino de verdade da cabeça não foi testado:** com lr 1e-5 e 2.000 passos, nem o controle se moveu. O run forçado de β
  (contra o critério) deu +0,11 [−0,06; 0,28] nats/bloco, inconclusivo por falta de movimento
  ([r5_F-beta-real-pile](../experiments/e09_coerencia/rodada5/r5_F-beta-real-pile/), `ESTADO_LACO.md`).
- **O filtro por confiança/reprojeção do decoder** promoveu a N1 atrás de um portão de PMI que não rodou.
- **Backlog:** `bk_T1-juiz-320` e `bk_vazamento-cabeca-decoder-escala` seguem sem análise.

## O que dizer e o que não dizer

**Pode dizer:**
- "O déficit está na distribuição do modelo, não na busca": a Pythia-410m com T = 1 exato vence o CALM-XL T = 1 por 59-0-1
  com 2 juízes, e vence até o XL com voto N = 20.000 (0,93; 5 prompts).
- "As amostras do CALM são combinações implausíveis de palavras válidas, desde o primeiro bloco" (a amostra típica, ~20
  nats/bloco abaixo da Pythia em dois pontuadores).
- "O erro não se acumula."
- "A votação com N = 200 quase nunca age."
- "Na R5, o decoder por argmax foi descartado como gargalo; centro e forma (anisotropia) da nuvem da cabeça erram e interagem."
- "Não é bug (paridade entre máquinas de 99,994%)."
- "Cabeça 4× maior não melhora."
- "Treinar mais a cabeça era adaptação de domínio."
- "O energy score é de 8 a 22× menos sensível à combinação dos 4 tokens do que às marginais, em M, L e XL"
  (confirmado no backlog com critério registrado; na R4 era exploratório).

**Não diga:**
- "é limite do modelo" (o teste busca × modelo da R1 não discriminava; o h segue sem resposta);
- "é culpa da cabeça" como fato estabelecido (cabeça e geometria do decoder não se separam; h segue aberto);
- "falta treino" (o ganho de continuar o treino era domínio; um treino forte não foi testado);
- "−20 nats para a distribuição inteira" (pelo logsumexp a diferença é −7,8);
- "a dependência cresce M < L < XL"; "a conjunta recupera 10% do déficit"; "localização 13% / forma 46% / tamanho 40%";
- qualquer número de vazamento sem a ressalva de possível contaminação.

## Continuação: E10

O que sobrou do E9 está "em h ou na forma como a cabeça transforma h em z". O experimento decisivo
([ficha](experimentos.md#e10-experimento-decisivo), [código e plano](../experiments/e10_decisivo/)) pergunta qual das
duas: **(A)** a cabeça não expressa o que o backbone sabe, ou **(B)** o próprio h é pobre. Ele treina leituras de h direto
para tokens sobre o backbone congelado do CALM e mede em texto inédito de 2026, publicado depois do treino dos modelos.
A versão principal usa como leitura um LM pré-treinado no mesmo tokenizer (o Llama-3.2-1B congelado, com LoRA) e mede
F, a fração do caminho entre a leitura sem h (piso) e o Llama completo com contexto (teto) que o h entrega.

**Veredito pelo critério registrado: intermediário** (F_calm = 0,627 [0,621; 0,633] na corrida longa do CALM-M, convergida; A
exigiria F ≥ 0,80 e B, F ≤ 0,50). O quadro tem três camadas:

1. **Não é busca, temperatura, decoder, bug nem erro acumulado** (E9, acima).
2. **A cabeça oficial desperdiça informação que está no h.** O mesmo h, com outra leitura, gera texto preferido ao da cabeça em
   86–97% dos pares (v3), 97–100% (v7) e 98–100% (v7L), nos 2 juízes cegos, com controles corretos. Uma conferência humana
   pela turma (parcial, 60 julgamentos, em tradução literal) confirma: 16 a 1 para a leitura.
3. **O h entrega bem menos que um LM comum do mesmo tamanho.** F_calm = 0,627 fica logo abaixo da Pythia-70m (0,656); a
   Pythia-410m tem 0,887. O texto da melhor leitura ainda perde para a Pythia-410m: em ~91% dos pares para os juízes e em
   dois terços dos não-empates para os humanos, que são menos severos.

**Escala.** A mesma leitura sobre o h do CALM-L e do CALM-XL mostra que o h melhora com o tamanho: F_M 0,627 < F_L 0,666 <
F_XL 0,719, todos abaixo do vetor do próprio Llama pela mesma leitura (F_llama 0,775, o nível da Pythia-160m). O XL fica 0,056
abaixo do Llama, na fronteira da margem registrada de 0,05, sem atingi-la. Em texto, só o XL se distingue do M (0,66 dos pares
para a leitura sobre o XL; o L empata), e todos perdem para a Pythia.

Parte da lacuna vem do formato "um vetor para 4 tokens" e da própria leitura: nem o vetor do Llama chega ao teto, e no 1º token a
leitura sobre ele fica 0,60 bit atrás do Llama completo. Na escala do juiz (ordinal), a cabeça oficial fica em ~1,0, a melhor
leitura em ~2,0–2,2 e a Pythia em ~3,1–3,2: trocar a cabeça fecha cerca de metade da distância. As sondas lineares (v4 a v6) contam
a mesma história por outro ângulo: o h do CALM-M perde para o da Pythia no próximo token (Δ_1 ≥ +2,3 bits/token) e empata no
resto do bloco por byte.

Ressalvas: F é limite inferior; a cabeça oficial acerta o bloco exato ~50× mais que a leitura (BrierLM 5,61 contra 1,07), uma
informação "de moda" que F não mede; o L e o XL só foram testados com a v7L; os juízes são modelos, com 64 prompts, e a conferência
humana é pequena e parcial; o objetivo de treino da cabeça é o mecanismo mais provável, mas não foi testado por intervenção.

## Todos os itens

Vereditos **pós-validação** (com as correções do `ESTADO_LACO.md`). "Promove" nas rodadas 2 a 5 quer dizer diagnóstico
ou instrumento: nenhuma intervenção passou para N2.

| Rodada | Item | Pergunta | Veredito | Resultado-chave |
|---|---|---|---|---|
| R1 | [A-prompt-limpo](../experiments/e09_coerencia/rodada1/A-prompt-limpo/) | Limpar os artefatos do WikiText no prompt melhora a coerência? | inconclusiva | TF +2,9 p.p. [−4,7; +10,7]; juiz 0,00 [−0,44; +0,44]; 3 documentos |
| R1 | [B-reprojecao-ciclo](../experiments/e09_coerencia/rodada1/B-reprojecao-ciclo/) | Filtrar amostras fora da variedade (z → tokens → z) melhora a coerência? | não promove | juiz −0,06 [−0,50; +0,39]; guarda de repetição violada |
| R1 | [B-thethe-fase-decoder](../experiments/e09_coerencia/rodada1/B-thethe-fase-decoder/) | O "the the" nasce na fronteira entre blocos? | promove (só higiene de saída) | corte −1,24 [−2,03; −0,59] por 100 palavras; mecanismo de margem falsificado; juiz 0,00 |
| R1 | [C-confianca-antes-do-loop](../experiments/e09_coerencia/rodada1/C-confianca-antes-do-loop/) | A cabeça fica confiante antes de entrar em loop? | não promove | exp(d) 3,56 [2,21; 5,95], mas o controle sem loop também exclui 1 (1,50) |
| R1 | [C-quimeras-pmi](../experiments/e09_coerencia/rodada1/C-quimeras-pmi/) | Os 4 tokens do bloco têm a dependência do texto real? | promove (com ressalva) | razão de excesso de MI 0,314 [0,254; 0,381] (GPT-2 1,60); níveis absolutos não calibrados (R2) |
| R1 | [D-densidade-sigma](../experiments/e09_coerencia/rodada1/D-densidade-sigma/) | A amostra de maior densidade (KDE) com N = 2.000 iguala o oficial com N = 20.000? | falsificada | nota −0,39 [−0,67; −0,11] |
| R1 | [D-filtro-candidatos](../experiments/e09_coerencia/rodada1/D-filtro-candidatos/) | Filtrar repetição melhora a coerência? (previsão: não) | não promove | repetição −8,0 p.p., juiz 0,00; lote da R3: 0,633 [0,46; 0,78] |
| R1 | [E-cascata-escala](../experiments/e09_coerencia/rodada1/E-cascata-escala/) | O espalhamento da cabeça cresce no contexto gerado? | falsificada | sinal oposto: concentração, +7,84 [+4,06; +11,10] em log de colisão (M) |
| R1 | [E-contexto-longo](../experiments/e09_coerencia/rodada1/E-contexto-longo/) | Contexto de 1.024 tokens concentra a cabeça e melhora a coerência? | não promove | fallback −0,9 p.p. [−8,1; +6,1]; juiz +0,08 [−0,21; +0,38] |
| R1 | [E-escala-local-global](../experiments/e09_coerencia/rodada1/E-escala-local-global/) | Os loops do XL copiam o prompt? | falsificada | XL 5,9% [2,0; 10,8] (previsto ≥ 50%); loops são autocópia |
| R1 | [E-kvcache-vs-forward](../experiments/e09_coerencia/rodada1/E-kvcache-vs-forward/) | Há bug no KV-cache da geração? | falsificada (sem bug) | fp32: erro máximo 8,5e-7, top-1 100% |
| R1 | [F-dispersao-vs-margem](../experiments/e09_coerencia/rodada1/F-dispersao-vs-margem/) | As amostras caem fora da margem do decoder? Encolher a nuvem ajuda? | não promove | 99,1% a ≥ 1,5σ (mediana 3,38σ); acurácia de bloco +0,0012; Brier-1 piora |
| R1 | [G-busca-x-modelo](../experiments/e09_coerencia/rodada1/G-busca-x-modelo/) | O CALM dá mais probabilidade ao texto humano ou ao degenerado? | promove (interpretação corrigida; "limite do modelo" retirado na R2) | humano − T = 1: −0,19 [−0,97; 0,33] nat/tok no CALM, +3,8 e +4,7 no GPT-2 e na Pythia; estimador satura |
| R1 | [G-metrica-coerencia](../experiments/e09_coerencia/rodada1/G-metrica-coerencia/) | Uma métrica automática acompanha o juiz? | não promove | Spearman 0,490 [0,215; 0,710]; guarda humano > CALM falhou |
| R2 | [G-busca-x-modelo-v2](../experiments/e09_coerencia/rodada2/G-busca-x-modelo-v2/) | Busca × modelo com estimador sem piso, em M, L e XL | não promove | GPT-2 nas próprias amostras dá R_self ≈ 0,14, abaixo do CALM: o teste não separa busca de modelo |
| R2 | [A-fase-grade](../experiments/e09_coerencia/rodada2/A-fase-grade/) | Deslocar o prompt em 1 a 3 tokens muda a verossimilhança? | não promove (nulo) | fase 1 −0,175; com Bonferroni [−0,345; 0,033] |
| R2 | [C-quimeras-escala](../experiments/e09_coerencia/rodada2/C-quimeras-escala/) | A falta de dependência se mantém em L e XL? | falsificada | XL − M ajustado 0,28 [0,235; 0,328]; níveis absolutos não calibrados |
| R2 | [E-cascata-controle](../experiments/e09_coerencia/rodada2/E-cascata-controle/) | A concentração no contexto gerado é cópia ou autoconsistência? | falsificada | contextos sem repetição concentram igual (Pythia +9,54; CALM +9,50) |
| R2 | [H-sonda-cabeca](../experiments/e09_coerencia/rodada2/H-sonda-cabeca/) | Uma cabeça maior extrai mais do mesmo h? | promove (escopo reduzido) | ES 4×/1× 0,998 [0,9975; 0,9984]; MLP com MSE: R² 0,142 contra 0,110 da oficial |
| R2 | [D-centroide-medoide](../experiments/e09_coerencia/rodada2/D-centroide-medoide/) | Decodificar o centróide ou o medoide das amostras melhora? | falsificada | preferência 0,033 [0,008; 0,063] e 0,20 [0,11; 0,29] contra o oficial |
| R2 | [D-penalidade-latente](../experiments/e09_coerencia/rodada2/D-penalidade-latente/) | Penalizar z parecido com os anteriores melhora? | não promove | pen_0.5 0,655, mas só 3 a 6 das 29 vitórias com coerência ≥ 2; sem controle nulo |
| R2 | [G-ancora-pythia](../experiments/e09_coerencia/rodada2/G-ancora-pythia/) | Uma âncora Pythia-410m tira o juiz do piso? | promove (instrumento) | humano > Pythia 0,991; Pythia > XL 0,966; XL > M 0,75 [0,633; 0,866] |
| R2 | [B-ruido-z-mi](../experiments/e09_coerencia/rodada2/B-ruido-z-mi/) | Ruído isotrópico em z reproduz a falta de dependência? | inválida | o estimador de MI satura com a entropia marginal |
| R2 | [C-excesso-loop](../experiments/e09_coerencia/rodada2/C-excesso-loop/) | A cabeça concentra mais na entrada do loop? | não promove | d 0,92, mas ≈ 0 em blocos limpos: sinal mecânico da cópia |
| R2 | [F-brinquedo-ES-vs-CE](../experiments/e09_coerencia/rodada2/F-brinquedo-ES-vs-CE/) | No brinquedo, ES + λ·CE recupera a dependência? | falsificada | moldes 0,217 → 0,021 (λ = 0,1) → 0,035 (λ = 1); λ = 1 colapsa |
| R2 | [B-posicao-the-escala](../experiments/e09_coerencia/rodada2/B-posicao-the-escala/) | O viés de " the" na posição 4 cai com a escala? | falsificada | alinhados: R_XL/R_M 0,76 [0,55; 1,04]; viés com T = 1 (1,55 [1,14; 2,07]); a votação amplifica |
| R3 | [B-ae-embutido-vs-avulso](../experiments/e09_coerencia/rodada3/B-ae-embutido-vs-avulso/) | O autoencoder embutido nos checkpoints é o avulso? | falsificada (só dtype) | M e L: 28/28 tensores idênticos; XL: o mesmo AE em bf16 |
| R3 | [B-tokenizacao-recanoniza](../experiments/e09_coerencia/rodada3/B-tokenizacao-recanoniza/) | Ids não canônicos na geração atrapalham? | inconclusiva | 3 a 7 blocos não canônicos por 100; estágio causal não rodou |
| R3 | [E-paridade-maquinas](../experiments/e09_coerencia/rodada3/E-paridade-maquinas/) | Spark e Linux dão os mesmos números? | não promove (paridade OK) | 99,994% [99,98; 100] dos blocos idênticos |
| R3 | [C-precisao-bf16](../experiments/e09_coerencia/rodada3/C-precisao-bf16/) | O autocast bf16 muda os blocos e as votações? | falsificada (sem efeito agregado) | troca 8,37% dos blocos; ΔBrierLM −0,0007 [−0,006; 0,005] |
| R3 | [G-ruido-comum-pareado](../experiments/e09_coerencia/rodada3/G-ruido-comum-pareado/) | Números aleatórios comuns tornam a geração pareada? | falsificada | razão de divergência 1,0 [0; 2,25]: sem ganho de poder |
| R3 | [C-calibracao-orcamento-M](../experiments/e09_coerencia/rodada3/C-calibracao-orcamento-M/) | A cabeça do M é calibrada? Há inflação da dispersão? | não promove ("inflação" retirada) | r = 1,0047 [1,0022; 1,0071]; excesso corrigido 0,981 [0,972; 0,991] |
| R3 | [E-escala-cabeca-XL](../experiments/e09_coerencia/rodada3/E-escala-cabeca-XL/) | A escala reduz o erro da média e aumenta a dependência? | falsificada (previsões registradas) | erro XL/M 0,956 (previsto ≤ 0,85); lift 0,986 [0,81; 1,12]; geométrico 3,15 só exploratório |
| R3 | [F-teto-oraculo](../experiments/e09_coerencia/rodada3/F-teto-oraculo/) | Quanto da variância de z é incerteza intrínseca? | não promove (intermediário) | oráculo Pythia R² 0,162 [0,143; 0,182] contra 0,118 da cabeça M |
| R3 | [F-objetivo-conjunta](../experiments/e09_coerencia/rodada3/F-objetivo-conjunta/) | Que objetivo enxerga a conjunta no brinquedo? | não promove | ganhos (até +0,194 de moldes) acompanham a contração (r = −0,995); só a cabeça AR tem resíduo (~+0,07, sem IC) |
| R3 | [F-receita-posto-brinquedo](../experiments/e09_coerencia/rodada3/F-receita-posto-brinquedo/) | O déficit do brinquedo vem da receita ou do posto do ruído? | promove (diagnóstico do brinquedo) | 16k passos +0,285 [0,270; 0,300] de moldes: o controle de 2k estava subtreinado |
| R3 | [r3_B-grade-ids-verdadeiros](../experiments/e09_coerencia/rodada3/r3_B-grade-ids-verdadeiros/) | Viés da posição 4, fronteira × intrabloco e déficit por posição, com ids verdadeiros | não promove (parte 3 inválida) | votação amplifica " the" 2,17× [1,58; 3,07]; R_XL/R_M 1,02 [0,69; 1,52] |
| R3 | [r3_C-previsibilidade-copia](../experiments/e09_coerencia/rodada3/r3_C-previsibilidade-copia/) | A concentração segue a previsibilidade do contexto? | falsificada | ρ parcial 0,089 [−0,098; 0,276]: segue a cópia |
| R3 | [r3_G-T1-exato-referencia](../experiments/e09_coerencia/rodada3/r3_G-T1-exato-referencia/) | Com T = 1 exato dos dois lados, o déficit persiste? | promove (diagnóstico, 1 juiz) | Pythia > CALM-XL em 59/60, 0,983 [0,95; 1,00] |
| R3 | [r3_D-juizes-confundidores](../experiments/e09_coerencia/rodada3/r3_D-juizes-confundidores/) | Os juízes escolhem por confundidores (repetição, dígitos)? | não promove | nulo M_G × M_D 0,545 [0,35; 0,73]; XL > M_G 0,806 [0,64; 0,91] |
| R4 | [r4_C-subtreino-cabeca-M](../experiments/e09_coerencia/rodada4/r4_C-subtreino-cabeca-M/) | A cabeça oficial está subtreinada para a conjunta? | não promove | só a 2k passos: acc_bloco 1,20× [1,11; 1,35], lift parado (0,930 [0,862; 1,009]) |
| R4 | [r4_F-dominio-continuacao](../experiments/e09_coerencia/rodada4/r4_F-dominio-continuacao/) | Subtreino ou adaptação de domínio? | promove (diagnóstico) | no Pile, 0,058 [0,011; 0,120] do ganho do WikiText: domínio (arbitragem declarada) |
| R4 | [r4_C-sensibilidade-ES-a-conjunta](../experiments/e09_coerencia/rodada4/r4_C-sensibilidade-ES-a-conjunta/) | Destruir a conjunta mexe no energy score? | não promove (exploratório) | ΔES +0,108% [0,048; 0,184]; por acc_tok perdido, marginais custam 10–21× mais |
| R4 | [r4_E-sonda-softmax-em-h](../experiments/e09_coerencia/rodada4/r4_E-sonda-softmax-em-h/) | h contém os 4 próximos tokens? | não rodou | reprovado pelo revisor: previsão não falsificável (piso 1/N); refeito na R5 |
| R4 | [r4_E-cobertura-escala-holdout](../experiments/e09_coerencia/rodada4/r4_E-cobertura-escala-holdout/) | Em posições novas: mesma massa, metade da cobertura? | promove | cobertura Pythia/XL 2,23 [1,75; 2,94] (n = 128); massa 0,93 [0,70; 1,36] |
| R4 | [r4_C-vazamento-reverso](../experiments/e09_coerencia/rodada4/r4_C-vazamento-reverso/) | As amostras do CALM são plausíveis para um LM de referência? | promove (diagnóstico) | XL − Pythia −20,4 [−21,0; −19,7] nats/bloco sob a Pythia-1b; 298/298 posições |
| R4 | [r4_G-paradoxo-TF-cobertura](../experiments/e09_coerencia/rodada4/r4_G-paradoxo-TF-cobertura/) | O CALM é afiado só nas posições quase determinísticas? | não promove | com decil pelo GPT-2: 1,41 [0,86; 2,17]; massa em posições fáceis para o próprio CALM |
| R4 | [r4_A-fronteira-palavra](../experiments/e09_coerencia/rodada4/r4_A-fronteira-palavra/) | Blocos que começam no meio de palavra explicam o déficit? | falsificada | razão 0,84 [0,61; 1,17] (previsto 1,5) |
| R4 | [B-intrabloco](../experiments/e09_coerencia/rodada4/B-intrabloco/) | Dependência autorregressiva dentro do bloco e perfil por posição | (a) não rodou; (b) descritivo | perfil ck1/ck4 CALM/GPT-2: M 0,507, XL 0,646; XL/M 1,27 [1,17; 1,38] |
| R4 | [B-saida-ae](../experiments/e09_coerencia/rodada4/B-saida-ae/) | Tokens especiais e geometria do decoder | não promove | especiais 0,133%; raio da nuvem 9,2 > distância à fronteira 7,7 |
| R4 | [F-convergencia-brinquedo](../experiments/e09_coerencia/rodada4/F-convergencia-brinquedo/) | Perto da convergência, a cabeça AR supera o ES no brinquedo? | falsificada | resíduo −0,014 [−0,020; −0,008] (previsto ≥ +0,10) |
| R4 | [r4_G-juiz2-normalizado](../experiments/e09_coerencia/rodada4/r4_G-juiz2-normalizado/) | O 59/60 resiste a um 2º juiz e à normalização do texto? | promove (a, b); (c) corrigida | 59-0-1 nos 2 juízes; concordância 0,866 [0,81; 0,92], 0,718 fora do trivial |
| R4 | [r4_D-pares-e-voto](../experiments/e09_coerencia/rodada4/r4_D-pares-e-voto/) | A penalidade vence com repetição igual? Voto por texto canônico ajuda? | não promove | pen_0.5 3V/6D/11E; voto canônico: 0 fusões |
| R4 | [r4_G-deriva-geracao](../experiments/e09_coerencia/rodada4/r4_G-deriva-geracao/) | O déficit é local ou se acumula? | promove (diagnóstico) | controle por origem: fim/início 0,99 [0,74; 1,36] |
| R5 | [r5_C-alvo-modo-treino](../experiments/e09_coerencia/rodada5/r5_C-alvo-modo-treino/) | Os alvos do treino oficial diferem dos que usamos? | não promove (higiene OK) | diferença 0,0123·‖σ‖; argmax muda em 0% dos blocos |
| R5 | [r5_B-quase-acerto-hamming](../experiments/e09_coerencia/rodada5/r5_B-quase-acerto-hamming/) | As amostras erram 1 token ou o bloco inteiro? | não promove | sem excesso de quase-acertos além da independência; a métrica não discrimina |
| R5 | [r5_B-cabeca-vs-decoder](../experiments/e09_coerencia/rodada5/r5_B-cabeca-vs-decoder/) | Separar cabeça e decoder: centro, nuvem, raio e reprojeção | (a)–(e) não promove; reprojeção promove a N1 com portão; (f) falsificada | exato 12% contra 41% no mesmo traço (60/60); só o centro −11,8 [−14,2; −9,7]; reprojeção sem sinal próprio |
| R5 | [r5_B-decodificacao-conjunta](../experiments/e09_coerencia/rodada5/r5_B-decodificacao-conjunta/) | Decodificar em conjunto pelo encoder supera o argmax por posição? | não promove | +2,42 [2,00; 2,79] nats/bloco, mas é prior: PMI +0,13 [−0,14; 0,37] |
| R5 | [r5_C-vazamento-cabecas](../experiments/e09_coerencia/rodada5/r5_C-vazamento-cabecas/) | As cabeças adaptadas mexem na plausibilidade? | promove (regra fraca) | acc_bloco 1,22 [1,12; 1,47] com vazamento −0,07 [−0,46; 0,32] |
| R5 | [r5_C-perfil-vazamento-N0](../experiments/e09_coerencia/rodada5/r5_C-perfil-vazamento-N0/) | O vazamento segue a entropia do bloco? | falsificada (ii, iii) | ρ(H, vazamento) 0,008 [−0,125; 0,146]; R_XL/R_Pythia 0,98 [0,76; 1,24] |
| R5 | [r5_G-pontuador-nativo](../experiments/e09_coerencia/rodada5/r5_G-pontuador-nativo/) | O vazamento sobrevive a um pontuador com o tokenizer nativo? | promove (instrumento) | −19,6 [−20,3; −18,9] sob o Llama-3.2-1B; XL −24,9 abaixo do humano |
| R5 | [r5_G-reverso-como-juiz](../experiments/e09_coerencia/rodada5/r5_G-reverso-como-juiz/) | A NLL reversa deduplicada substitui o juiz? | falsificada | −0,045 [−0,104; 0,010] contra a regra híbrida |
| R5 | [r5_E-sonda-softmax-v2](../experiments/e09_coerencia/rodada5/r5_E-sonda-softmax-v2/) | O bloco é lido linearmente de h? | não promove (intermediária) | R_p 0,117 [0,060; 0,212]; perde onde o CALM tem massa (0,74 [0,63; 0,85]) |
| R5 | [r5_E-escala-por-estrato](../experiments/e09_coerencia/rodada5/r5_E-escala-por-estrato/) | A escala melhora só onde o contexto determina o bloco? | não promove | XL − M no aberto +2,46 [1,99; 2,96]; no topo, o XL copia o bloco verdadeiro (30%) |
| R5 | [r5_E-dependencia-escala-N0](../experiments/e09_coerencia/rodada5/r5_E-dependencia-escala-N0/) | A dependência entre tokens cresce com a escala? | não promove | XL/L 0,80 [0,56; 1,07]; a medida normalizada é post hoc |
| R5 | [r5_F-beta-pequeno-16k](../experiments/e09_coerencia/rodada5/r5_F-beta-pequeno-16k/) | A vantagem do ES com β = 0,25 resiste na razão ruído/latente do CALM? | não promove (NAO_PASSA) | Δ8/Δ32 0,143 [0,080; 0,205] < 0,5 |
| R5 | [r5_F-beta-real-pile](../experiments/e09_coerencia/rodada5/r5_F-beta-real-pile/) | β = 0,25 contra β = 1 na cabeça real, no Pile | não rodou (portão) | condição do brinquedo falhou; run forçado: +0,11 [−0,06; 0,28], sem movimento da cabeça |
| R5 | [r5_D-busca-vs-pythia](../experiments/e09_coerencia/rodada5/r5_D-busca-vs-pythia/) | O "não está na busca" vale para o voto N = 20.000? | (a) promove; (b) falsificada | Pythia T = 1 > XL voto: 27-2-1 e 28-2-0, 0,93 [0,78; 0,98]; 5 prompts |
| backlog | [bk_T1-juiz-320](../experiments/e09_coerencia/backlog/bk_T1-juiz-320/) | O G-T1 com 320 prompts e a escada XL/L/M a T = 1 | rodou, sem análise | geração da Spark em `results/e09_coerencia/bk_T1-juiz-320.json`; não julgado |
| backlog | [bk_vazamento-cabeca-decoder-escala](../experiments/e09_coerencia/backlog/bk_vazamento-cabeca-decoder-escala/) | Vazamento e cabeça × decoder em ~600 posições novas, M/L/XL | rodou, sem análise | JSON bruto de 163 MB fora do git (manifesto); referência LM da 3050 no git |
| backlog | [bk_cobertura-escala-3000](../experiments/e09_coerencia/backlog/bk_cobertura-escala-3000/) | "Mesma massa, metade da cobertura" em 3.000 posições, M/L/XL | promove (confirma) | Pythia/XL 2,35 [2,11; 2,64], massa 0,88 [0,75; 1,04]; cobertura M < L < XL; a previsão de déficit maior em k = 1 falha (1,17 → 1,51 de k = 1 a 4); análise em `results/e09_coerencia/bk_cobertura-escala-3000_analise.json` |
| backlog | [bk_sensibilidade-ES-escala](../experiments/e09_coerencia/backlog/bk_sensibilidade-ES-escala/) | O ES 10–21× menos sensível à conjunta, em ~900 posições, M/L/XL | confirma | razão de custo 8,4–22,0 nos três modelos, IC acima de 5; XL/M dentro de [0,5; 2]; análise em `results/e09_coerencia/bk_sensibilidade-ES-escala_analise.json` |
| backlog | [bk_e8-xl-64](../experiments/e09_coerencia/backlog/bk_e8-xl-64/) | Voto N = 20.000 do XL contra a Pythia em 64 prompts | rodou; pares do juiz não montados | gerações com ppl GPT-2 na ampliação do E8 (`results/e08_n_extremo/ampliacao_64/`) |
| backlog | [bk_e8-l-64](../experiments/e09_coerencia/backlog/bk_e8-l-64/) | A mesma geração no CALM-L (escada de escala) | rodou; pares do juiz não montados | gerações com ppl GPT-2 na ampliação do E8 (`results/e08_n_extremo/ampliacao_64/`) |
| backlog | [bk_e8-m-64](../experiments/e09_coerencia/backlog/bk_e8-m-64/) | A mesma geração no CALM-M (escada de escala) | rodou; pares do juiz não montados | gerações com ppl GPT-2 na ampliação do E8 (`results/e08_n_extremo/ampliacao_64/`) |
