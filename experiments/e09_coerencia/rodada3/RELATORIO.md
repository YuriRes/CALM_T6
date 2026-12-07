# Laço CALM: relatório da rodada 3

07/12/2026, modo noturno. 14 itens em 4 grupos: G1 engenharia, G2 cabeça real/oráculo/XL, G3 brinquedos de objetivo, G4 N0 + juízes. GPU planejada: 32 min na Spark e 12 na 3050. Lote de juízes cegos com 236 itens. O ESTADO falava em 15 itens; a carteira tem 14.

Fontes:
- [S:x] = `_spark/calm-fila/r3_x.json`
- [3050:x] = `_laco/fila3050/saidas/r3_x*` (inclui `_bracos/`, `_lm.json`, `_sonda.json`)
- [A:cr] = `rodada3/_analise_cabeca_real/{C,E}_resultado.json`; [A:nj] = `rodada3/_analise_n0_e_juizes/saida.json`
- [N0:x] = `rodada3/<x>/resultado_n0.json`; [R:obj] e [R:rec] = `rodada3/reconf_objetivo.json` e `reconf_receita.json`
- [J] = `rodada3/julgamento/notas_juizes.json` + `_chave/gabarito.json`
- [V:x/lente] = validação adversarial (lentes bug, métrica e recálculo), com script citado na validação

ICs de 95%. Salvo indicação, vêm de bootstrap por prompt, documento ou contexto.

---

## 1. Resumo (5 linhas)

1. **O déficit está na distribuição do modelo, não na busca.** Com amostragem exata a T=1 dos dois lados, a Pythia-410m vence o CALM-XL em 59 de 60 não-empates: 0,983, bootstrap por prompt [0,95; 1,00], Holm 3e-16 [J, A:nj]. É um juiz só, mas o efeito dificilmente se inverte.
2. **Nem a calibração marginal nem a média explicam.** A cabeça do M está calibrada no agregado: r = 1,0047 [1,0022; 1,0071], var PIT×12 = 1,004 [0,995; 1,013] [S:C-calibracao-orcamento-M]. Corrigido o erro da média, o excesso de dispersão é 0,981 [0,972; 0,991] [V:C/metrica]. Um oráculo Pythia-410m só alcança R² de média 0,162 [0,143; 0,182], contra 0,118 [0,100; 0,136] da cabeça M nas mesmas posições [3050:F-teto-oraculo]. A cabeça do XL fica perto disso (0,153 bruto) e ainda escreve muito pior que a Pythia.
3. **Sobra a forma da conjunta, e a escala ajuda pouco.** As métricas registradas de dependência não sobem do M para o XL: lift por razão de somas 0,986 [0,81; 1,12], J não identificável [S:E-escala-cabeca-XL, V:E/metrica]. O lift geométrico com controle embaralhado, que é exploratório, sobe ~3× nas posições típicas: diferença pareada 3,15 [2,85; 3,46] [V:E/bug]. O juiz dá XL > M_G em 0,806, Wilson [0,64; 0,91], mesmo controlando repetição [J].
4. **No brinquedo, a alavanca maior é treinar mais, não trocar o objetivo.** 16k passos dão +0,285 [0,270; 0,300] de moldes. Os ganhos dos objetivos alternativos (até +0,194) acompanham a contração das amostras (r = −0,995 nos braços triviais). Só a cabeça AR fica acima da reta, com resíduo ~+0,07 e sem IC formal [R:rec, R:obj, V:F-objetivo/metrica]. O N3-a continua sem base.
5. **A engenharia está limpa e vários instrumentos caíram.** Paridade Spark×3050: 99,994% de blocos idênticos [99,98; 100]. O AE embutido é o avulso, só arredondado para bf16 no XL. O bf16 só afeta comparações amostra a amostra. Por outro lado, caíram o teste de "dependência AR intra-bloco" (parte 3 do B-grade), a leitura de "inflação" e a guarda de Δrep do juiz.

**Como muda o quadro.** A R2 dizia "o ES é cego à conjunta, e a escala melhora a dependência devagar". A R3 acrescenta três coisas:
- o problema não é a busca, a temperatura nem o truncamento (G-T1);
- não é calibração marginal nem primeiro momento (C-calibração, F-teto);
- não é bug, máquina ou precisão (G1).

A explicação de trabalho passa a ser **dependência conjunta intra/inter-bloco fraca na distribuição do modelo**. Ela melhora com a escala só nas posições de marginal baixa. Uma causa nova, ainda não testada no CALM real, é a cabeça oficial estar **subtreinada para a conjunta**. Isso foi sugerido pelo brinquedo e por a sonda MLP retreinada extrair mais média que a cabeça oficial do M (0,141 contra 0,109).

---

## 2. Os 14 itens, com veredito pós-validação

| # | Item | Ramo | Resultado principal (IC95%, fonte) | Analista | **Final pós-validação** | O que a validação mudou |
|---|---|---|---|---|---|---|
| 1 | B-ae-embutido-vs-avulso | B | M e L: 28/28 tensores idênticos (max\|Δ\| = 0). XL: o mesmo AE em bf16 (hashes do bf16(avulso) = XL em 28/28; max\|Δ\| 0,0156). Reconstrução cruzada 99,95% com μ e 99,00–99,05% com μ+σε [N0:B-ae] | falsificada | **Falsificada (formal, só dtype). Sem consequência** | Sem validação dedicada. E01, F, H-sonda e B-ruido valem para M e L; no XL valem a menos de arredondamento |
| 2 | B-tokenizacao-recanoniza | B | Blocos não canônicos por 100: M D-pen 6,72 [2,89; 12,97], M âncora 3,67 [1,80; 6,02], XL 2,97 [1,64; 4,53]. Controles 0/640. XL/M 0,81 [0,37; 1,74]. rep4 após bloco não canônico −0,14 [−0,31; 0,01] [N0:B-tokenizacao] | inconclusivo | **Inconclusivo (N0 apenas; estágio 2 não rodou)** | Sem validação dedicada. Cauda pesada (1 texto concentra 29 de 86 blocos). Pergunta causal adiada |
| 3 | E-paridade-maquinas | E | Erro relativo de h Spark×3050 máx. 4,9e-6. Blocos idênticos 16319/16320 = 99,994% [99,98; 100] [S + 3050:E-paridade; `E-paridade-maquinas/resultado_comparacao.json`] | não promove | **Nula de paridade mantida (guarda OK). Congela** | Pendência pequena: paridade com autocast bf16 entre máquinas não foi medida |
| 4 | C-precisao-bf16 | C | Com h e ruído iguais, o autocast bf16 troca 8,37% dos blocos [8,23; 8,51] e os pesos bf16 trocam 8,94% [8,79; 9,08]. ΔBrierLM −0,0007 [−0,006; 0,005] e +0,003 [−0,014; 0,020]. Δ na fração do bloco-moda −8e-6 [−2,8e-5; 1,3e-5] [S:C-precisao-bf16] | falsificada | **Falsificada (limite de 5% de trocas), sem efeito agregado** | Sem validação dedicada. Regra: comparações amostra a amostra só em fp32. Conclusões agregadas da R1/R2 se mantêm |
| 5 | G-ruido-comum-pareado | G | Razão da divergência CRN/global 1,0 [0; 2,25]. Razão de dp rep4 0,667 [0,45; 0,92]; log-ppl 1,10 [0,62; 1,76] [S:G-ruido-comum-pareado] | falsificada | **Falsificada. CRN fica como higiene, sem ganho de poder** | Sem validação dedicada |
| 6 | C-calibracao-orcamento-M | C | Calibração agregada r = 1,0047 [1,0022; 1,0071]. r_det = 0,93 [0,885; 1,002]. Determinísticas: 27 (guarda ≥100 falha). tr Cov/tr Σ_post 3,80 [3,09; 4,84]. Lift L_M 1,93 [1,66; 2,53]; L_M/L_GPT2 0,566 [0,43; 0,74] e L_M/L_Pythia 0,674 [0,53; 0,88] por razão de somas, mas 0,04 e 0,06 pela média geométrica pareada [S:C-calibracao-orcamento-M, A:cr] | não promove | **Não promove. A leitura "inflação" foi RETIRADA** | Bug e métrica (refutado): tr Cov/tr Σ mistura incerteza com inflação. Uma cabeça calibrada prevê 1 + ‖m−μ‖²/tr Σ. A métrica certa é tr Cov/(erro_corr + tr Σ): 0,981 [0,972; 0,991] no agregado e 1,27 [0,89; 1,71] nas 27 determinísticas, abaixo de 1,5. r_det é tendência não significativa. O lift deve ser reportado nas duas agregações (~5% a ~60% do de um LM). O N3 "alvo limpo" fica sem base |
| 7 | E-escala-cabeca-XL | E | Erro da média nas abertas XL/M 0,956 [0,949; 0,963] (previsto ≤0,85). Lift por razão de somas 0,986 [0,81; 1,12] (previsto ≥1,2). J ajustado 0,555 [0,41; 0,71]; J bruto 1,24 [1,17; 1,35]. Sonda ridge 1,167 [1,156; 1,180], MLP 1,008 [0,99; 1,02], oficial 1,41 [1,38; 1,43] [S:E-escala-cabeca-XL, 3050:…_sonda, A:cr] | falsificada | **Falsificada para as previsões registradas. "Geométrico é artefato de piso" RETIRADO** | Bug: o teste por limiar de C4 seleciona pelo desfecho. Com o braço embaralhado como controle do piso, o geométrico XL/M dá 3,22 [2,93; 3,53] contra 1,024 [1,001; 1,047], diferença pareada 3,15 [2,85; 3,46], concentrada em marginal baixa (Πc_k > 1e-4: 0,81). É exploratório, não registrado. Métrica: o J é B1^β e não identifica dependência em nenhuma direção. Recálculo: β comum extrapolado com pouca sobreposição de B1. Os números se reproduzem |
| 8 | F-teto-oraculo | F/C | R²_oráculo (Pythia-410m, T=1, corrigido de MC) 0,162 [0,143; 0,182]; top-p 0,9: 0,160 [0,138; 0,182]. Oráculo − oficial M +0,0445 [0,029; 0,060]. SSE_or/SSE_of 0,950 [0,933; 0,967] [3050:F-teto-oraculo] | não promove | **Não promove: "intermediário", o N4 não reabre** | Métrica: a leitura "intermediário" depende de 54 posições (11%) em que o bloco exato aparece nas amostras; sem elas, 0,122. As frações 0,82 e 0,93 são **limites superiores** da variância intrínseca. Bug: 68 posições com contexto no meio de palavra prejudicam o oráculo (validade 77%); uma correção generosa leva a ≤~0,19, ainda abaixo de 0,25. O teto vale para "um LM de ~400M" |
| 9 | F-objetivo-conjunta | F | Δ moldes vs ES puro (0,214): es_b0.25 +0,194 [0,182; 0,207], es_b0.5 +0,145 [0,135; 0,156], ar +0,144 [0,130; 0,157], es_vs +0,114 [0,104; 0,124], es_lse +0,052 [0,036; 0,067]. Distintos es_b0.25 0,751 [0,739; 0,763]. Parte 1: melhor escore 1,96× [3050:F-objetivo-conjunta_bracos, R:obj] | não promove | **Não promove. A interpretação mudou: o ganho é quase todo contração** | Métrica: nos braços triviais, moldes = f(contração), com r = −0,995 e resíduos ≤0,012. Resíduos: es_b0.25 +0,025, es_vs −0,024, **ar +0,067** (por semente +0,07 a +0,09), sem IC formal. Se houver N3-a, o candidato é a cabeça AR, não ES com β pequeno. Confundidor: 16k passos > qualquer objetivo |
| 10 | F-receita-posto-brinquedo | F | passos16k +0,285 [0,270; 0,300] (TV −0,232, NLL −4,5). alvo_mu +0,108 [0,101; 0,115]. nx32 +0,076 [0,069; 0,083]. ruido8 +0,111 [0,104; 0,117], razão RMS 0,91 (previsto: −0,15 e ≥1,3) [3050:F-receita_bracos, R:rec] | promove | **Promove como diagnóstico do brinquedo: a nula cai (alvo_mu passa todas as guardas) e o controle de 2000 passos está subtreinado** | Métrica (3050, `encolhe.py`): encolher as amostras do controle DERRUBA os moldes (s = 0,6 dá 0,108), então o ganho de passos16k não é concentração. A guarda de distintos ≥80% está mal calibrada (o gerador tem 625 distintos e o controle 1463). Recálculo: pela letra do adendo, passos16k fica "sinalizado". O posto foi falsificado só no regime de 2k passos: "contraindica noise_size 64→256" vira "não sustenta". Passos e volume de dados estão confundidos |
| 11 | B-grade-ids-verdadeiros | B | (1a) R(T=1) M 1,21 [0,92; 1,55], L 1,08 [0,78; 1,46], XL 1,23 [0,91; 1,70]. (1b) R_vot/R_T1 2,17 [1,58; 3,07]. (1c) R_XL/R_M 1,02 [0,69; 1,52]. (2) D no M −0,03 [−0,44; 0,36]. (3) inclinação do déficit M −0,60 [−0,70; −0,52], XL/M 1,22 [1,09; 1,38] [N0:B-grade] | não promove | **Não promove. Parte (3) INVÁLIDA. (1b) e (1c) ficam. (1a) e (2) são falsificadas pelo critério, mas com baixo poder ou teto** | Bug e métrica (refutados): o logp_RB é marginal por posição e o GPT-2 é condicional. Um GPT-2 marginalizado contra si mesmo dá inclinação −0,99 [−1,10; −0,88], tão forte quanto o CALM. (3a) sai por construção, e a "tensão com a R2" desaparece. (2): o GPT-2 no CALM T=1 está no nível do unigrama (~8 nat), então D ≈ 0 pode ser teto. No L, D = 0,40 [0,01; 0,81] vai na direção prevista. A votação amplifica ' the' ~2× |
| 12 | C-previsibilidade-copia | C | ρ parcial (previsibilidade GPT-2 × log colisão, dado tipo e cópia) = 0,089 [−0,098; 0,276]. Sem a cópia: 0,51 [0,24; 0,69] [N0:C-previsibilidade] | falsificada | **Falsificada (ρ < 0,2). O E-cascata-T não vai para a R4** | Sem validação dedicada. São 10 clusters. A concentração acompanha a cópia, não a previsibilidade contínua |
| 13 | G-T1-exato-referencia | G | Pythia T=1 puro > CALM-XL T=1: 59/60, 0,983, Wilson [0,91; 0,997], bootstrap por prompt [0,95; 1,00], 1,6% de empates. Calibração puro × top-p 0,9: 0,19 [0,09; 0,35]. Nulo XL×XL: 1×6 com 22 empates [J, A:nj] | promove | **Promove (diagnóstico): o déficit está no modelo, com 1 juiz** | Bug: a única "vitória" do CALM foi um texto da Pythia que ficou vazio após a limpeza; sem ela, 59/59. Métrica: uma heurística lexical concorda com o juiz em só 48/60, então o sinal não é de palavras malformadas. "Coerência 2,77" é a nota do texto escolhido, não do CALM. Isso não prova que uma busca melhor não recuperaria parte do déficit. Recálculo: o nulo é fraco (bootstrap por prompt [0; 0,43] exclui 50%). A lacuna 1 ("sobredisperso") segue inconclusiva |
| 14 | D-juizes-confundidores | D/G | R2: Δrep4 prevê 76,7% [0,70; 0,82] com coerência ≤1. pen_0.5 ajustada 0,684 [0,54; 0,83]. XL>M ajustado 0,845 [0,76; 0,93]. R3: nulo M_G×M_D 0,545 [0,35; 0,73]. D-filtro 0,633 [0,46; 0,78]. XL×M_G 0,806 [0,64; 0,91] [A:nj, J] | não promove | **Não promove. pen_0.5 não vai a N2, e o D-filtro não reabre. A razão certa mudou** | Métrica: a guarda "sem correlação com Δrep no nulo" está mal posta, porque o rep4 no nulo vai de 0 a 0,66 e um juiz correto também escolheria o menos repetitivo. O argumento que discrimina: com Δrep4 = 0, pen_0.5 fica em 1V/3D/2E (n = 6). XL > M_G existe além da repetição, mas a magnitude é incerta: quando o XL é mais repetitivo, 0,60 [0,36; 0,80] |

**Placar final.**
- 2 promovem, ambos diagnósticos: G-T1 e F-receita (no brinquedo).
- 5 falsificadas: B-ae, C-bf16, G-CRN, E-escala e C-previsibilidade.
- 6 não promovem: E-paridade, C-calibração, F-teto, F-objetivo, B-grade e D-juízes.
- 1 inconclusiva: B-tokenização.

Nenhuma **intervenção** passou no critério e nas validações. Quatro validações corrigiram interpretações: C-calibração (inflação), E-escala (geométrico), F-objetivo (contração) e B-grade (parte 3 inválida).

---

## 3. Juiz: concordância e controles

- **Concordância: não calculável.** O juiz 1 fez os 236 itens. O juiz 2 tem 4 entradas, só 3 válidas, todas no lote G [J]. Na R2, a concordância foi 0,862. **Todo resultado de juiz da R3 é de um juiz só.**
- **Âncoras:** humano × loop 13/13 para o humano; pares idênticos 13/13 empate [J].
- **Nulo M_G × M_D** (mesma configuração, execuções diferentes): 0,545, Wilson [0,35; 0,73], 8% de empates. Ainda assim, o juiz escolhe o lado menos repetitivo em 17/21 = 0,81 [0,60; 0,92]. Como o Δrep4 nesses pares é grande (0,2–0,6), isso é compatível com um juiz correto [V:D/metrica].
- **Nulo XL s0 × s1:** 22/29 empates (76%), 1 contra 6 nos não-empates. Wilson [0,03; 0,51]; bootstrap por prompt [0; 0,43]. **É um nulo fraco**: tem pouco poder e não está "≈50%". Deve ser relatado como "sem evidência de viés (p = 0,125), baixo poder" [V:G-T1/recalculo].
- **Calibração Pythia puro × top-p 0,9:** 0,19 para o puro, Wilson [0,09; 0,35]. O juiz distingue diferenças finas entre textos coerentes.
- **Viés de posição A/B:** fração de escolhas "A" 0,475 no lote G; A/B balanceado 31/30.
- **Limite do instrumento:** só o texto escolhido recebe nota. Médias de "coerência" descrevem o vencedor, não o CALM.

---

## 4. Lacunas do crítico (resumo e destino)

| # | Lacuna | Teste mais barato | Destino |
|---|---|---|---|
| 1 | O confundidor de **subtreino** não foi levado ao CALM real | Continuar a cabeça oficial do M com ES puro (2k → 8k passos, backbone congelado); medir R², lift geométrico com controle e BrierLM nas 1959 posições do C-calibração (~10–15 min de Spark) | **R4, prioridade 1** |
| 2 | "A escala não melhora a conjunta" depende da agregação; falta o L | Pré-registrar o lift geométrico com controle embaralhado, estratificado por Πc_k; rodar E-piso-escala no L (~6 min de Spark) | R4 |
| 3 | A dependência AR intra-bloco ficou sem teste válido | GPT-2 marginal MC na grade de tokens do CALM, comparado com a inclinação do CALM (3050, ~2 min; scripts prontos) | R4 |
| 4 | "Ganho = contração" (F-objetivo) contra "ganho ≠ contração" (F-receita) | `encolhe.py` em es_b0.25, es_vs e ar, semente 0 (3050, ~3 min) | R4 |
| 5 | Nada no brinquedo foi medido perto da convergência | N1 a 16k passos com es, ar, es_b0.25 (e ruido8 se couber), braço de dados repetidos, comparação por resíduo de contração | R4 (dentro do teto de F) |
| 6 | O R² da média está saturado | Oráculo como "cabeça": ES e acc_bloco contra a oficial, com corte do contexto na fronteira de palavra (3050, ~5 min) | R4 |
| 7 | O ramo A nunca cruzou o desempenho da cabeça com a fronteira de palavra | Estratificar por_posicao (C e E) pelo início do bloco: meio de palavra ou fronteira (CPU) | R4 (reabre A só como N0) |
| 8 | Um juiz só; o perdedor não recebe nota | Juiz 2 nos 236 itens, com nota para os dois lados (sem GPU) | R4, **pré-requisito para os slides** |
| 9 | O ramo D está congelado por uma guarda mal posta | Julgar pares com \|Δrep4\| ≤ 0,05 (pen_0.5 × oficial e XL × M_G); D-bacia-atrator em CPU | R4 (só juízes + N0) |
| 10 | Viés do estimador RB com N (lacuna "sobredisperso") | Repontuar humano e T1 do M com N = 500 a 20.000 (~2 min de Spark) | R4 |

**Retirar dos slides:**
- "inflação" por tr Cov/tr Σ;
- "geométrico é artefato de piso";
- "contraindica noise_size";
- "tensão com a R2" e a parte (3) do B-grade;
- "57–67% do lift" como número único;
- "o primeiro momento não explica" como prova. O certo é "sem evidência de que explique";
- J ajustado < 1 como evidência em qualquer direção.

---

## 5. PROPOSTA DA RODADA 4 (não implementada)

**Princípio.** Nada sobe para N2. A R4 testa a hipótese nova mais forte (cabeça subtreinada para a conjunta), fixa uma métrica de dependência que não depende da agregação e conserta o juiz. Todos os ramos abertos recebem ao menos um item barato.

**Prazo.** O job 4217 termina em 08/12 às 12:05, então a R4 precisa caber na madrugada. Os orçamentos abaixo são estimativas do sintetizador, não medidas.

### 5.1 Carteira (exploração obrigatória, teto 40% por ramo)

| Ramo | Item (id proposto) | Nível / máquina | GPU est. | Critério a registrar |
|---|---|---|---|---|
| C | **r4_C-subtreino-cabeca-M** (lacuna 1): continuar a cabeça oficial do M com ES puro, eval em 2k e 8k passos, backbone congelado, WikiText train | N1-treino curto (regime do H-sonda) / Spark | 10 | Lift geométrico com controle **ou** R² da média sobe com IC > 0, e BrierLM não piora além de 1% → "subtreino" vira hipótese principal do N3 |
| C | r4_C-teto-ES-oraculo (lacuna 6): ES e acc_bloco do oráculo Pythia contra a oficial nas 479 posições, contexto cortado na fronteira de palavra | N1 / 3050 | 5 | Diferença de ES ou de acc com IC excluindo 0, com R² parecido → a distância está na forma da distribuição |
| C | r4_C-excesso-corrigido: tr Cov/(erro_corr + tr Σ), condicionado às posições em que o próprio CALM acerta | N0 / CPU | 0 | ≥1,5 com IC excluindo 1 → reabre "alvo limpo"; senão, fecha |
| E | **r4_E-piso-escala-L** (lacuna 2): métrica pré-registrada = lift geométrico com controle embaralhado, por estrato de Πc_k | N1 / Spark | 6 | M < L < XL nos estratos de marginal baixa, com IC da razão excluindo 1 → "dependência cresce com a escala" sustentada em 2 métricas |
| B | r4_B-AR-marginal-valido (lacuna 3): GPT-2 marginal MC na grade do CALM, mesmos textos do B-grade | N0+ / 3050 | 2 | Déficit (CALM − GPT-2 marginal) > 0 e crescendo com k (IC excluindo 0) → a cabeça AR volta a ser candidata; ≈0 → sai |
| F | r4_F-convergencia-brinquedo (lacunas 4 e 5): `encolhe.py` em es_b0.25, es_vs e ar; depois es, ar e es_b0.25 a 16k passos (ruido8 só se couber) e um braço de 2k com dados repetidos 8× | N1 / 3050 | ≤17 | Resíduo sobre a reta de contração dos braços triviais ≥ +0,10 com IC > 0, TV conjunta menor e ES ≤10% |
| G | r4_G-juiz2-completo (lacuna 8): juiz 2 nos 236 itens, com nota para os dois lados | juízes | 0 | Concordância ≥0,8 e efeito principal do G-T1 mantido → G-T1 vai para os slides |
| G | r4_G-vies-RB-N (lacuna 10): humano e T1 do M com N ∈ {500; 1000; 2000; 5000; 20000} | N1 / Spark | 2 | Após a extrapolação, R_P − R_CALM > 0,3 com IC → "sobredisperso" vira propriedade da cabeça |
| A | r4_A-fronteira-palavra (lacuna 7; reabertura só como N0) | N0 / CPU | 0 | Meio de palavra pior (IC > 0) e sem queda com a escala → N1 de prompt alinhado à palavra na R5 |
| D | r4_D-pares-rep-igual + r4_D-bacia-atrator (lacuna 9) | juízes + N0 / CPU | 0 | pen_0.5 < 0,6 com \|Δrep4\| ≤ 0,05 → D fecha de vez. XL > M_G mantido → "além da repetição" passa a ter medida própria |

**GPU total estimada: ~42 min** (Spark 18; 3050 24).

| Ramo | GPU (min) | Fração |
|---|---|---|
| F | 17 | 40% |
| C | 15 | 36% |
| E | 6 | 14% |
| B | 2 | 5% |
| G | 2 | 5% |
| A, D | 0 | 0% |

Para o F não passar de 40%: se a medida dos braços de 16k exceder 14 min, as sementes 2 e 3 ficam para a R5 ou para CPU, e o ruido8 é cortado primeiro.

### 5.2 O que sobe para N2

**Nada.** Nenhuma intervenção passou no critério **e** nas validações.
- G-T1 e F-receita promoveram como diagnóstico, sem braço de intervenção.
- O N2 da pen_0.5 continua barrado (Δrep4 = 0: 1V/3D/2E).

### 5.3 O que congela (pode ser reaberto pelo crítico)

**Fechados nesta rodada:**
- B-ae (AE idêntico);
- E-paridade (paridade OK; pendência: autocast bf16 entre máquinas, sem impacto agregado);
- C-bf16, que vira regra: fp32 para qualquer comparação amostra a amostra;
- G-CRN (higiene opcional, sem poder extra);
- C-previsibilidade e E-cascata-T;
- B-grade (3) com o estimador atual;
- B-posição: concluído. A votação amplifica ' the' ~2×, e não há evidência de viés a T=1;
- a métrica tr Cov/tr Σ como orçamento de inflação;
- o J ajustado como medida de dependência.

**Ramos:**
- **D** fica congelado para GPU (3 rodadas sem promoção); só juízes e N0.
- **A** fica congelado para GPU; reabre só o N0 de fronteira de palavra.
- O D-filtro e o B-reprojeção continuam congelados (filtro 0,633 [0,46; 0,78]; 4 a 4 com coerência ≥2).
- Continuam congelados da R1/R2: E-kvcache, D-densidade, E-contexto-longo, E-escala-local-global, D-centroide-medoide, F "ES+λ·CE ingênuo", C-excesso-loop como alarme e cabeça maior com ES.

### 5.4 N3/N4 para o Gustavo decidir de manhã (sem implementar)

1. **N3-s, continuar o treino da cabeça oficial do CALM-M com ES puro (1–2 h de Spark), contra a oficial.** É o candidato mais plausível agora.
   - **Condição:** o r4_C-subtreino-cabeca-M sobe lift ou R² com IC > 0 já a 8k passos.
   - **Avaliação:** BrierLM, lift geométrico com controle, acc_bloco e juiz cego com âncora (2 juízes).
2. **N3-a, objetivo próprio para a conjunta, na forma da cabeça AR no bloco** (não ES com β pequeno), contra um controle de ES puro com os mesmos passos.
   - **Condição:** r4_F-convergencia-brinquedo dá resíduo ≥ +0,10 com IC > 0 a 16k passos **e** o r4_B-AR-marginal-valido mostra déficit AR crescente com k.
   - Hoje não há base.
3. **Não recomendados:**
   - N3 "alvo limpo" / noise_size 64→256: a inflação foi refutada e o brinquedo não sustenta;
   - cabeça maior com ES;
   - ES+λ·CE ingênuo.
4. **N4 (LoRA no backbone, novo AE): não recomendado.**
   - O teto do oráculo é 0,162 [0,143; 0,182], abaixo de 0,25.
   - A ridge sobe só 1,167× do M para o XL.
   - O AE reconstrói 99,95%.
5. **Novo job de 2 dias após 08/12 12:05:** só se justifica se o item 1 ou o 2 disparar. Caso contrário, o tempo vai para os slides.

**Para os slides de 09/12:**

*Pode dizer:*
- "o déficit está na distribuição do modelo, não na busca": 59/60, 1 juiz, pendente do juiz 2;
- "cabeça calibrada no agregado";
- "média de z pouco previsível mesmo para um LM de 410M";
- "a escala ajuda devagar": XL > M_G 0,806, com o geométrico como exploratório;
- "o ES é cego à conjunta";
- "no brinquedo, treinar mais pesa mais que trocar o objetivo".

*Não dizer:* "limite do modelo", "é a cabeça", "inflação", "a escala não melhora a conjunta" e "57–67% do lift".
