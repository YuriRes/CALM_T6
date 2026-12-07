# Laço CALM: relatório da rodada 5

07/12/2026, modo noturno, fase de julgamento. A carteira tinha 14 itens em 4 grupos: G1 mecanismo cabeça × decoder, G2 cabeças e instrumentos, G3 escala/backbone e G4 objetivo/busca. Rodaram 13. O r5_F-beta-real-pile saiu pelo portão da condição, como registrado. A tabela abaixo tem 16 linhas porque o r5_B-cabeca-vs-decoder virou três: (a)–(e), reprojeção e (f).

**GPU medida** (campo `meta.segundos_total` dos JSONs; o run v1 da conjunta, que deu OOM, fica de fora):
- Spark: 18,6 min. E 9,5 (51%), G 9,1 (49%), F 0,0. O E passou de 40% *da Spark* porque o condicional F não disparou. A carteira já tinha declarado esse risco.
- 3050: 35,0 min. F 20,1, B 6,0, C 3,7, E 3,7, G 1,5.
- Total: 53,6 min. F 20,1 (37,6%), E 13,2 (24,6%), G 10,6 (19,7%), B 6,0 (11,2%), C 3,7 (6,9%), D/A 0. Nenhum ramo passou de 40% do total.
- Ficam fora dessa conta: os controles dos validadores (~3 min de 3050: conjunta incondicional ~2 min, reprojeção 26 s) e o run **forçado** r5_F-beta-real-pile_forcado. Esse run foi pedido pelo Gustavo às 10:45, fora do critério, e ainda não chegou.

**Fontes**
- [S:x] = `_spark/calm-fila/r5_x.json`
- [3050:x] = `_laco/fila3050/saidas/r5_x*.json` (inclui `_bracos/`)
- [N0:x] = `rodada5/<x>/resultado_n0*.json`
- [A:cd], [A:ins], [A:eb], [A:ob] = `rodada5/analise_{cabeca_vs_decoder,instrumentos,escala_backbone,objetivo_busca}.json`
- [J] = `rodada5/julgamento/notas_juizes.json` + `_chave/gabarito.json` + `_an_juiz_objbusca.json`
- [V:x/lente] = validação adversarial, lentes bug, métrica e recálculo. Controles citados: `rodada5/r5_B-decodificacao-conjunta/_val_metrica/val.json`, `rodada5/_val_reproj_metrica/{val.py,anal.py,dados.json}`, `rodada5/_val_hamming_c.py`, `rodada5/_val_escala_metrica.py`, `rodada5/_val_vazcab_recalc.py`, `rodada5/_val_reverso_metrica.py`, `rodada5/_val_rev_juiz.py`

ICs de 95% por bootstrap por documento, prompt ou contexto, salvo indicação. "Sem IC" marca número pontual. Todos os números já incorporam as correções dos validadores.

---

## 1. Resumo (5 linhas)

1. **A nuvem da cabeça e o centro dela erram, cada um sozinho, e a interação entre os dois é forte. Nenhum fator único "explica" o déficit.** No CALM-M, nas 60 posições abertas: recentrar a nuvem em μ_true ganha só e−c = +3,09 [2,07; 4,15] nats/bloco. Já decodificar só o centro m_cab, sem nuvem, custa a−verdadeiro = −11,8 [−14,2; −9,7], cerca de 53% do déficit de ~23 nats. A partição 13/46/40% depende da ordem dos fatores e da mediana, que satura [V:cabeça-vs-decoder/bug, /metrica]. A evidência que não depende de estimador é de **anisotropia**: no mesmo traço, a nuvem recentrada acerta o bloco exato em 12% contra 41% do ruído isotrópico (e < b2 em 60/60 posições), e a fronteira do decoder fica mais perto nas direções da cabeça (7,7 contra 9,9; 60/60) [3050:B-cabeca-vs-decoder].
2. **O decoder por argmax não é o gargalo da coerência.** A decodificação conjunta pelo posterior do encoder ganha +2,42 [2,00; 2,79] nats/bloco no log p condicional, mas +2,31 [2,00; 2,61] desse ganho vem sem contexto. O ajuste ao contexto (PMI) fica em +0,13 [−0,14; 0,37], e o exato continua 0 [V:conjunta/metrica, controle exploratório].
3. **A busca não salva o CALM, e o déficit sobrevive a um segundo pontuador.** A Pythia-410m T=1 vence o CALM-XL com voto N=20.000 em 0,93 (Wilson [0,78; 0,98]) nos 2 juízes, também sem loops (19-1-1 e 20-1-0) [J]. Sob o Llama-3.2-1B com o tokenizer nativo, as amostras típicas do XL ficam −19,6 [−20,3; −18,9] nats/bloco abaixo das da Pythia e −24,9 [−25,7; −24,0] abaixo do texto humano, piores que ele em 100% das posições abertas [S:G-pontuador-nativo].
4. **As rotas de objetivo e de escala não abriram.** No brinquedo, β=0,25 perde 86% da vantagem quando o ruído está na razão do CALM real (Δ8/Δ32 = 0,14 [0,08; 0,20]; com a semente como unidade, Δ8 = 0,013 [−0,071; 0,096]); N3-β sem base [3050:F-beta-pequeno-16k]. A escala ajuda pouco no aberto: XL−M = +2,46 [1,99; 2,96] nats, cerca de 12% da lacuna até o verdadeiro. No topo, o ganho vem em boa parte de o XL repetir o bloco verdadeiro (30% das posições, contra 7% no M) [3050:E-escala-por-estrato, V:escala/metrica].
5. **Instrumentos e regras.** A cabeça adaptada ao domínio sobe acc_bloco 1,22 [1,11; 1,46] sem mexer no vazamento (b−oficial −0,07 [−0,46; 0,32]). Mas esse teste só descarta efeitos de ≥0,4 nats [3050:C-vazamento-cabecas]. A NLL_dedup da Pythia-1b não substitui o juiz (−0,045 [−0,104; 0,010] contra a híbrida); a regra híbrida continua como triagem e todo N3 exige juiz [3050:G-reverso-como-juiz].

**Como muda o quadro geral (por que o CALM não gera texto coerente).** A R4 deixou um candidato: "dispersão da cabeça > margem do decoder, com argmax por posição". A R5 o desmonta em partes:
- **O argmax por posição sai como suspeito principal.** Reescorar os candidatos pelo posterior do encoder não aproxima os blocos do contexto (ΔPMI ≈ 0). A assinatura de Hamming também não mostra excesso de quase-acertos além da independência.
- **O problema está na distribuição que a cabeça põe em z, em relação à geometria do decoder.** O centro m_cab cai fora da célula certa (fronteira a 0,76 do centro), e a nuvem (raio ~10,2) espalha justamente nas direções em que o decoder é mais sensível. Não dá para separar se isso é "forma errada" ou dispersão legítima para outros blocos plausíveis (Var(μ|h)); esse teste não rodou (lacuna 4).
- **Isso não se corrige depois da cabeça.** Recentrar, desconvolver (f) e decodificar em conjunto recuperam pouco ou só prior de frequência. O filtro por reprojeção ganha log p, mas é redundante com a confiança do decoder e sobe a cópia do contexto.
- **Fora do pós-processamento, o que sobra está antes ou dentro da cabeça:** o que h contém e como a cabeça transforma h em z sob o ES. A sonda linear em h é intermediária e, estratificada, perde para o CALM onde ele tem massa (efeito de Simpson). Portanto nem "limite em h" nem "h tem e a cabeça não lê" estão estabelecidos.
- **Ressalva de contaminação nunca controlada.** O WikiText está no Pile. A cópia do bloco verdadeiro pelo XL no topo sugere memorização. Todas as réguas foram medidas em texto possivelmente visto no treino (lacuna 8).

---

## 2. Os itens, com veredito pós-validação

| # | Item | Ramo | Resultado principal (IC95%, fonte) | Analista | **Final pós-validação** | O que a validação mudou |
|---|---|---|---|---|---|---|
| 1 | r5_C-alvo-modo-treino | C | Alvo do treino (train() + autocast bf16) contra eval fp32: mediana 0,0123·‖σ‖ [0,0121; 0,0125]. \|Δlog σ\| 0,0021. argmax dec(μ) muda em 0% dos blocos. A diferença vem do autocast (0,0114), não do modo treino (0,0045) [N0:r5_C-alvo-modo-treino] | não promove | **Não promove (higiene OK)**. μ_true = encoder eval fp32 vale para o G1 | Não houve validação. Só CALM-M, 2.000 blocos |
| 2 | r5_B-quase-acerto-hamming | B | E1 no topo: M 1,04 [0,96; 1,15], XL 0,83 [0,74; 0,92]. Intermediário: M 1,25 [1,11; 1,61], XL 1,22 [1,10; 1,42]. Aberto: M 1,53 [0,88; 2,80], XL 2,99 [2,41; 3,87] (8 e 71 casos). Nenhuma previsão registrada se cumpre: veredito intermediário [N0:r5_B-quase-acerto-hamming] | não promove | **Não promove**. As amostras não mostram excesso de quase-acertos além da independência | (i) A métrica não discrimina o mecanismo: cruzar a margem por posição de forma independente prevê E1≈1, então o resultado **não pesa contra** dispersão+decoder [V:metrica]. (ii) Os estratos vieram do c4 do XL. Estratificando pelo c4 do M, o XL aberto cai para 1,21 e o M vai a 1,71, ou seja, "excesso do XL no aberto" e "XL mais tudo-ou-nada" (−0,21 [−0,30; −0,13] → ~−0,11) dependem da estratificação [V:bug]. (iii) No topo, k=4 aparece acima da marginal: 0,71 contra 0,63 (M) e 0,76 contra 0,64 (XL) [V:recalculo]. (iv) No XL topo, 30% dos erros com H≥2 são blocos repetidos nas 64 amostras (contra 12% no M): são modos alternativos, não salada [V:metrica] |
| 3 | r5_B-cabeca-vs-decoder (a)–(e) | B | e−c +3,09 [2,07; 4,15]. b−c +22,2 [20,3; 24,1]. b2−c +13,8 [12,2; 15,4]. a−c +10,6 [9,2; 11,9] (n=52). e−b2 −10,7 [−12,1; −9,2]. c−verdadeiro −23,1 [−24,8; −21,4]. (d) 100% exato. Fronteira a partir de μ: 7,74 (cabeça) contra 9,86 (aleatória). Veredito registrado: intermediário ("forma" exige e−c ≤3 e falha por 0,09) [3050:B-cabeca-vs-decoder] | não promove | **Não promove (intermediário)**. Há interação forte: centro e nuvem, cada um sozinho, bastam para errar o bloco. A anisotropia tem apoio próprio | (i) A decomposição 13/46/40% depende da ordem. Tirando a nuvem primeiro, a localização custa a−verdadeiro = −11,8 [−14,2; −9,7], ~53% do déficit. "A localização explica pouco" sai do texto [V:bug]. (ii) A mediana satura no bloco verdadeiro em 53/60 posições (b) e 14/60 (b2), então os nats da decomposição dependem do estimador. A evidência robusta é a fração exata no mesmo traço (e 12% contra b2 41%; 60/60) e a fronteira (60/60) [V:metrica]. (iii) (d) confirma o par encoder/decoder, não o pontuador. Nas 52 posições válidas, e−c = 2,82 [1,71; 4,00]. (iv) Identificabilidade: Var(μ\|h) não testado |
| 4 | r5_B-cabeca-vs-decoder / reprojeção | B | Spearman intra-posição entre ‖x−μ_enc(dec(x))‖ e o log p reverso: −0,433 [−0,469; −0,397], negativo em 60/60 posições [3050:B-cabeca-vs-decoder] | promove | **Promove a N1 pelo critério registrado, com portão de PMI antes (lacuna 1)** | Resiste aos controles de nº de tokens e OOV: −0,389 [−0,424; −0,352]; no estrato 4 tokens e OOV=0, −0,404 [−0,456; −0,348]. **Mas não tem sinal próprio**: controlando distância ao centro + confiança do decoder + tokens + OOV, a parcial dá −0,006 [−0,039; 0,030] [V:bug] ou −0,030 [−0,060; +0,001] [V:metrica]. O filtro top-8 por reprojeção dá +9,72 [8,65; 10,71] e por confiança do decoder +9,50 [8,45; 10,48], que não exige re-encode. A seleção sobe a cópia do contexto em +0,099 [0,083; 0,116]: risco de armadilha da verossimilhança. Formulação certa: "filtro por confiança/reprojeção do decoder" |
| 5 | r5_B-cabeca-vs-decoder / (f) desconvolução | C | f−c +1,63 [1,38; 1,89], mas f−f_iso +0,04 [−0,02; 0,10]: o ganho é só o encolhimento médio (~0,92) [3050:B-cabeca-vs-decoder] | falsificada | **Falsificada** | Sem mudança. Não é candidata a N2 |
| 6 | r5_B-decodificacao-conjunta | B | Conjunta−argmax +2,42 [2,00; 2,79] nats/bloco; por token +0,41 [0,30; 0,52]. Placebo 2 (σ constante) −2,11 [−2,44; −1,78]. Exato 0. Guardas passam [3050:B-decodificacao-conjunta, v2] | não promove | **Não promove. Ganho é prior de frequência, não ajuste ao contexto** | Controle incondicional (exploratório, não registrado): conjunta−argmax sem contexto +2,31 [2,00; 2,61]; **PMI +0,13 [−0,14; 0,37]** [V:metrica, `_val_metrica/val.json`]. O termo −Σlog σ atrapalha (sozinho: −15,9 [−17,4; −14,7]). O ganho vem do Mahalanobis normalizado por dimensão (+2,84 [2,45; 3,18]; PMI +0,26 [−0,03; 0,51]), que favorece blocos frequentes. Retirar "recupera 10% do déficit" e "geometria do posterior com σ por candidato" |
| 7 | r5_C-vazamento-cabecas | C | Vazamento (60 abertas): b−oficial −0,07 [−0,46; 0,32], c−oficial −0,16 [−0,43; 0,11]. Holdout 610: acc_bloco b/oficial 1,22 [1,12; 1,47], cobertura n=128 1,25 [1,11; 1,43], ES 0,992 [0,989; 0,994] [3050:C-vazamento-cabecas] | promove | **Promove como regra fraca**: "+20% de acc_bloco (+25% de cobertura) corresponde a \|Δ plausibilidade\| < ~0,4 nats/bloco. acc_bloco/cobertura/ES sozinhos não bastam como métrica de sucesso de N3" | O nulo não tem poder para o efeito esperado. Nas 570 posições com K_oficial=0, a cabeça (b) sobe a acurácia por token em 1,18× [1,14; 1,22]; isso prevê só ~0,3 nats, valor dentro do IC [V:metrica]. Sai "move massa só onde já existia" e "a plausibilidade não se mexe". Vazamento e acurácia foram medidos em populações diferentes (60 abertas contra 610 holdout). O limite inferior de acc é +12%. A guarda de reprodução da R4 falhou (0,75 < 0,9), mas o pareamento vale. Por token: b−oficial +0,010 [−0,097; 0,113] |
| 8 | r5_C-perfil-vazamento-N0 | C/G | (i) PISO: ρ(H, vaz_XL) 0,008 [−0,125; 0,146]; placebo 0,033 [−0,081; 0,147]. (ii) ρ(c4_XL, vaz) −0,68 [−0,73; −0,62]; razão de DP 0,70 [0,52; 0,84] < 0,8. (iii) R_XL/R_Pythia 0,98 [0,76; 1,24] [N0:r5_C-perfil-vazamento-N0] | falsificada | **Falsificada (ii, iii); (i) PISO sem promoção**. A família geométrica não ganha prioridade | Não houve validação. Em (ii), parte do ρ vem dos estratos pelo c4 do XL |
| 9 | r5_G-pontuador-nativo | G | Gap XL−Pythia-410m (298 abertas, Llama-3.2-1B nativo): −19,64 [−20,31; −18,93]; Pythia-1b −20,22 [−20,89; −19,53]; nativo−ref +0,58 [0,22; 1,01]; só blocos canônicos −19,22 [−19,92; −18,49]. IC<0 em 98,3% das posições [S:G-pontuador-nativo] | promove | **Promove como instrumento** | Contra o humano, sem amostrador AR no meio: XL −24,9 [−25,7; −24,0] (pior em 100% das posições); Pythia −5,2 [−5,9; −4,6] [V:metrica]. **O tamanho depende da estatística**: média −18,7 [−19,3; −18,0], p90 −13,6 [−14,4; −12,8], logsumexp −7,8 [−8,5; −7,0]. Nos slides, dizer "a amostra típica do XL". Some no topo: −0,7 [−3,4; 2,0]. Todos os 62 documentos ficam abaixo de −10 [V:bug] |
| 10 | r5_G-reverso-como-juiz | G | Unidade item (647 itens, 48 prompts): híbrida 0,828 [0,791; 0,869], Pythia-1b NLL_dedup 0,784 [0,725; 0,846], dif. −0,045 [−0,104; 0,010]. Fora dos XLT1: 0,702 < 0,75. Sem Pythia: −0,124 [−0,215; −0,033] [3050:G-reverso-como-juiz] | falsificada | **Falsificada**. Híbrida corrigida = triagem oficial; todo N3 exige juiz | A perda está onde a repetição é visível: −0,139 [−0,248; −0,028] contra rep4 com \|Δrep4\|>0,05. O ganho no recorte de baixa repetição (+0,038) é viés de família Pythia→Pythia: sem Pythia, −0,021 [−0,123; 0,075] [V:metrica]. O 2º item descartado é o mesmo par vazio, reaproveitado. fp16 sem inversões nos 50 itens mais frágeis [V:bug] |
| 11 | r5_E-sonda-softmax-v2 | E | R_p (sonda/CALM) 0,117 [0,060; 0,212]; Δ_k1 (sonda−Pythia) +1,39 [1,27; 1,51]. Intermediário [S:E-sonda-softmax-v2] | não promove | **Não promove (intermediário)**. Sem base para nem contra o N4 LoRA | Sai a leitura "as marginais estão linearmente em h; o CALM ganha pela conjunta". É um efeito de Simpson: a sonda só vence por token onde p̂=0 (1,35 [1,29; 1,41]) e perde onde o CALM tem massa (p̂>0: 0,74 [0,63; 0,85]; p̂>0,3: 0,42 [0,29; 0,58]) [V:metrica]. Parada antecipada com sobreajuste a ~1,3 época (lr constante, wd 0): Δ_k1 é cota superior da lacuna linear [V:bug] |
| 12 | r5_E-escala-por-estrato | E | S1+IPW, XL−M: aberta +2,46 [1,99; 2,96], topo +6,37 [3,91; 9,12]; I = +3,90 [1,44; 6,65] < +5 (P1 falha). L−M aberta 0,35 [−0,11; 0,79]; topo 1,88 [0,19; 4,10] < 3 (P3 falha). P2 vale [3050:E-escala-por-estrato] | não promove | **Não promove** | No topo, a mediana das amostras é o próprio bloco verdadeiro em 7,4% (M), 14,8% (L) e 29,6% (XL) das posições: cópia/concentração, possivelmente memorização. Sem essas posições, I = +2,54 [0,15; 5,19]. Com mediana ponderada, I(XL−M) = +1,46 [0,06; 6,20] e I(XL−L) = +1,24 [−1,84; 2,67]: **"I(XL−L) = +2,36 com IC>0" não é robusto** [V:metrica]. Inclinação contínua 0,17 [0,07; 0,26] nat/nat. Em S2, L−M topo = 3,44 [1,39; 5,70]: P3 depende do estrato [V:recalculo] |
| 13 | r5_E-dependencia-escala-N0 | E | XL/L: R_emb 0,80 [0,56; 1,07], R_verd 0,86 [0,68; 1,08]. L/M: 0,94 [0,65; 1,34] e 0,88 [0,70; 1,21]. D_n de XL−L < 0 em todo n (não identificável) [N0:r5_E-dependencia-escala-N0] | não promove | **Não promove**. "Cresce M<L<XL" continua sem base registrada | As razões de colisão são viesadas contra modelo concentrado (teto 1/Πc_k). Com a fração normalizada F = Σ(c4−c4_emb)/Σ(min c_k−c4_emb): M 0,25, L 0,35, XL 0,42; XL−L +0,070 [0,031; 0,121]. Mas F é **post hoc**, de uma família só [V:metrica]. r_n XL−L: +0,036 [0,031; 0,042] (n=2), +0,028 [0,018; 0,039] (n=3), confundido pela acurácia marginal [V:bug, V:recalculo]. Os validadores divergem na frase; o sintetizador fica com "exploratório, N0 registrado decide" (lacuna 9) |
| 14 | r5_F-beta-pequeno-16k | F | P1 passa (ruído 32: Δ +0,058, +0,091, +0,119, IC>0 nas 3 sementes; encolher não sobe moldes). P2 falha: Δ8 = +0,013 [0,007; 0,019], semente 0 −0,026 [−0,037; −0,015]; Δ8/Δ32 = 0,143 [0,080; 0,205] < 0,5. NAO_PASSA [3050:F-beta-pequeno-16k] | não promove | **Não promove (NAO_PASSA)**. N3-β sem base | Com a semente como unidade: Δ8 0,013 [−0,071; 0,096] e Δ32 0,089 [0,013; 0,166]. A razão por semente (−0,44; 0,29; 0,31) fica <0,5 em todas [V:metrica]. "Substituível pelo ruído menor" exagera: β=1 com ruído 8 (0,544) continua abaixo de β=0,25 com ruído 32 (0,588) [V:bug]. O controle β=1/ruído 32 vem da R3, e a cabeça não foi salva: falta o controle de contração |
| 15 | r5_F-beta-real-pile | F | Não treinou: `nao_aplicavel` em 0,05 s, condição NAO_PASSA lida do JSON final do brinquedo [S:F-beta-real-pile] | inválido | **Não aplicável (portão correto)** | Os três validadores confirmam. Não é evidência contra β no CALM real. **Pendente:** run forçado (10:45) sem critério registrado (lacuna 7) |
| 16 | r5_D-busca-vs-pythia | D | (a) Pythia T=1 contra XL voto T=1/2 N=20.000: juiz 1 27-2-1 (0,931, Wilson [0,780; 0,981]); juiz 2 28-2-0 (0,933 [0,787; 0,982]). T=1/3: 10-0, 10-0; T=1/4: 9-0-1, 10-0 (Wilson inferior 0,70–0,72). (b) G do XL 1,16 [1,08; 1,26] com N=20.000; saturação +0,12 [0,04; 0,21] [J, N0:r5_D-busca-vs-pythia/resultado_n0_G] | promove (a); falsificada (b) | **(a) promove como diagnóstico; (b) falsificada** | Sem loops (rep4 do CALM <0,05, 21 pares): 19-1-1 e 20-1-0, Wilson inferior ~0,76. Comprimento igual. A Pythia vence nos 5 prompts [V:metrica]. G≥1 é saturação da NLL pela baixa temperatura, não "a busca fecha a lacuna local". κ 0,80 vale para os rótulos A/B; por vencedor, κ = 0,36 (baixo por prevalência); a medida a citar é a concordância bruta, 0,90. Fração de A 0,40–0,60 [V:recalculo]. Só 5 prompts; juiz 3 não verificável |

**Placar final (16 linhas, 17 vereditos: o D-busca tem dois):**
- 4 promovem: reprojeção a N1 com portão; C-vazamento-cabecas como regra fraca; G-pontuador-nativo como instrumento; D-busca (a) como diagnóstico.
- 4 falsificadas: (f) desconvolução; C-perfil (ii)(iii); G-reverso-como-juiz; D-busca (b).
- 8 não promovem: C-alvo (higiene), Hamming, cabeça-vs-decoder (a)–(e), conjunta, sonda-v2, escala-por-estrato, dependência-escala, β-16k (NAO_PASSA).
- 1 não aplicável: β-real-pile.

**Nenhuma intervenção passa para N2.**

---

## 3. Juiz

Só o r5_D-busca-vs-pythia usou juízes nesta rodada: 50 pares D, controles e o rejulgamento de 101 itens da R4 como "juiz 3" [J].
- **Concordância entre os 2 juízes:** 0,90 (27/30) no conjunto principal e 0,907 no global. κ = 0,80 sobre os rótulos A/B/empate, mas κ = 0,36 sobre o vencedor (Pythia/CALM/empate), baixo por prevalência. Citar a concordância bruta [V:D/recalculo].
- **Controles limpos nos 2 juízes:** humano vence o loop em 3/3, 3/3 e 5/5; pares idênticos dão empate em 3/3 e 3/3; a fração de A nos não empates fica em 0,40–0,60, encostando no limite inferior. No lote D, o humano está sempre em A no CTRL-humano-loop; no CTRL-humano-loop-N, fica em B em 1 de 3 pares.
- **O campo `loop` dos juízes não é confiável:** veio False nos 50 pares D com rep4 do CALM de 0,22–0,29 no T13/T14. Não usar como guarda [V:D/metrica].
- **Juiz 3 não verificável como registrado.** Não há `notas_juiz3.json` nem modelo registrado. Os 101 itens foram julgados pelos mesmos 2 juízes do W2, com uma nota única por item em vez de coerencia_A/B. Concordância com a R4 nos conjuntos difíceis: juiz 1 da R5 em 0,72–0,81; juiz 2 em 0,56 e 0,63 no XL-MG (<0,7) e 0,71–0,81 nos Pp09. As direções se reproduzem: XL > M_G em 0,83 e 0,72; Pp09 > T1 puro em ~0,78 [A:ob].
- **Régua automática:** a regra híbrida corrigida (0,828 [0,791; 0,869]) continua como triagem. Ela fica estável de 0,816 a 0,841 para limiares de \|Δrep4\| entre 0 e 0,2, sem ajuste fino escondido [V:G-reverso/metrica]. A NLL_dedup é neutra à repetição, mas o juiz pune repetir.
- **Limite que persiste:** 2 juízes do mesmo modelo e 5 prompts. A frase "não está na busca" vale para o voto N=20.000 com essa ressalva.

---

## 4. Lacunas do crítico (com correções do sintetizador)

| # | Lacuna | Situação conferida | Teste mais barato | Na R6? |
|---|---|---|---|---|
| 1 | Filtro reprojeção/confiança promovido só pelo log p condicional; mesmo perfil da conjunta (ganho virou prior) | Procede. A parcial ≈0 e a cópia +0,10 estão confirmadas por 2 validadores | Repontuar sem contexto (só BOS) o top-8 por reprojeção, confiança e cópia em `_val_reproj_metrica/dados.json`; ΔPMI contra o oficial com IC por documento. CPU ou 3050 ~1 min | **Sim, portão do N1 (D/B)** |
| 2 | r5_E-recentragem-sonda foi barrado por "e−c ≥10", condição que depende da ordem dos fatores | Procede: a−verdadeiro −11,8 [−14,2; −9,7] | Encolhimento s ∈ {0; 0,25; 0,5; 0,75; 1} em torno de m_cab e de μ, 60 posições, CALM-M fp32; log p por amostra, PMI, distintos, rep4. 3050 ~3 min | **Sim (C)** |
| 3 | Os nats da decomposição dependem da mediana, que satura | Procede (53/60 e 14/60 saturadas) | Rerodar b, b2, e, a gravando o log p por amostra; recalcular por média, logsumexp, só não exatas, e o PMI. 3050 ~1–2 min | **Sim (B)**, junto com a 5 |
| 4 | "Forma errada" × Var(μ\|h) nunca testado | Procede | Codificar (eval fp32) os blocos da Pythia-410m nas 60 abertas; fração de tr Σ_cab no subespaço μ(alternativas)−μ_true contra subespaços aleatórios. CPU, N0 | **Sim (B, N0)** |
| 5 | Hamming não discrimina; falta braço que discrimine | Procede (E1≈1 sob independência; estratos assimétricos) | Perfil de Hamming nas amostras de b2 e e, nas mesmas posições, contra c; estratificação simétrica. Usa a mesma rerodada da 3 | **Sim (B)** |
| 6 | Regra "acc/cobertura/ES não julgam N3" entrou com um nulo sem poder | Procede: a regra já foi enfraquecida na tabela | Vazamento dos 3 braços em ~300 posições do holdout com K_oficial=0, para apertar o IC a ~±0,15. 3050 ~5 min | **Sim (C)** |
| 7 | P1 do β frágil; falta controle de contração; run forçado sem critério | Procede | (i) **Já, em CPU**: escrever no PLANO do run forçado, antes do resultado, que ele será lido por Δ vazamento, ΔPMI, cobertura n=128 e distintos. (ii) 3050 ~10 min: retreinar β=1/ruído 32 nas sementes 0–2 salvando a cabeça, rodar o encolhimento e 3 sementes a mais em 4k passos | **Sim (F)**; (i) é obrigatório antes de ler o forçado |
| 8 | Contaminação/memorização nunca controlada (WikiText ⊂ Pile) | Procede e pesa sobre todo o quadro. O XL copia o bloco verdadeiro em 30% do topo | (i) CPU: PMI dos blocos copiados no topo. (ii) 3050 ~5 min: CALM-M contra Pythia-410m em ~60 blocos de texto posterior ao corte (2025–26), vazamento sob o Llama nativo | **Sim (G)** |
| 9 | Dependência × escala: validadores se contradizem; c_k/c_{k−1} registrado na R4 não rodou | Procede. F é post hoc | Registrar F e as colisões de prefixo **antes**, calcular nas 500 posições do r4_C-vazamento (M, XL) e no r5_E-escala_calm (L), conjunto independente do holdout. CPU, minutos | **Sim (E, N0)** |
| 10 | D se apoia em 5 prompts e num modelo de juiz | Procede | Juiz de outro modelo Claude (Sonnet ou Haiku), cego, nos 50 pares D e controles, com coerencia_A/B. Ampliar a ≥15 prompts se o e8_xl tiver mais. 0 GPU | **Sim (G, juízes)** |

**Ramos que o crítico reabre (só N0/N1):**
- **D-filtro e D-centroide** como "encolhimento parcial", via lacunas 1 e 2, condicionados ao PMI.
- **r5_E-recentragem-sonda**, condicionado à curva da lacuna 2.
- **r4_C-teto-ES-oráculo** na forma N0 da lacuna 4.
- **r5_E-sonda-softmax**: reprodução com weight decay e 3× mais dados (Spark ~10 min). É pré-requisito para qualquer decisão sobre o N4 LoRA. O sintetizador aceita como **proposta** da R6, não como enfileiramento.

**Hipóteses de outra direção que o sintetizador aceita:**
- Busca com temperatura pareada: CALM voto T=1/2 contra Pythia T=1/2, só juízes. Separa "busca de baixa temperatura" de "modelo".
- Placebo de régua: o CALM-XL pontua as amostras da Pythia ("AR favorece AR" invertido). N1.

**Conclusões que hoje se apoiam numa só métrica ou num controle não registrado** (só com ressalva nos slides):
- "ganho da conjunta é prior": controle incondicional exploratório;
- "anisotropia": fração exata e fronteira num modelo (M) e só nas abertas;
- dependência × escala: F post hoc;
- "não está na busca": 5 prompts, 1 modelo de juiz;
- toda a régua reversa: possível contaminação.

---

## 5. PROPOSTA DA RODADA 6 (não implementada)

**Princípio.** Nada sobe para N2. A R6 fecha as lacunas de régua antes de qualquer intervenção. São três: PMI/incondicional em tudo que ganhou log p, log p por amostra em vez de mediana, e controle de contaminação. Depois disso, ela testa o único N1 promovido (filtro), atrás de um portão de PMI. Todo ramo aberto recebe ≥1 item barato. O A fica fora, congelado com evidência. O D segue congelado para GPU, salvo o N1 condicional do filtro, que o crítico reabriu.

**Prazo.** O job 4217 termina em 08/12 às 12:05; o 4258 está encadeado. Orçamentos estimados pelo sintetizador, não medidos.

### 5.1 Carteira (teto 40% por ramo; exploração obrigatória)

| Ramo | Item (id proposto) | Nível / máquina | GPU est. (min) | Critério a registrar |
|---|---|---|---|---|
| B | **r6_B-braços-por-amostra** (lacunas 3 e 5): rerodar a, b, b2, e com log p por amostra + log p incondicional + perfil de Hamming | N1 / 3050 (CALM-M fp32) + CPU | 3 | "Forma > tamanho" vale como exploratório só se e−b2 < 0 com IC excluindo 0 pela média, por logsumexp e nas não exatas, **e** ΔPMI(e−b2) com IC<0. Hamming: se b2 reproduz o perfil de c (E1, P(H≥3), k=4 dentro do IC), a assinatura é compatível com dispersão pura |
| B | r6_B-var-mu-h (lacuna 4; absorve r4_C-teto-ES-oráculo N0) | N0 / CPU | 0 | Fração de tr Σ_cab no subespaço μ(alternativas Pythia)−μ_true ≤ 1,2× a de subespaços aleatórios de mesma dimensão (IC por documento) → "forma errada"; ≥2× → dispersão legítima mal resolvida |
| C | **r6_C-curva-encolhimento** (lacuna 2; decide D-centroide e E-recentragem) | N1 / 3050 | 3 | Existe s* ∈ (0;1) com ΔPMI > 0 (IC>0) contra s=1, **sem** queda de distintos >50% e sem Δrep4 >0,05. Se só s→0 ganha, é colapso para modo, não intervenção |
| C | r6_C-vazamento-K0 (lacuna 6) | N1 / 3050 | 5 | IC do Δ vazamento b−oficial em ~300 posições K=0 com meia largura ≤0,2. Δ ≥0,2 com IC>0 → regra vira "move pouco, proporcional à marginal"; IC em 0 → regra fraca confirmada |
| D | **r6_D-filtro-PMI** (lacuna 1; portão) → r6_D-filtro-N1 (condicional) | N0 / CPU, depois N1 / 3050 | 0 + 5 cond. | Portão: ΔPMI do top-8 por reprojeção e por confiança contra o oficial com IC>0. Se passar: N1 com braços reprojeção × confiança × distância ao centro, mesmo k, pareado por nº de tokens, guardas cópia do contexto e rep4, juiz cego (2 juízes + 1 de outro modelo). A reprojeção só tem mérito próprio se superar a confiança com IC>0 |
| E | r6_E-dependencia-registrada (lacuna 9) | N0 / CPU | 0 | F e colisões de prefixo c_k/c_{k−1} registradas antes; XL>L com IC excluindo o nulo em F **e** em c_k/c_{k−1}, no conjunto de 500 posições independente → a frase "cresce com a escala" passa a valer |
| E | r6_E-sonda-softmax-v3 (crítico): wd + 3× dados, lr com decaimento, leitura estratificada por p̂ | N1 / Spark (M) | 10 | Registrar: razão sonda/CALM por token em p̂>0 com IC>1 → "h tem, a cabeça não lê" (base para N3 de cabeça, não para LoRA); IC<1 mantido → nada novo. Parada por sobreajuste vira guarda (reportar época do melhor estado) |
| F | **r6_F-beta-contracao** (lacuna 7 ii) | N1 / 3050 | 10 | β=1/ruído 32 retreinado nas sementes 0–2 com a cabeça salva; o encolhimento de β=1 alcança β=0,25 (IC contém 0) → o "vencedor" da R4 era contração e N3-β fecha de vez. + 3 sementes em 4k como triagem |
| F | r6_F-beta-forcado-leitura (lacuna 7 i) | N0 / CPU | 0 | Registrar **antes** do resultado: Δ vazamento ≥+2 nats com IC>0 **e** ΔPMI >0 com IC>0 **e** cobertura n=128 sem perda (IC contém ou excede 1) **e** distintos sem queda >30%. Sem as quatro, o run forçado não dá base ao N3-β |
| G | **r6_G-contaminacao** (lacuna 8) | N0 / CPU + N1 / 3050 | 5 | Em ~60 blocos de texto posterior ao corte: gap CALM-M−Pythia-410m sob o Llama nativo dentro de ±5 nats do gap no WikiText (IC) → o déficit não é artefato de memorização; queda >50% reescreve as frases dos slides. CPU: PMI dos blocos copiados no topo |
| G | r6_G-placebo-regua (crítico): CALM-XL pontua as amostras da Pythia | N1 / Spark | 5 | Se o XL também preferir as amostras da Pythia às próprias (ou o gap for <50% do −20), "AR favorece AR" não explica o −20 |
| G | r6_G-juiz-outro-modelo (lacuna 10) + temperatura pareada | juízes / 0 GPU (Pythia T=1/2 na 3050 ~1 min) | 1 | Juiz Sonnet/Haiku com coerencia_A/B: concordância ≥0,7 e Pythia ≥0,85 → consolida "não está na busca". Temperatura pareada: Pythia T=1/2 vence XL voto T=1/2 em ≥0,85 (Wilson inf. >0,7) → o déficit é do modelo, não da temperatura |

**GPU total estimada: ~42 min fixos + 5 condicionais = ~47 min.**

| Ramo | GPU (min) | Fração (com o condicional) |
|---|---|---|
| G | 11 | 23% |
| E | 10 | 21% |
| F | 10 | 21% |
| C | 8 | 17% |
| D | 0 + 5 cond. | 11% |
| B | 3 | 6% |
| A | 0 | 0% |

Na Spark entram só E (10) e G (5). O E fica com 67% *da Spark*, mas com 21% do total; isso fica declarado aqui. Se for preciso cortar, sai primeiro o r6_E-sonda-softmax-v3, que é proposta do crítico e vira N1 da R7. Ordem na 3050: B → C-curva → D-portão (CPU) → F → C-K0 → G.

### 5.2 O que sobe para N2

**Nada.** Nenhuma intervenção passou no critério **e** nas validações.
- A reprojeção passou no critério registrado, mas vai a **N1**, não a N2, e atrás do portão de PMI: sem sinal próprio (parcial −0,006 [−0,039; 0,030]) e com cópia +0,10.
- A conjunta (+2,42 < +3; PMI ≈0) e a desconvolução (f−f_iso +0,04 [−0,02; 0,10]) não sobem.

### 5.3 O que congela (o crítico pode reabrir)

**Fechados nesta rodada:**
- **r5_B-decodificacao-conjunta** como intervenção: o ganho é prior de frequência e ΔPMI ≈0. O decoder argmax sai da lista de suspeitos principais **para ajuste ao contexto**. Essa leitura se apoia num controle exploratório.
- **Desconvolução (f)**: falsificada. O ganho é só encolhimento médio.
- **NLL reversa como juiz** (r5_G-reverso-como-juiz): falsificada. A híbrida corrigida é a triagem oficial.
- **r5_C-alvo-modo-treino**: higiene fechada; μ_true = eval fp32.
- **Família geométrica** (PISO no r5_C-perfil): ficam congelados os adiados que dependiam de PONTE (r5_B-convexidade-latente, r5_C-assinatura-borrao, r5_F-ponte-conexa-brinquedo, r5_F-cabeca-latente-discreto-M).
- **r5_F-beta-real-pile** pelo critério registrado; N3-β sem base, salvo o que o r6_F-beta-contracao e a leitura registrada do forçado disserem.
- **Hamming com estratos assimétricos** como medida de comparação entre modelos.
- **r5_B-intrabloco-condicional**: congelado (o G1 já cobre o B).
- **r5_E-piso-dispersao-escala**: congelado. A condição "G1 aponta dispersão" não se cumpriu: veredito intermediário.

**Contagem de 2 rodadas sem nada:** nenhum ramo aberto entra nessa regra. B, C, G e D promoveram algo na R5. E e F não promoveram na R5, mas promoveram diagnósticos na R4.

**Reabertos só como N0/N1:** D-filtro e D-centroide (como encolhimento parcial, via PMI); r5_E-recentragem-sonda (via curva); r4_C-teto-ES-oráculo (N0 da lacuna 4); r5_E-sonda-softmax (v3, proposta).

**Continuam congelados:** ramo A inteiro, E-kvcache, D-densidade, E-contexto-longo, E-escala-local-global, F "ES+λ·CE ingênuo", C-excesso-loop como alarme, cabeça maior com ES, N3-s (domínio), N3-a (AR no bloco), D pen_0.5 e voto canônico, além dos fechados na R3 e na R4.

### 5.4 N3/N4 para o Gustavo decidir de manhã (sem implementar)

1. **N3-β (fine-tune da cabeça do CALM-M com ES β=0,25): NÃO recomendado.**
   - A condição do brinquedo falhou: Δ8/Δ32 0,14 [0,08; 0,20].
   - O run forçado só deve ser lido com o critério escrito antes (r6_F-beta-forcado-leitura) e com o controle de contração (r6_F-beta-contracao). Se passar nas quatro condições, vira candidato para depois da apresentação, não antes.
2. **N3 "cabeça com encolhimento/temperatura em z treinada"**: só se a r6_C-curva-encolhimento mostrar s* intermediário com ΔPMI>0. Hoje sem base.
3. **N4 "AE com margem maior / decoder mais robusto nas direções da cabeça"**: a base ficou **mais fraca, não mais forte**.
   - A favor: a anisotropia (fração exata 12% contra 41% no mesmo traço; fronteira 7,7 contra 9,9).
   - Contra: a decodificação melhor do mesmo z (conjunta) não aproxima os blocos do contexto (ΔPMI +0,13 [−0,14; 0,37]), e o centro m_cab já cai fora da célula certa.
   - Proposta só para depois da apresentação, condicionada à r6_B-var-mu-h dar "forma errada".
4. **N4 LoRA no backbone: NÃO recomendado.** A sonda-v2 é intermediária, e a leitura estratificada (Simpson) não indica "h tem e não é lido". Decidir só depois da sonda-v3.
5. **Novo job de 2 dias: não se justifica.** O 4258 encadeado serve para a R6 (N0/N1) e o BrierLM em andamento. O resto do tempo vai para os slides.
6. **Decisão que pesa nos slides:** o resultado de r6_G-contaminacao. Se o gap cair muito fora do Pile, as frases "−20 nats/bloco" e "metade da cobertura" precisam de ressalva.

**Para os slides de 09/12**

*Pode dizer:*
- "Mesmo com a melhor busca do E8 (voto N=20.000), a Pythia-410m T=1 vence o CALM-XL em ~93% no juiz cego (2 juízes, 5 prompts), também sem loops." A NLL local melhora com a busca, mas é enganada pela baixa temperatura e não acompanha a coerência.
- "A amostra típica do XL fica ~20 nats/bloco abaixo da Pythia em dois pontuadores de famílias diferentes (Pythia-1b −20,2; Llama-3.2-1B nativo −19,6 [−20,3; −18,9]) e ~25 abaixo do texto humano em 100% das posições abertas."
- "Decodificar melhor o mesmo z não ajuda: o ganho da decodificação conjunta é prior de frequência, não ajuste ao contexto." Exploratório.
- "A nuvem da cabeça espalha justamente nas direções em que o decoder é sensível (no mesmo raio: 12% contra 41% de acerto exato), e o centro dela também cai fora da célula certa: os dois erram sozinhos."
- "+20% de acc_bloco com adaptação de domínio não muda a plausibilidade em mais de ~0,4 nats: acurácia não é métrica de sucesso."
- "A escala ajuda pouco onde o contexto é aberto (~2,5 nats de M para XL, quase todo de L para XL). No topo ajuda mais, em boa parte porque o XL repete o bloco verdadeiro."
- "No brinquedo, a vantagem do ES com β pequeno some na razão ruído/latente do CALM real."
- Continuam valendo os da R4: "mesma massa, metade da cobertura (~128 amostras)"; "não é acúmulo"; "continuar a cabeça com ES = adaptação de domínio"; "não é bug (especiais 0,13%)".

*NÃO dizer:*
- "a localização explica pouco" ou "localização 13% / forma 46% / tamanho 40%" (dependem da ordem e da mediana);
- "a conjunta recupera 10% do déficit"; "o ganho vem da geometria do posterior";
- "o filtro por reprojeção" como mecanismo próprio;
- "as marginais estão linearmente em h";
- "as amostras não são quase-acertos, o que pesa contra dispersão+decoder";
- "o XL é mais tudo-ou-nada" e "excesso do XL no aberto" (dependem da estratificação);
- "I(XL−L) = +2,36 com IC>0";
- "a busca fecha a lacuna local de NLL";
- "a plausibilidade não se mexe" e "o domínio move massa só onde já existia";
- "dependência cresce M<L<XL" como resultado registrado (só exploratório, com F post hoc) e "não há evidência de crescimento" sem a ressalva do teto;
- "−20 nats para a distribuição inteira" (logsumexp dá −7,8);
- qualquer número de vazamento sem a ressalva de possível contaminação, até a r6_G-contaminacao.
