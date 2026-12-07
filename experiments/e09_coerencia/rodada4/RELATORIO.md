# Laço CALM: relatório da rodada 4

07/12/2026, modo noturno. 14 itens na carteira, em 4 grupos: G1 cabeça real, G2 cobertura × precisão, G3 bloco/AE/brinquedo e G4 juízes/geração. Rodaram 12. Dois foram reprovados pelo revisor antes da fila: r4_E-sonda-softmax-em-h e r4_B-intrabloco (a). A parte (b) do B-intrabloco rodou como N0 descritivo.

**GPU medida** (campo `meta.segundos_total` dos JSONs):
- Spark: 26,5 min. C 10,4 (39%), E 9,7 (37%), F 6,5 (24%).
- 3050: 46,6 min.
- Total: 73 min. C 25,5 (35%), E 26,5 (36%), F 19,8 (27%), G 1,3 (2%), A/B/D 0.
- Nenhum ramo passou de 40%. Os controles dos validadores somam cerca de 4 min de 3050 e ficam fora dessa conta.

**Fontes**
- [S:x] = `_spark/calm-fila/r4_x.json`
- [3050:x] = `_laco/fila3050/saidas/r4_x*` (inclui `_lm.json` e `_bracos/`)
- [N0:x] = `rodada4/<x>/resultado_n0*.json`; também `B-saida-ae/resultado_n0.json`, `B-intrabloco/resultado_n0_perfil.json`, `r4_D-pares-e-voto/resultado_{pares_n0,voto_canonico}.json` e `r4_G-deriva-geracao/resultado_gpt2.json`
- [A:cr], [A:cob], [A:bb], [A:jg] = `rodada4/analise_{cabeca_real,cobertura,bloco_brinquedo,juizes_geracao}.json`
- [J] = `rodada4/julgamento/notas_juizes.json` + `_chave/gabarito.json`
- [V:x/lente] = validação adversarial (lentes bug, métrica e recálculo). Scripts citados na validação, por exemplo `r4_C-vazamento-reverso/_validacao_metrica/controle.py`, `r4_G-deriva-geracao/_validacao_metrica/controle.py`, `r4_C-sensibilidade-ES-a-conjunta/_val_ctrl_marginal.py` e `r4_G-paradoxo-TF-cobertura/_revisao/ctl_validador_metrica.py`.

ICs de 95%, por bootstrap por documento, prompt ou contexto, salvo indicação. Todos os números abaixo já incorporam as correções dos validadores.

---

## 1. Resumo (5 linhas)

1. **As amostras do CALM são salada de palavras válidas.** Nas posições abertas, as amostras decodificadas do CALM-XL a T=1 valem −20,4 [−21,0; −19,7] nats/bloco a menos sob a Pythia-1b que as da Pythia-410m. Isso dá cerca de −4,7 nats por token [−5,1; −4,2], com o mesmo número de tokens por bloco. O XL fica abaixo em 298/298 posições. O gap persiste em blocos com 100% das palavras no léxico: −18,4 [−19,6; −17,2] [3050:C-vazamento-reverso, V:C-vazamento/metrica].
2. **Mesma massa, metade da cobertura.** Em 610 posições novas, a Pythia acerta o bloco verdadeiro pelo menos uma vez com mais frequência que o XL: 2,23× [1,75; 2,94] com n=128 amostras. A massa média é igual dentro do IC: 0,93 [0,70; 1,36]. A magnitude depende de n: 1,36× [1,06; 1,87] com n=8 [S:E-cobertura-escala-holdout, A:cob, V:E/metrica].
3. **O déficit é local, não acumulado.** No controle com blocos permutados, a lacuna CALM−Pythia por posição de origem é plana: fim/início 0,99 [0,74; 1,36], inclinação +0,015 [−0,025; +0,055]. O CALM é tão ruim no bloco 1 quanto no 16 [V:G-deriva/metrica].
4. **As duas rotas de N3 da R3 caíram.**
   - Continuar a cabeça oficial com ES no WikiText é adaptação de domínio. Continuar no Pile dá só 0,058 [0,011; 0,120] do ganho de acc_bloco. A cabeça adaptada ao WikiText piora no Pile: Δacc −0,0024 [−0,0043; −0,0008] [S:F-dominio-continuacao].
   - A cabeça AR do brinquedo a 16k passos tem resíduo −0,014 [−0,020; −0,008], contra o ≥+0,10 previsto [3050:F-convergencia-brinquedo].
5. **O juiz se sustenta com dois avaliadores e com o texto normalizado.** Pythia T=1 vence CALM-XL T=1 por 59-0-1 nos dois juízes. A concordância é 0,866 [0,81; 0,92] no global, mas só 0,718 [0,61; 0,82] fora dos itens triviais [J, A:jg].

**Como muda o quadro geral.** A R3 dizia que sobrava "a forma da conjunta". A R4 torna isso concreto:
- O CALM concentra a massa em poucas posições: 95% da massa do XL fica no seu próprio decil de maior c4 [V:G-paradoxo/bug].
- Nas demais posições, as amostras dele são combinações implausíveis de palavras válidas, desde o 1º bloco.
- Não é busca, nem formato, nem fronteira de palavra, nem tokens especiais, nem acúmulo de erro.
- Também não é subtreino da cabeça sob ES no domínio de treino: com lr 1e-5, a curva de validação no Pile é plana.

Um mecanismo candidato, ainda **não testado**, junta três observações:
- O raio mediano da nuvem da cabeça (9,2) passa da distância até a fronteira de decisão do decoder (7,7) [N0:B-saida-ae].
- O decoder decide por argmax independente por posição.
- O ES reage 8 a 17× menos à destruição da conjunta do que à distorção das marginais. Esse dado é exploratório, com 62 posições [V:C-sensibilidade/metrica].

Separar cabeça de decoder é a pergunta central da R5.

---

## 2. Os 14 itens, com veredito pós-validação

| # | Item | Ramo | Resultado principal (IC95%, fonte) | Analista | **Final pós-validação** | O que a validação mudou |
|---|---|---|---|---|---|---|
| 1 | r4_C-subtreino-cabeca-M | C | Avaliado só a 2k passos: o timebox parou o treino em 5566 e o critério era a 8k. Paridade OK (Δforward 0, hash lr0 idêntico, razão inicial 0,99998). ES b/a 0,9928 [0,9915; 0,9942]. acc_bloco 1,202 [1,108; 1,354]. ΔR² +0,0128 [0,0104; 0,0152]. Lift geométrico com controle 0,930 [0,862; 1,009] (n=488). BrierLM aprox. 1,18 [1,115; 1,294] [S:C-subtreino, A:cr] | não promove | **Não promove. "Intermediário" é o padrão a 2k, não um teste do critério de 8k** | Métrica: o lift **não cai**, fica parado. Razão de somas sem seleção 0,978 [0,916; 1,030]. Normalizado pelo teto c3: Δ −0,003 [−0,015; +0,009]. O 0,892 do estrato Πc_k alto é artefato de teto. P2\|P1 ×1,04 [1,02; 1,07] mostra que "só marginais" não está provado; o que vale é "sem evidência de dependência". Bug: nenhum; o estado de 5566 passos não foi avaliado (desperdício de desenho) |
| 2 | r4_F-dominio-continuacao | C/F | WikiText: razão (c−a)/(b−a) em acc_bloco 0,058 [0,011; 0,120] (IC do JSON); ES c/a 1,0000 [0,9998; 1,0002]. Pile holdout: (b) piora, Δacc −0,00235 [−0,0043; −0,0008], ES +0,90% [0,77; 1,04], pior em 112/125 docs. (c) neutro em acc e ES. Curva de validação de (c) no Pile plana (6,4566 → 6,4564) [S:F-dominio-continuacao] | promove (diagnóstico) | **Promove só como diagnóstico: bloqueia o N3-s** | O código gravou "inconclusivo" porque a parêntese "(IC de b no Pile contém 0)" falha: o IC fica todo abaixo de 0. A troca para "domínio" é **arbitragem posterior** e precisa ser declarada. Retirado o argumento "razão ≤1/3 também no Pile (−0,28)", porque lá o denominador é negativo. (c) não é um no-op no Pile: lift 0,916 [0,868; 0,968] e acc_tok +0,9% (IC>0). Vale para lr 1e-5, 2000 passos e 1 semente |
| 3 | r4_C-sensibilidade-ES-a-conjunta | C | Permutação total (marginais idênticas, 372 posições, N=2000): ΔES +0,108% [0,048; 0,184]. ΔVS +0,18%. Δacc_bloco −0,4% [−72; +23]. acc_tok −24,1% [−29,8; −19,0]. Moda −24,9% [−52; −5] [3050:C-sensibilidade] | não promove | **Não promove ("intermediário"). Exploratório** | A métrica principal (acc_bloco) não tem poder: 18 posições com acerto, e as 2 quase determinísticas carregam **~62%** da soma (não 99%). Controle novo (62 posições): por ponto de acc_tok perdido, distorcer as marginais (×1,1–1,2) custa 10 a 21× mais ES do que destruir a conjunta (razão ≈174). O ES é relativamente cego à conjunta, não insensível em geral. O VS também mexe só 0,18%, o que mantém viva a explicação "dependência fraca diante da dispersão" |
| 4 | r4_E-cobertura-escala-holdout | E | 610 posições novas, 61 docs, hash igual nas duas máquinas. Cobertura Pythia/XL 2,23 [1,75; 2,94]; com guarda n≥112, 2,33 [1,85; 3,09]. Massa Pythia/XL 0,93 [0,70; 1,36]. Cobertura XL/M 1,56 [1,32; 1,93]; L/M 1,10 [0,94; 1,31]. Lift com controle no estrato Πc_k≤1e-4: L/M 2,57 [2,20; 3,01], XL/L 1,49 [1,26; 1,77] [S:E-cobertura, 3050:E-cobertura_lm, A:cob] | promove | **Promove (confirmatório do "tudo ou nada")** | Métrica: o "2,2×" vale para n≈128. Com n=8 dá 1,36 [1,06; 1,87]; com n=64, 2,01. A frase "déficit por token CRESCE de k1 a k4" sai: é saturação em k1 (com n=2, −0,03 [−0,16; 0,08]). A P5 continua falsificada. Bug: XL/L > 1 só vale com média geométrica ou mediana (1,63 [1,29; 1,94]); a razão de somas dá 0,90 [0,48; 1,70]. "Cresce de M para L" é robusto; "de L para XL" depende do estimador. Extra: o GPT-2-medium tem massa 0,45× [0,25; 0,73] a do XL, com a mesma fração de posições p>0 |
| 5 | r4_C-vazamento-reverso | C | Posições abertas: XL−Pythia −20,36 [−21,05; −19,66] nats/bloco (média das diferenças pareadas das medianas por posição; mediana das diferenças −19,8). XL−GPT-2m −17,72 [−18,45; −16,97]. M−XL −2,09 [−2,58; −1,64]. OOV XL/Pythia 3,3× [2,8; 4,0]. P2 (topo) falha: −3,25 [−5,0; −1,7], mediana −0,68 [3050:C-vazamento-reverso, S:C-vazamento-reverso_calm] | promove (diagnóstico) | **Promove como diagnóstico. Dá o critério de sucesso de qualquer N3** | Controle novo (60 posições): por token −4,75 [−5,13; −4,24]; em blocos 100% no léxico, −18,4 [−19,6; −17,2]. Não é comprimento, OOV, repetição nem diversidade. Pontuador conferido por forward HF independente (~0,01 nat). **Redação:** trocar "o ES põe massa demais" por "a pipeline cabeça + decoder (argmax por posição) produz blocos implausíveis". O teste não separa cabeça de decoder. "100%" vale contra a Pythia (298/298); contra o GPT-2m, 99,7%. A OOV é comparação relativa, porque o léxico inclui o teste |
| 6 | r4_G-paradoxo-TF-cobertura | G | Cobertura Pythia/XL 2,01–2,07 nas 6 variantes (V1 2,01 [1,77; 2,36]). Massa 0,93 [0,71; 1,20]. κ4 0,96–0,97 (M, XL, GPT-2). Fora do decil topo por c4_Pythia: XL/Pythia 1,65 [0,96; 2,51]. Inclinação (b) nula: XL −0,18 [−0,42; 0,57] [N0:r4_G-paradoxo] | não promove | **Não promove (exploratório). A previsão ≤0,6 falha; "sentido oposto" sai** | Bug/métrica: o decil por c4_Pythia divide as 64 amostras com p_Pythia, então não é "sem olhar o desfecho". Com decil pelo GPT-2 (independente), dá 1,41 [0,86; 2,17], compatível com 1. Com decil pelo CALM-M: 0,68 [0,40; 1,02] fora do topo e 1,24 no topo. A formulação segura é: a massa do CALM se concentra em posições fáceis **para o CALM**, que não coincidem com as fáceis para um LM AR |
| 7 | r4_A-fronteira-palavra | A | Razão de razões da cobertura (meio de palavra / fronteira) 0,84 [0,61; 1,17], previsto 1,5; com guarda n≥56, 0,94 [0,68; 1,34]. M no meio 0,62 [0,42; 0,93]. Terminar no meio de palavra aumenta a acurácia própria: 2,31 [1,24; 4,04] [N0:r4_A-fronteira-palavra] | falsificada | **Falsificada. O ramo A sai da carteira com evidência** | Sem validação dedicada (N0, item não "importante"). Exploratório: o déficit é menor nos blocos com dígito (0,47 [0,31; 0,68]); ele está no texto lexical aberto, coerente com o item 5 |
| 8 | r4_F-convergencia-brinquedo | F | Resíduo do ar16k sobre a reta trivial (eixo nll) −0,014 [−0,020; −0,008], previsto ≥+0,10. ar16k − passos16k: nll −0,059 [−0,062; −0,056], dist_sigma −0,073 [−0,108; −0,038]. es_rep8 − es2k +0,297 [0,280; 0,312], ~91% do ganho de 16k. E1-3 falsificada: es_b0.25 ganha cobertura (tv_cobertura −0,127 [−0,144; −0,111]) [3050:F-convergencia, A:bb] | falsificada | **Falsificada. O N3-a perde a base** | Métrica: reta local só com braços ES a 16k (3 sementes do passos16k + es_rep8), sem extrapolação: resíduo ar16k −0,067 (nll) e −0,060 (dist_sigma). Em frac_moldes a AR **empata** (0,497 contra a média de 0,499 das 3 sementes; faixa 0,465–0,530), então "a AR fica pior" sai. Em TV conjunta, TV marginal e nll a AR ainda ganha das 3 sementes do ES β=1, mas perde para o **es_b0.25_16k** (moldes 0,588, TV 0,480, nll 8,95), vencedor não previsto. Bug: mesmo AE (md5 igual), mesmo código; reprodução da R3 a 2k exata |
| 9 | r4_B-saida-ae | B | (a) Blocos com id ≥128000 no M: 0,133% [0,095%; 0,174%] (25 pad, 18 EOS em 31.680; BOS 0%). (b) Spearman(‖Δμ‖, Hamming) 0,901 [0,898; 0,904]; razão h1/h4 0,490 [0,487; 0,494]; fronteira nas direções da cabeça / aleatórias 0,791 [0,769; 0,810]. Raio mediano da nuvem da cabeça 9,2 > distância mediana até a fronteira 7,7 [N0:B-saida-ae] | não promove | **Não promove. (a) nulo mantido: "não é bug" vale também para a saída. (b) "intermediário" pela regra formal** | Sem validação dedicada. O b1 é quase mecânico (controle sem AE dá ρ 0,918). A condição do brinquedo r4_F-ES-espaco-decoder (ρ<0,35) **não** é satisfeita. O achado lateral do raio (9,2 > 7,7) é a peça que liga ao item 5 |
| 10 | r4_G-juiz2-normalizado | G | (a) Concordância 0,866 [0,81; 0,92], κ 0,77; sem XLT1, 0,718 [0,61; 0,82], κ 0,56. (b) Pythia T=1 > CALM-XL T=1: 59-0-1 nos dois juízes com texto normalizado (Wilson inf. 0,939) e 59-0-2 com texto cru. XL>M_G 18-4-10 e 19-4-9 (0,82; Wilson inf. 0,615 e 0,629). (c) dedup 0,740 [0,68; 0,81] contra bruta 0,576, dif. +0,164 [0,107; 0,215] [J, A:jg] | promove | **Promove (a) e (b): o G-T1 vai para os slides. (c) corrigida: a dedup é retirada como triagem** | Bug: a "combinada 0,50" é artefato de um NaN (item r3je8cf9d9ea5, lado vazio); corrigida, dá 0,853 [0,82; 0,89] e cumpre ≥0,80, mas é puxada por Δrep4. O baseline rep4 conta empate como erro; corrigido, dá 0,651 (não 0,42). A regra trivial "menos repetitivo, senão ppl bruta" acerta 0,827 e domina a dedup por +0,088 [0,03; 0,14]. As 1079 observações misturam R2/R3/R4; só a R4 dá dedup 0,847, bruta 0,773. Métrica: "norm − cru = 0 [0;0]" é teto, não medida de efeito; o controle CRU também passou pela limpeza de artefatos. Com cluster por prompt, Wilson inf. ~0,89. Calibração Pythia T=1 × top-p 0,9: 0,19–0,32 por juiz |
| 11 | r4_D-pares-e-voto | D | (a) pen_0.5 × oficial com \|Δrep4\|≤0,05: 3V/6D/11E nos 2 juízes, 0,33 (Wilson [0,05; 0,70] e [0,12; 0,77]; por prompt [0; 1]). XL × M_G com repetição igual: 11V/0D/5E (Wilson inf. 0,57 e 0,61). (b) Voto por texto canônico × tupla: 0 fusões em 100 posições × 2000; fallback 62,5% nos dois [N0:r4_D-pares-e-voto, J] | não promove | **Não promove. D fecha para a pen_0.5 e para o voto canônico** | Sem validação dedicada. Poder muito baixo (9 e 11 não-empates); "D fecha" vale pela previsão registrada, não por um IC estreito. A chave de bytes foi conferida à mão: a falta de fusões é real |
| 12 | r4_G-deriva-geracao | G | Lacuna XL−Pythia (32 prompts, 16 blocos), fim/início: GPT-2 0,83 [0,70; 0,98]; Pythia 0,77 [0,66; 0,89]. Contra o humano (fim/início): GPT-2 0,94 [0,82; 1,10], Pythia 0,86 [0,74; 1,00] [N0:r4_G-deriva-geracao/resultado_gpt2, 3050:G-deriva-geracao] | promove (diagnóstico) | **Promove como diagnóstico ("local, não acumulado"), com a evidência trocada** | Métrica: a NLL do CALM é **plana** (+0,018 [−0,017; +0,052]). A queda da lacuna vem da Pythia T=1, que piora +0,9 nat. O pontuador tem artefato de posição (tokens embaralhados vão de 10,3 a 8,4). O critério ">2×" era quase inatingível por saturação. A evidência certa é o controle por origem: fim/início 0,99 [0,74; 1,36]. Os ~4 nat/token do bloco 1 incluem incoerência com o contexto (fora de ordem, ~1,9). Recálculo/bug: os números contra o humano estavam em início/fim e foram invertidos aqui; sinal corrigido: NLL_Pythia − NLL_humano vai de +0,42 a +0,98 |
| 13 | r4_E-sonda-softmax-em-h | E | **Não rodou.** Reprovado pelo revisor G1 antes da fila: com piso 1/N, o CALM fica em ≤7,6 nats, e "latente" ou "h" ficam inalcançáveis, ou seja, a previsão não é falsificável. Também: sonda linear sem convergência; Pythia exata só nas posições alinhadas [`r4_E-sonda-softmax-em-h/PLANO.md`, seção Revisão] | — | **Não rodou (reprovado). Vai redesenhado para a R5** | O crítico o tratou como "nunca enfileirado"; na verdade foi reprovado com motivo registrado. Desenho para a R5 está no PLANO: E[p] linear do bloco sem piso, só posições alinhadas em k=1, convergência exigida |
| 14 | r4_B-intrabloco | B | (a) **Não rodou**: reprovado (os dois lados são marginais por posição, então Δ_k não enxerga dependência). (b) N0 descritivo: perfil ck1/ck4 do CALM / GPT-2 = M 0,507 [0,444; 0,569], XL 0,646 [0,562; 0,733]; contra a Pythia, M 0,711 [0,642; 0,786], XL 0,905 [0,830; 0,985]. XL/M 1,27 [1,17; 1,38]. c1_M − c1_GPT-2 −0,039 [−0,051; −0,026] [N0:B-intrabloco/resultado_n0_perfil] | — | **(a) não rodou. (b) descritivo, sem validação** | A previsão ≤0,6 passa só para M × GPT-2; falha para o XL e contra a Pythia. O perfil do CALM é mais plano que o dos LMs e se aproxima deles com a escala. O desenho válido de (a) (frequência condicional ao prefixo verdadeiro) exige salvar os blocos por amostra do CALM-M na Spark |

**Placar final (14):**
- **5 promovem**, todos como diagnóstico ou instrumento: F-domínio, E-cobertura, C-vazamento, G-juiz2 (a,b) e G-deriva.
- **2 falsificadas:** F-convergência (N3-a) e A-fronteira.
- **5 não promovem:** C-subtreino, C-sensibilidade, G-paradoxo, B-saída-AE e D-pares-e-voto.
- **2 não rodaram:** E-sonda-softmax e B-intrabloco (a), reprovados no desenho. A parte (b) do B-intrabloco ficou descritiva.

Nenhuma **intervenção** passou no critério e nas validações. Todas as validações mantiveram o veredito; nenhuma refutou. Sete corrigiram a redação ou a evidência: C-subtreino (lift parado), F-domínio (arbitragem declarada), E-cobertura (n e estimador), C-vazamento (cabeça+decoder), G-paradoxo (decil enviesado), G-juiz2 (c, bugs) e G-deriva (controle por origem).

---

## 3. Juiz

- **Desenho.** 2 juízes subagentes Claude, cegos à origem e à normalização, em 257 itens cada (231 experimentais), com ids iguais aos do gabarito [J].
- **Concordância.**
  - Global: 0,866 [0,81; 0,92], κ 0,77; 0,944 sem empates.
  - Sem os 121 itens XLT1, onde é 1,00: 0,718 [0,61; 0,82], κ 0,56.
  - Por conjunto: XL-MG 0,688; Pp09 0,68–0,72.
  - Juiz 1 da R3 × juízes da R4, em 125 itens crus: 0,864 e 0,824; sem XLT1, 0,75 e 0,67 [A:jg, V:G-juiz2/recalculo].
  - Lote D: pen 0,90 (κ 0,82); XL-MG-rep 0,875 (κ 0,80).
- **Controles, todos limpos.** Humano × loop 17/17 nos dois juízes. Par idêntico com empate em 9/9. Fração de A 0,495 e 0,485, dentro de 0,40–0,60. Os juízes não se copiam: nenhum item é idêntico em todos os campos [V:G-juiz2/bug].
- **Efeito principal.** Pythia T=1 > CALM-XL T=1 por 59-0-1 (normalizado) e 59-0-2 (cru) nos dois juízes. Wilson inferior 0,939; com cluster por prompt, ~0,89. Os dois ficam acima do critério de 0,85.
- **Limites.**
  - Os 2 juízes são o mesmo modelo, então a concordância é um teto.
  - Nos conjuntos difíceis (XL-MG, Pp09) ela fica abaixo de 0,8. Por isso XL>M_G (0,82) confirma só a direção, e é a mesma amostra da R3.
  - Os juízes não devolveram nota por lado, só um campo "coerência" por item: médias de 2,5 nos pares XLT1, 1,3–1,5 em XL-MG e ~5 no humano-loop.
  - Ficaram sem rejulgar 111 dos 236 itens crus da R3: o nulo XL s0/s1, o nulo M_G/M_D e o filtro.
  - O NORM − CRU não testa a limpeza de artefatos, porque o CRU também foi limpo.

---

## 4. Lacunas do crítico (com correções do sintetizador)

| # | Lacuna | Situação conferida | Teste mais barato | Na R5? |
|---|---|---|---|---|
| 1 | Sonda softmax em h nunca rodou: é o único teste direto de "limite em h × caminho latente" | **Corrigida:** foi reprovada pelo revisor G1 (previsão não falsificável com piso 1/N), não esquecida | Rodar com o desenho do revisor: E[p] linear do bloco sem piso, k=1 só nas posições alinhadas, convergência exigida, veredito negativo escrito como "não lido linearmente de h". M, ~6 min | Sim (E) |
| 2 | "N3-a perde a base" vem só do brinquedo; ES β=0,25 a 16k é o vencedor não previsto e contradiz "β pequeno = contração" (que era de 2k) | Procede. es_b0.25_16k: moldes 0,588, TV 0,480, nll 8,95; ganha cobertura | (i) es_b0.25_16k nas sementes 1 e 2, mais `encolhe.py` (3050, ~7 min). (ii) Só se (i) sobreviver: β=0,25 contra β=1 na cabeça real, 2k passos, **no Pile**, no laço já validado do C-subtreino (Spark, ~10 min) | Sim (F); (ii) condicional |
| 3 | B-intrabloco (a) não rodou | **Corrigida:** foi reprovado por desenho (estimador marginal), não falta "só corrigir e rodar" | Desenho do revisor: p̂(t_k \| t_<k) por contagem de prefixo, com N=2000 nos dois lados. Exige salvar os blocos por amostra do CALM-M (Spark, ~3 min) | Sim (B), prioridade baixa |
| 4 | O vazamento não separa cabeça de decoder; o B-saída-AE já aponta o raio 9,2 > 7,7 | Procede. É a pergunta central | Nas 60 posições abertas, decodificar e pontuar com a Pythia-1b: (a) argmax dec(μ_cabeça); (b) z verdadeiro + ruído isotrópico do mesmo raio; (c) amostras da cabeça. Base: `_validacao_metrica/controle.py`. CALM-M na 3050, ~4 min | **Sim, prioridade 1 (B)** |
| 5 | Domínio apoiado só na razão de acc_bloco; ninguém mediu se a cabeça adaptada mexe no vazamento ou na cobertura | Procede | Vazamento reverso + cobertura n=128 com os dois `.pt` (b, c) e a oficial, nas mesmas 60 posições. CALM-M, 3050, ~5 min | Sim (C) |
| 6 | "ES cego à conjunta" tem 1 modelo e 62 posições, e a explicação concorrente (dispersão) segue aberta | Procede | No brinquedo (conjunta conhecida e forte): permutação por coordenada nas amostras da distribuição verdadeira e nas da cabeça treinada, contra "inflar ×1,1". CPU/3050 | Sim (F/C, N0) |
| 7 | "Dependência cresce com a escala" depende do estimador | Procede (XL/L por razão de somas 0,90 [0,48; 1,70]) | Colisões condicionais c2/c1, c3/c2, c4/c3 por modelo, sem pseudo-contagem, bootstrap por documento, sobre `r4_E-cobertura-escala-holdout.json`. CPU, minutos | Sim (E, N0) |
| 8 | "Não está na busca" só compara T=1 com T=1 | Procede | 30 pares de XL com voto N=20.000 (`_spark/calm-fila/e8_xl_fp32.json`) contra Pythia T=1, com 2 juízes cegos. Sem GPU | Sim (D, juízes) |
| 9 | Bugs em dedup.py (NaN, empate rep4) | Procede, números corrigidos acima | Corrigir (descartar não finitos, empate = 0,5), recalcular e registrar a regra híbrida como triagem oficial. Segundos de CPU | Sim (G, N0) |
| — | Reabrir B-reprojeção (N0) e C-teto-ES-oráculo | Procede para N0 | Spearman com IC entre ‖z − enc(dec(z))‖ e log p reverso por amostra (junto com a lacuna 4). C-teto-ES-oráculo fica como reserva da 3050 | Sim (B, N0); reserva |

**Conclusões que hoje se apoiam numa só métrica** (vão para os slides com essa ressalva):
- domínio: razão de acc_bloco;
- cegueira do ES: ΔES em 62 posições de controle;
- escala da dependência: lift geométrico;
- "não está na busca": só T=1;
- "não acumula": controle por origem com um pontuador (GPT-2).

---

## 5. PROPOSTA DA RODADA 5 (não implementada)

**Princípio.** Nada sobe para N2. A R5 testa o mecanismo candidato (dispersão da cabeça × margem do decoder), mede com as métricas que fecham com o juiz (vazamento reverso e cobertura) as cabeças que já existem, e checa a única pista nova de objetivo (ES β pequeno a 16k). Todo ramo aberto recebe ≥1 item barato. O A fica fora: congelado com evidência.

**Prazo.** O job 4217 termina em 08/12 às 12:05. Orçamentos estimados pelo sintetizador, não medidos.

### 5.1 Carteira (teto 40% por ramo)

| Ramo | Item (id proposto) | Nível / máquina | GPU est. (min) | Critério a registrar |
|---|---|---|---|---|
| B | **r5_B-cabeca-vs-decoder** (lacuna 4; prioridade 1) + N0 B-reprojeção | N1 / 3050 (CALM-M fp32) + CPU | 4 | Se z verdadeiro + ruído isotrópico do raio da cabeça ficar a ≤5 nats do vazamento das amostras do M (mediana −36,7), o vazamento é dispersão + decoder. Se ficar a ≤5 nats do bloco verdadeiro (−12), é a forma da conjunta da cabeça. argmax dec(μ_cabeça) entra como terceiro ponto. B-reprojeção: Spearman(‖z − enc(dec(z))‖, log p reverso) com IC excluindo 0 → filtro por reprojeção vira N1 na R6 |
| B | r5_B-intrabloco-condicional (lacuna 3; desenho do revisor) | N1 / Spark (salvar blocos M) + 3050 | 3 | Déficit condicional (CALM − GPT-2) em p̂(t_k \| t_<k) positivo e crescente com k, IC por texto excluindo 0, com regra registrada para prefixos raros |
| C | **r5_C-vazamento-cabecas** (lacuna 5) | N1 / 3050 | 5 | Para (b) e (c) contra a oficial: Δ vazamento reverso e Δ cobertura n=128 com IC. Se acc_bloco +20% não mexe no vazamento (IC contém 0), registrar "acc_bloco não é métrica de sucesso para N3" |
| C | r5_C-sensibilidade-reteste | N1 / 3050 | 5 | Principais: acc_tok e moda. Régua: braço "inflar ×1,1" e ruído 0,3σ. 372 posições. ES por ponto de acc_tok perdido na permutação ≤1/5 do da régua marginal, com IC |
| E | **r5_E-sonda-softmax-v2** (lacuna 1) | N1 / Spark (M) | 6 | Desenho do revisor G1. Limiares em E[p] do bloco, sem piso, e CE em k=1 só nas alinhadas, com convergência exigida. Registrar antes os limiares de "latente" e de "não lido linearmente de h" |
| E | r5_E-colisoes-condicionais (lacuna 7) | N0 / CPU | 0 | c_{k}/c_{k−1} por modelo, IC por documento. XL > L em pelo menos um k com IC excluindo 1 → "cresce com a escala" passa a valer em 2 métricas |
| F | **r5_F-beta-pequeno-16k** (lacuna 2i) + brinquedo de sensibilidade do ES (lacuna 6) | N1 / 3050 + CPU | 7 | es_b0.25_16k nas sementes 1 e 2: frac_moldes > passos16k com IC>0 nas 3 sementes, **e** o ganho sobrevive ao encolhimento (moldes não sobem ao encolher). Lacuna 6: ΔES por acc perdido, conjunta verdadeira contra cabeça |
| F | r5_F-beta-real-pile (lacuna 2ii; **só se** o anterior passar) | N1-treino curto / Spark | 10 | β=0,25 contra β=1, 2k passos, no Pile, mesmo laço e mesma paridade do C-subtreino. Precisão reversa sobe com IC>0 **sem** perda de cobertura n=128 (IC da razão contém ou excede 1) |
| G | r5_G-dedup-corrigido (lacuna 9) + r5_G-vies-RB-N (R3, adiado) | N0 / CPU + N1 / Spark | 2 | Triagem híbrida registrada como oficial se ≥ dedup com IC>0 depois da correção. vies-RB-N: critério da R3 §5 |
| G | r5_G-juiz3-outro-modelo (limite "mesmo modelo") | juízes | 0 | Um 3º juiz de outro modelo Claude, só nos conjuntos difíceis (XL-MG, Pp09), com nota por lado. Concordância ≥0,7 com os juízes da R4 |
| D | r5_D-melhor-decodificador-vs-Pythia (lacuna 8) | juízes / sem GPU | 0 | Pythia T=1 vence o XL com voto N=20.000 em ≥0,85 (Wilson inf. >0,7) → "não está na busca" vale para qualquer decodificação testada; se não, o slide restringe a T=1 |

**GPU total estimada: ~42 min**, dos quais 10 são condicionais.

| Ramo | GPU (min) | Fração (com o condicional) | Fração (sem) |
|---|---|---|---|
| F | 17 | 40% | 22% |
| C | 10 | 24% | 31% |
| B | 7 | 17% | 22% |
| E | 6 | 14% | 19% |
| G | 2 | 5% | 6% |
| D, A | 0 | 0% | 0% |

Se o F passar de 17 min, corta-se primeiro o brinquedo de sensibilidade, que vai para a CPU. A reserva da 3050 é r4_C-teto-ES-oráculo (~5 min), que só entra se sobrar sem estourar o teto de C.

### 5.2 O que sobe para N2

**Nada.** Nenhuma intervenção passou no critério **e** nas validações.
- Os 5 promovidos são diagnósticos ou instrumentos, sem braço de intervenção.
- A pen_0.5 continua barrada: 3V/6D/11E com repetição igual.

### 5.3 O que congela (o crítico pode reabrir)

**Fechados nesta rodada:**
- **Ramo A inteiro**: a fronteira de palavra foi falsificada (0,84 [0,61; 1,17]); 2 rodadas sem nada que promova.
- **N3-s** na forma "continuar a cabeça oficial com ES no WikiText": é adaptação de domínio. Vale para lr 1e-5 e 2k passos.
- **N3-a** na forma "cabeça AR no bloco": falsificada no brinquedo a 16k.
- **D**: pen_0.5 e voto por texto canônico fechados de vez. O D continua congelado para GPU e só recebe juízes.
- **G-deriva** (acumulação de erro): não acumula.
- **B-saída-AE (a)**: tokens especiais são higiene, não causa.
- O brinquedo **r4_F-ES-espaco-decoder**: a condição ρ<0,35 não foi satisfeita (ρ = 0,90).
- O mecanismo "afiado nas posições quase determinísticas" (G-paradoxo).
- A métrica **dedup como triagem** (dominada pela regra híbrida).
- O **lift geométrico como única medida** de escala da dependência.

**Reabertos só como N0/N1:** B-reprojeção (junto do r5_B-cabeca-vs-decoder) e C-teto-ES-oráculo (reserva).

**Continuam congelados:** E-kvcache, D-densidade, E-contexto-longo, E-escala-local-global, D-centroide-medoide, D-filtro, F "ES+λ·CE ingênuo", C-excesso-loop como alarme, cabeça maior com ES, além dos itens fechados na R3 (B-ae, E-paridade, C-bf16 como regra, G-CRN, C-previsibilidade, E-cascata-T, B-posição, B-grade (3), tr Cov/tr Σ, J ajustado).

### 5.4 N3/N4 para o Gustavo decidir de manhã (sem implementar)

1. **N3-s (continuar a cabeça oficial com ES puro): NÃO recomendado.**
   - O ganho no WikiText é domínio: razão 0,058 [0,011; 0,120].
   - No Pile, a cabeça oficial já está no ótimo do ES para lr 1e-5.
   - Ressalva: lr maior ou outro orçamento não foram testados.
2. **N3-a (cabeça AR no bloco): NÃO recomendado.** Resíduo −0,014 [−0,020; −0,008] no brinquedo a 16k.
3. **N3-β (novo candidato condicional): fine-tune da cabeça do CALM-M com ES β=0,25, 1–2 h na Spark, contra ES β=1 com os mesmos passos e dados do Pile.**
   - Condição: r5_F-beta-pequeno-16k passa nas 3 sementes e sobrevive ao encolhimento, **e** r5_F-beta-real-pile mostra precisão reversa subindo sem perda de cobertura.
   - Avaliação: vazamento reverso, cobertura n=128, BrierLM e juiz cego com 2 juízes.
4. **Se r5_B-cabeca-vs-decoder apontar dispersão + decoder** (ruído isotrópico do raio da cabeça reproduz o vazamento):
   - o caminho barato é N1: filtro por reprojeção ou encolhimento treinado da nuvem, julgado pela precisão reversa;
   - **N4 "AE com margem maior"** (retreino do autoencoder com ruído maior em z) passa a ter base teórica, mas é caro e não cabe antes de 08/12 12:05. Fica como proposta para depois da apresentação.
5. **N4 LoRA no backbone: não recomendado.** A sonda em h (r5_E-sonda-softmax-v2) ainda não respondeu. O teto do oráculo da R3 continua em 0,162 [0,143; 0,182].
6. **Novo job de 2 dias após 08/12 12:05: não se justifica hoje.** Só se o item 3 disparar na R5. Caso contrário, o tempo vai para os slides.

**Para os slides de 09/12**

*Pode dizer:*
- "O déficit está na distribuição do modelo, não na busca a T=1" (59-0, 2 juízes, normalizado). A busca com voto N=20.000 ainda não foi julgada contra a Pythia.
- "Mesma massa, metade da cobertura com ~128 amostras" (2,23 [1,75; 2,94]; massa 0,93 [0,70; 1,36]).
- "As amostras do CALM são combinações implausíveis de palavras válidas" (−20 nats/bloco, −4,7 nats/token, 100% das posições).
- "Não é acúmulo de erro: o CALM é tão ruim no 1º bloco quanto no 16º."
- "Continuar a cabeça com ES no WikiText é adaptação de domínio, não correção da conjunta."
- "No brinquedo, a cabeça AR não supera o ES com treino suficiente."
- "Não é bug: tokens especiais 0,13%; fronteira de palavra não explica."
- Exploratório: "o ES reage 10–20× menos à destruição da conjunta do que à distorção das marginais".

*Não dizer:*
- "o ES põe massa demais em blocos implausíveis" (cabeça e decoder não foram separados);
- "a lacuna cai ao longo da geração";
- "a dependência cresce M<L<XL" (só M→L é robusto);
- "o lift cai com a continuação";
- "falsificado no sentido oposto" (G-paradoxo);
- "2,2× é constante";
- "o déficit cresce de k1 para k4";
- "a dedup é a métrica de triagem";
- "normalização tem efeito 0,00";
- e continuam valendo os "não dizer" da R3 ("limite do modelo", "é a cabeça", "inflação", etc.).
