# Laço CALM: relatório da rodada 2

06–07/12/2026, modo noturno. 12 itens: 8 na fila da Spark, 4 N0 em CPU, a referência LM do G-busca na 3050 e um lote de juízes cegos com 260 itens.

Abreviações das fontes:
- [S:x] = `_spark/calm-fila/r2_x.json`
- [3050] = `_laco/fila3050/saidas/r2_G-busca-x-modelo-v2_lm.json`
- [N0:x] = `_laco/rodada2/x/resultado_n0.json` ou `rodada2/analise_n0.json`
- [J] = `rodada2/julgamento/notas_juizes.json` + `_chave/gabarito.json`
- [V:x/lente] = validação adversarial, com script na pasta do item ou em /tmp do Linux

Os ICs são de 95%. Salvo indicação, vêm de bootstrap pareado por prompt, documento ou posição.

---

## 1. Resumo (5 linhas)

1. O juiz cego, agora com âncora, ordena humano > Pythia-410m > CALM-XL > CALM-M. Humano > Pythia ficou em 99% [0,97; 1,00], Pythia > XL em 97% [0,89; 1,00] e XL > M em 75% [0,63; 0,87] [J]. Isso mostra que a escala ajuda, mas pouco: o texto escolhido do XL tira nota ~1,7 em 1–5, contra 3,4–3,9 da Pythia.
2. Trocar a regra de decodificação continua sem resolver. O centróide perde para o oficial em 97% dos pares (pref. 0,033 [0,008; 0,063]) e o medoide em 80% (0,20 [0,11; 0,29]) [S:D-centroide-medoide, J]. A penalidade latente só reduz um sintoma: ganha desempates entre textos de coerência 1 porque repete menos [V:D-penalidade/metrica].
3. Aumentar a cabeça sobre o mesmo h não ajuda sob o energy score: ES 4×/1× 0,998 [0,9975; 0,9984] [S:H-sonda-cabeca]. O ES também se mostrou cego em dois pontos:
   - à decodificabilidade: cabeças com ES igual decodificam 4× pior;
   - à dependência conjunta: no brinquedo, a cabeça ES fica a <1% do ES do oráculo e mesmo assim tem razão de MI ~0,41 [V:F/bug].

   A alavanca mais sustentada passou a ser o **objetivo**, e não a capacidade nem o amostrador.
4. A dependência entre as posições do bloco cresce com a escala. O ganho XL−M é +0,36 [0,30; 0,42] em razão de MI, ou ~0,28 [0,23; 0,33] depois de ajustar pela entropia marginal [S:C-quimeras-escala, V]. Os níveis absolutos dessa métrica não são interpretáveis: o estimador satura com a entropia, o que invalidou o B-ruido-z-mi.
5. A pergunta "busca × modelo" voltou a ficar **sem resposta**. O R do G-busca não discrimina: o GPT-2, julgado nas próprias amostras, dá R_self 0,14, abaixo do CALM [V:G-busca/metrica]. A frase "limite do modelo" não deve ir para os slides.

**Como muda o quadro de por que o CALM não gera texto coerente.** A rodada 1 apontava "objetivo/cabeça → blocos-quimera". Agora:
- Ficou excluído que seja capacidade da cabeça (H), autopreferência de estilo (E-cascata) ou falta de uma regra de decodificação melhor (D).
- Ganhou peso a combinação de dois fatores: (a) o ES, que não pune amostras com dependência errada nem blocos indecodificáveis; (b) a escala do backbone, que melhora a dependência e a coerência de forma lenta e ordinal.
- A concentração da cabeça acompanha a previsibilidade do contexto e a cópia. Os loops seguem sendo sintoma.

---

## 2. Os 12 itens, com veredito pós-validação

| # | Item | Ramo | Resultado principal (IC95%, fonte) | Veredito do analista | Veredito final pós-validação | O que a validação mudou |
|---|---|---|---|---|---|---|
| 1 | G-busca-x-modelo-v2 | G | R por caractere M 0,169 [0,102; 0,223], L 0,258 [0,206; 0,302], XL 0,328 [0,274; 0,373]. XL−M +0,159 [0,115; 0,211]. Embaralhado R 0,74 / 0,85 / 1,01 [S:G-busca-x-modelo-v2_{m,l,xl}, 3050] | não promove (guarda 1) | **Não promove. A interpretação "limite do modelo" foi refutada** | Lente métrica: o GPT-2 contra as próprias amostras T=1 dá Δ 0,180 [0,123; 0,240] nat/car, ou R_self ≈ 0,14, abaixo do CALM. O teste não separa busca de modelo. Recálculo: o piso de 54–58% é o pior caso (embaralhado); humano e T=1 ficam em 30–43%, ainda >10%. Bug: 1–2 de 32 gerações T=1 inválidas por semente (nanmean) |
| 2 | A-fase-grade | A | ΔPLL_RB fase1 −0,175 [−0,318; −0,009]; fase2 −0,021 [−0,213; 0,162]; fase3 −0,035 [−0,195; 0,112]. Com Bonferroni, fase1 [−0,345; 0,033] [S:A-fase-grade] | não promove | **Não promove (nulo)** | Sem validação dedicada. Lateral útil: excesso de P_RB(' the') na pos4 sobre pos1–3 de +0,013 [0,010; 0,017] em teacher forcing, contra −0,0007 nos dados |
| 3 | C-quimeras-escala | C/E | Razão de excesso de MI (N=2000): M 0,332 [0,276; 0,395], L 0,559 [0,494; 0,631], XL 0,688 [0,609; 0,773]. XL−M +0,356 [0,299; 0,419]. N=500: XL−M +0,449 [0,368; 0,538]. GPT-2 1,38 [1,19; 1,60] [S:C-quimeras-escala] | falsificada | **Falsificada. Dispara "escala resolve parcialmente" e abre hipótese em E** | As 3 lentes confirmam. ~20–30% do efeito vem de o XL concentrar mais massa: ajustado por Δh_marg, XL−M = 0,28 [0,235; 0,328]. Níveis absolutos não calibrados (GPT-2 1,38; mediana por posição do XL 0,51 < 0,6). A alternativa no PLANO usa "ou", não "e" |
| 4 | E-cascata-controle | E/C | log(colisão) no passo 16 − humano: CALM T=1 sem loop −1,61 [−3,82; 0,31]; Pythia T=0,5 +7,92 [4,67; 11,05]; CALM T=0,5 +6,62 [2,62; 10,11]; humano com 2 blocos repetidos +0,31 [−2,75; 3,47]; humano em loop +10,47 [6,69; 13,36]; Pythia − CALM T=0,5 +1,30 [−1,17; 3,94] [S:E-cascata-controle] | falsificada | **Falsificada (autoconsistência). A leitura post hoc "previsibilidade do contexto" saiu reforçada** | Contextos sem nenhuma repetição de 4-gramas concentram tanto quanto os outros (Pythia +9,54; CALM T=0,5 +9,50), e o efeito já aparece no passo 2 [V/metrica]. A cópia não é nula: passos 13–16 dão +1,39 [0,25; 2,54], mas não chegam ao limiar de +3. A "desconcentração" do T=1 é limitada pelo piso (40% dos prompts no piso) e é secundária |
| 5 | H-sonda-cabeca | C/F | ES 4×/1× 0,9980 [0,9975; 0,9984]; 4×/oficial 0,9964 [0,9946; 0,9983]; 1×/oficial 0,9985 [0,9967; 1,0003]. R² oficial 0,110, ridge 0,118, 4× 0,122, MLP 0,142; MLP−ridge 0,0238 [0,0221; 0,0257]. Acurácia de bloco MLP−oficial +0,11 p.p. [−0,01; 0,23] [S:H-sonda-cabeca] | promove ("limite no h") | **Confirmado com escopo reduzido: "sob o ES e com 2500 passos, uma cabeça maior não ajuda"** | Sem bug. O ES não distingue uma cabeça subtreinada: as retreinadas decodificam blocos por amostra a 0,18–0,22%, contra 0,88% da oficial. A MLP com MSE supera a oficial em R² (+0,032 [0,030; 0,035]) e em token (+2,6 p.p. [2,4; 2,9]); o ganho vem do objetivo. As curvas ainda desciam no fim. Corrigido o ruído de MC da média de 64 amostras (~0,016 de R²), MLP, 4× e oficial ficam a ≤0,016 entre si. O limiar de 5% era inalcançável por construção. Retreinadas em WikiText, oficial no Pile (viés de domínio). Não autoriza "o h é o limite" |
| 6 | D-centroide-medoide | D | Preferência contra o oficial: centróide 0,033 [0,008; 0,063], medoide 0,20 [0,11; 0,29]. Repetição de 4-gramas: centróide +52 p.p. [+44; +60], medoide +12 p.p. [+0,6; +22]. ppl (razão geométrica) 0,20× [0,09; 0,42] e 0,72× [0,44; 1,24] [S:D-centroide-medoide, J] | falsificada | **Falsificada** | As 3 lentes confirmam. Centróide: loop por busca do modo; com comprimento igual, pref. 0,014 (n=18). Concordância de 87% com κ = 0, porque o juiz1 escolheu sempre o oficial. Medoide: a degeneração é sobretudo dígitos e pontuação, invisível à repetição de 4-gramas. Nos pares em que o medoide não repete mais que o oficial, pref. 0,36 [0,20; 0,55] (post hoc). A ppl GPT-2 é enganada pela repetição |
| 7 | D-penalidade-latente | D | pen_0.5: pref. 0,655, Wilson da média [0,47; 0,80], cluster [0,51; 0,80]; Δrep −5,2 p.p. [−13,3; +3,2]; ppl 1,00× [0,63; 1,71]. pen_1: pref. 0,638, Wilson [0,457; 0,787]; Δrep −12,2 p.p. [−22; −3]; ppl 1,31× [0,74; 2,28] (viola a guarda) [S:D-penalidade-latente, J] | inconclusivo | **Não promove (sinal favorável, n insuficiente, sem controle nulo)** | Lente métrica: só 3 a 6 das 29 vitórias de pen_0.5 têm coerência ≥2. É desempate entre textos incoerentes por "repete menos", não coerência. Lente bug: as trajetórias divergem cedo (prefixo ~10 palavras), então o par vira "duas amostras" e falta o controle "oficial com outra semente × oficial". A previsão "<60%" não foi falsificada, porque os ICs incluem esses valores. Massa do bloco 0,5728 → 0,5716 |
| 8 | G-ancora-pythia | G | Humano > Pythia 0,991 [0,973; 1,00]; Pythia > XL 0,966 [0,893; 1,00]; Pythia > M 1,00; XL > M 0,75 [0,633; 0,866]. Wilson por juiz para XL > M: [0,58; 0,88] e [0,56; 0,87] [S:G-ancora-pythia, J] | promove | **Promove (a âncora funciona). XL > M fica como evidência "ordinal e modesta"** | Nota do XL escolhido ~1,7 (1,65–1,76), não 1,5–1,6. A guarda de formatação falhou formalmente (2 pares com '@', impacto desprezível). XL e M vêm de execuções diferentes (XL do G, M do D), sem ruído pareado. Com o rep4 controlado (n=18), o XL vence ~62%, IC ~[0,39; 0,80]. Mesmo assim, a repetição joga contra o XL (rep4 0,34 contra 0,25) |
| 9 | B-ruido-z-mi | B | Razão de MI do ruído isotrópico: σ* = 4,82 → 0,0055 [0,0040; 0,0072]; 3,4σ → 0,099 [0,084; 0,114]; cabeça 0,317 [0,254; 0,388] [S:B-ruido-z-mi] | inconclusivo | **Inválido: o estimador satura** | Lente métrica (refutado): o refinamento token·K+U, que mantém a MI verdadeira intacta, derruba a razão para 0,06 [0,051; 0,069] com h_marg 28,2 nats. O ruído tem 29–31 nats, a cabeça 20. Lente bug (3050, 60 posições): com h_marg igualada à da cabeça (1,5–2σ), o ruído preserva MAIS dependência (0,83–0,99 contra 0,26). Sai do registro "falsifica dispersão → é a cabeça" |
| 10 | C-excesso-loop | C | d = 0,921 [0,528; 1,304], cluster [0,413; 1,445]; placebo e−2 0,622 [0,148; 1,117]. Corrigido o contexto longo omitido: n=98, d 0,964 [0,572; 1,360] [N0:C-excesso-loop, V] | promove | **Não promove: o sinal é mecânico da cópia** | Lente métrica (refutado): em blocos limpos antes da entrada, d ≈ 0 (e−2 0,01 [−0,44; 0,47]; e−1 0,33 [−0,13; 0,80]). Com só 1 token copiado no bloco de entrada, d 0,07 [−0,65; 0,84]. Lente bug: com a entrada antes da cópia, d 0,548 [0,185; 0,921], e o DiD perde significância. São 13 prompts reais, não 20 clusters. Registro descritivo: a cabeça fica muito confiante quando copia |
| 11 | F-brinquedo-ES-vs-CE | F | Razão de MI: ES puro 0,448 [0,429; 0,469]; λ=0,1 0,452, dif. +0,004 [−0,018; +0,025]; λ=1 0,399, dif. −0,050 [−0,080; −0,021] [N0:F-brinquedo-ES-vs-CE] | falsificada | **Falsificada ("ES+λ·CE ingênuo corrige")** | Fidelidade piora (ES → λ=0,1 → λ=1): fração de moldes 0,217 → 0,021 → 0,035, TV marginal 0,38 → 0,59 → 0,79. Pela TC, λ=1 sobe +0,337 [+0,277; +0,391], por colapso (75 blocos distintos), e viola a guarda de ES (+20%). A razão de MI não serve para comparar braços: uma conjunta verdadeira com 25% de tokens trocados reproduz 0,45, e lixo de suporte pequeno dá 1,57. O ES da cabeça (−6,10) fica perto do oráculo (−6,06) e do produto de marginais (−6,18) [V:F/bug, 3050] |
| 12 | B-posicao-the-escala | A/B | R(pos4) M 2,36, L 2,71, XL 2,66; R_XL/R_M 1,13 [0,68; 1,60]; P(the\|pos4) XL 0,237, Wilson [0,205; 0,272]; humano max/min 1,15 [1,06; 1,36] [N0:B-posicao-the-escala] | falsificada | **Falsificada ("cai com a escala"). As leituras "só com votação" e "treino na grade" foram retiradas** | Lente bug: a retokenização dilui mais o M (22/40 textos alinhados) que o L e o XL (35 e 34/40). Só com alinhados, R_XL/R_M 0,76 [0,55; 1,04] e R(T=1) 1,55 [1,14; 2,07]. O viés existe no modelo e a votação o amplifica 1,5–2,5×. Lente métrica: blocos-modo terminam em "of the" / "in the". Votação e T efetiva < 1 estão confundidas |

**Placar final:**
- 2 promovem: G-ancora (instrumento) e H-sonda (diagnóstico, com escopo reduzido).
- 5 falsificadas: C-quimeras-escala, E-cascata, D-centroide-medoide, F-brinquedo e B-posicao.
- 4 não promovem: G-busca, A-fase, D-penalidade e C-excesso-loop (rebaixado).
- 1 inválida: B-ruido.

Nenhuma **intervenção** passou no critério e nas validações. Três validações refutaram a interpretação: G-busca, B-ruido e C-excesso-loop.

---

## 3. Juiz

O protocolo foi escolha forçada pareada às cegas: 2 subagentes Claude, 260 itens em 18 lotes, ids opacos, A/B balanceado por hash, corte em 96 palavras e nenhum lote repetindo prompt [J].

**Controles:**
- Pares idênticos: 13/13 empates nos dois juízes, sem viés de posição.
- Humano × loop: 13/13 para o humano nos dois juízes.
- Escolhas A/B nos pares experimentais: 100/102 e 112/100.

**Concordância entre os juízes:**

| Conjunto | Concordância | κ | Observação |
|---|---|---|---|
| Humano–Pythia | 97% | ≈0 | Prevalência: quase todo par vai para o humano |
| Pythia–XL / Pythia–M | 100% | 1,0 | |
| XL–M | 72% | 0,42 | |
| Centróide | 87% | 0 | O juiz1 escolheu sempre o mesmo lado |
| Medoide | 73% | 0,38 | |
| pen_0.5 | 76% | 0,60 | |
| pen_1 | 72% | 0,58 | |

**Âncora.** A Pythia tira nota 3,4–3,9 e o humano 5,0. O juiz saiu do piso para comparações entre famílias, mas não gradua diferenças **dentro** do CALM: o XL escolhido fica em ~1,7 e o M em 1,1–1,6.

**Problemas encontrados:**
- No regime "ambos coerência 1", o juiz2 escolhe A em 14 de 20 casos. É viés de posição no desempate; como a posição é balanceada, só acrescenta ruído.
- Os dois juízes são o mesmo modelo, então a média dos dois não dobra o n efetivo.
- Nesse regime, os juízes desempatam por "repete menos", o que infla qualquer intervenção que só corte repetição.

**Recomendações para a rodada 3:**
- Métrica principal restrita a pares com coerência ≥2, ou juiz instruído a ignorar repetição.
- Controle nulo de duas sementes do mesmo braço em todo lote.
- Correção para comparações múltiplas.

---

## 4. Lacunas do crítico de completude (9 + 1)

| # | Lacuna | Teste mais barato | Recurso |
|---|---|---|---|
| 1 | Busca × modelo: o R é assimétrico e não discrimina | R_self do Pythia e tabela Δ_CALM/Δ_LM sobre X comuns (embaralhado, Pythia T=0,5, humano em loop). ≥0,7 em todos os X comuns e queda só nas próprias amostras → "amostrador sobredisperso"; <1/3 também nos X comuns → "modelo" | CPU/3050 |
| 2 | Escala × cabeça nunca se cruzaram | Sonda ridge/MLP sobre h de L e XL (N1). R² sobe com a MI → dependência vem do h; R² estável → vem da cabeça treinada | Spark |
| 3 | "Limite no h" depende do ES; falta o teto de oráculo | 64 continuações Pythia por posição → encoder do CALM → média → R² contra o z. ≤0,15 → teto intrínseco; ≫0,14 → h ou objetivo desperdiçam informação | 3050/CPU |
| 4 | D-penalidade sem controle nulo | Julgar M_G × M_D (mesma regra, sementes diferentes; só 8/32 coincidem). ~65% para o menos repetitivo → pen_0.5 é ruído com seleção | juízes |
| 5 | D-filtro e B-reprojeção congelados por uma guarda enganosa (ppl) | Julgar filtro × oficial (30 pares, textos já existem), com guarda de repetição em caractere/subpalavra e fração numérica/pontuação. ≥60% com Wilson excluindo 50% reabre | juízes |
| 6 | Dispersão × cabeça sem teste válido | MI com tokens agrupados (~64 classes) ou NSB sobre R, D_k e cabeça, e ruído anisotrópico com a covariância da cabeça. Os blocos da cabeça não foram salvos: regerar 20 documentos, N=2000 | CPU |
| 7 | Objetivo próprio para a conjunta nunca testado | No brinquedo: ES com β ∈ {0,5; 0,25}; cabeça ou decoder AR dentro do bloco; CE contra a verossimilhança marginal (logsumexp). Métricas: fração de moldes, NLL do gerador, TV conjunta. +0,2 de moldes com a guarda de ES respeitada → base do N3 | CPU |
| 8 | Previsibilidade (E-cascata) e cópia (C-excesso) podem ser o mesmo fenômeno | Correlacionar o logp do GPT-2 nos blocos 13–16 dos 90 contextos com o log(colisão) do passo 16; repetir em e−3..e−1 limpos. ρ ≥ 0,5 → corroborada | CPU |
| 9 | Viés da pos4 com leituras conflitantes | Reanálise só com alinhados, com IC hierárquico, comparada ao P_RB do A-fase; depois regerar com ids verdadeiros em M e XL, T=1 e votação, separando votação de T efetiva | CPU, depois Spark ~3 min |
| extra | G-ancora: XL > M com execuções misturadas | Rejulgar XL × M_G, da mesma execução, no mesmo lote das lacunas 4 e 5 | juízes |

---

## 5. Proposta da rodada 3 (não implementada)

**Princípio.** Nenhuma intervenção sobe para N2: nada passou no critério **e** nas validações. A rodada 3 deve:
- fechar busca × modelo com uma referência comum;
- separar "h pobre" de "incerteza intrínseca" (teto de oráculo e sonda em L/XL);
- dar ao ramo F um objetivo próprio para a conjunta, testado no brinquedo antes de qualquer N3;
- consertar instrumentos: MI robusta, juiz com controle nulo e métricas de fidelidade.

**Orçamento estimado.** ~24 min de GPU, sendo ~14 na Spark e ~10 na 3050. As estimativas são do orquestrador, não medidas.

### 5.1 Carteira (exploração obrigatória em todo ramo aberto)

| Ramo | Hipótese (id) | Nível / máquina | GPU est. | Critério a registrar |
|---|---|---|---|---|
| A | **congelado** (2 rodadas sem nada: A-prompt-limpo inconclusivo, A-fase-grade nulo). A pergunta da pos4 passa para B | — | 0 | — |
| B | B-posicao-ids (lacuna 9): N0 com alinhados e IC hierárquico; depois N1 regerando com ids verdadeiros, M/XL × {T=1, votação, T=1/2 com N pequeno} | N0 CPU + N1 Spark | ~3 min (13%) | R(T=1) com IC excluindo 1 → viés no modelo; R_vot/R_T1 > 1 com IC excluindo 1 → amplificação pela busca do modo |
| B/C | C-MI-robusta (lacuna 6): MI com tokens agrupados ou NSB e ruído anisotrópico; recalcula também os níveis do C-quimeras | N0 CPU (regerar blocos da cabeça, 20 docs, ~15–20 min de CPU) | 0 | Cabeça − ruído anisotrópico com a mesma acurácia, IC excluindo 0. Só então "é a cabeça" pode voltar ao registro |
| C | E-cascata-T (lacuna 8 + teste pendente): contextos Pythia T ∈ {0,5; 0,8; 1,0}, colisão da cabeça M; junto, correlação com o logp do GPT-2 (N0) | N1 Spark + N0 CPU | ~5 min (21%) | Concentração monotônica em 1/T e ρ(previsibilidade, concentração) ≥ 0,5 |
| D | **congelado para GPU** (2 rodadas sem promoção). Só o lote de juízes da lacuna 4 (controle nulo M_G × M_D) e da lacuna 5 (filtro × oficial com guarda nova) decide se reabre | juízes | 0 | Controle nulo ≈50% e sem correlação com Δrep → N2 de pen_0.5 justificado na rodada 4. Filtro ≥60% (Wilson) → reabre |
| E | H-sonda-escala (lacuna 2): ridge + MLP sobre h do XL (L se couber), mesmos documentos de treino/teste do H-sonda | N1 Spark | ~6 min (25%) | R² do ridge XL/M com IC: subindo junto com a MI (+~0,3 relativo) → dependência vem do h; estável → vem da cabeça |
| F | F-objetivo-conjunta (lacuna 7): brinquedo com ES β ∈ {0,5; 0,25}, decoder/cabeça AR no bloco e CE marginal (logsumexp); 3 sementes | N0 CPU | 0 | Fração de moldes ≥ +0,2 sobre o ES puro, guarda de ES ≤10% e TV conjunta menor |
| F/C | H-teto-oraculo (lacuna 3) | 3050 (≤5 min) ou CPU | ~5 min (21%) | R²_oráculo ≤ 0,15 → teto intrínseco; ≫ 0,14 → o h ou o objetivo desperdiçam informação |
| G | G-referencia-comum (lacuna 1): R_self do Pythia e tabela sobre X comuns | 3050 + CPU | ~5 min (21%) | Ver lacuna 1 |
| G | Lote de juízes único: lacunas 4, 5 e extra (XL × M_G), com controle nulo e métrica "coerência ≥2" | juízes | 0 | XL × M_G com Wilson excluindo 50% → "XL > M" deixa de ser só ordinal |

Teto de 40%: nenhum ramo passa de ~25% da GPU estimada. Divisão: E 6, B 3, C 5, F 5, G 5 min.

### 5.2 O que sobe para N2

**Nada.** Para subir, era preciso passar no critério **e** nas validações.

- O G-ancora passou, mas é instrumento: vira o protocolo padrão de julgamento, sem GPU própria.
- O H-sonda passou com escopo reduzido e é diagnóstico. A extensão dele (sonda em L/XL) é N1.
- Candidato condicional para a rodada 4: N2 do D-penalidade (pen_0.5 e λ ≈ 0,7, ≥50 prompts, braço de controle por semente, métrica com coerência ≥2, A/B balanceado, correção múltipla). Só se o controle nulo da rodada 3 der ~50%.

### 5.3 O que congela (pode ser reaberto pelo crítico)

**Itens fechados** (falsificados ou mecânicos):
- D-centroide-medoide;
- F "ES+λ·CE ingênuo";
- E-cascata como autoconsistência;
- C-excesso-loop como alarme. Fica só como fato descritivo: a cabeça fica confiante quando copia;
- B-ruido-z-mi com o estimador atual;
- G-busca com o R assimétrico. A frase "limite do modelo" sai dos slides.

**Ramos congelados:**
- A (2 rodadas sem nada);
- D para GPU (2 rodadas sem promoção; só juízes).

**Continuam congelados da rodada 1:**
- E-kvcache, D-densidade, E-contexto-longo e E-escala-local-global;
- B-reprojecao e D-filtro, que podem reabrir pelo lote de juízes da lacuna 5.

**H-sonda** (cabeça maior com ES): a direção "capacidade" desce de prioridade.

### 5.4 N3/N4 para o Gustavo decidir de manhã (sem implementar)

O N3 está liberado desde 06/12 23:55, mas **nenhum N3 tem forma justificada hoje**:

1. **N3-a, fine-tune da cabeça do CALM-M com objetivo próprio para a conjunta** (ES com β menor, CE marginal ou cabeça AR no bloco), contra um controle pareado de ES puro com os mesmos passos. Avaliação: BrierLM, decodificabilidade de bloco e juiz cego com âncora. **Condição:** um braço do F-objetivo-conjunta passa no brinquedo (+0,2 de moldes com a guarda de ES respeitada). Custo estimado: 1–2 h na Spark.
2. **N3-b, cabeça 2–4× maior com ES:** não recomendado. O H-sonda mostra ganho de 0,2% no ES.
3. **N3-c, ES+λ·CE ingênuo:** não recomendado. O F mostra colapso por construção.
4. **N4, LoRA no backbone:** só se a sonda em L/XL mostrar que o R² cresce com a escala junto com a MI e o teto de oráculo der ≫ 0,14, ou seja, se o h desperdiçar informação. Hoje não há evidência suficiente.
5. **Novo job de 2 dias após 08/12 12:05:** útil só para o N3-a ou para N2 com ~50 prompts em M/L/XL. Decidir depois dos resultados de lacunas 1, 3 e 7.
6. **Mensagem para os slides (09/12):**
   - o juiz com âncora ordena humano > Pythia-410m > CALM-XL > CALM-M;
   - consertos de amostrador não resolvem;
   - cabeça maior não ajuda sob o ES;
   - o ES não enxerga dependência conjunta nem decodificabilidade;
   - a escala melhora devagar.

   Não afirmar "limite do modelo" nem "é a cabeça".
