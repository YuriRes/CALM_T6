# Laço CALM: relatório da rodada 1

*Rodada 1, julgamento e síntese, 06/12/2026. Só CALM-M, salvo indicação. Todo IC é IC95% por bootstrap.*

**Fontes.** Os números saem dos JSONs abaixo, citados pela sigla entre colchetes. Caminho base: `experimentos/_laco/rodada1/`.

- [TF] `analise_teacher-forcing.json`
- [GER] `analise_geracao.json`
- [N0] `analise_n0.json`
- [r1_X] `experimentos/_spark/calm-fila/r1_X.json`
- [LMd] `G-busca-x-modelo/validacao_interpretacao/resultado_gpt2.json` e `resultado_pythia-410m.json`
- [GPT2-C] `C-quimeras-pmi/_validacao_interp/gpt2_ctx128.json`
- [JUIZ] `julgamento/notas_juizes.json`, com o gabarito em `julgamento/_chave/gabarito.json`

Os números das validações de código (recontagens) vêm dos mesmos r1_X.json.

---

## 1. Resumo (5 linhas)

1. O incoerente não vem de bug nem de formato de entrada. O KV-cache é numericamente igual ao forward completo [r1_E-kvcache]. A limpeza do prompt, o BOS e o contexto longo não mudam a coerência julgada: todos os ICs contêm 0 [GER].
2. A cabeça gera blocos de 4 tokens com cerca de 1/3 da dependência entre posições do texto real: excesso de MI por pares a 0,314 [0,254; 0,381] da referência. Um LM discreto, medido do mesmo jeito, fica a 1,60 [1,22; 2,08] [TF, GPT2-C]. As amostras caem a 3,38σ (mediana) do z verdadeiro, bem além da margem de ~1,5σ do autoencoder [r1_F].
3. O CALM não distingue texto humano de ruído T=1 na verossimilhança: −0,19 [−0,97; 0,33] nat/tok. GPT-2 e Pythia separam os dois por +3,8 e +4,7 nat [LMd]. É o sinal mais direto de "limite do modelo", mas o estimador satura: ~38% dos tokens humanos ficam no piso.
4. No próprio contexto gerado, a cabeça se concentra (colisão ×~2500, +7,84 [+4,06; +11,10] em log), igual em M e XL [r1_E-cascata]. Loops e "the the" são sintomas: cortá-los não melhora a coerência [GER].
5. Hoje a leitura mais forte é esta: o objetivo e a cabeça (energy score, amostras superdispersas e quase independentes por posição) produzem blocos-quimera, e nenhum ajuste de amostrador testado conserta isso. O instrumento de julgamento, porém, está no piso (média 1,47 em 1–5), sem poder para efeitos < 0,5 ponto.

---

## 2. As 14 hipóteses

O veredito final já considera as validações independentes (lentes de código e de interpretação), onde houve.

| # | Hipótese | Ramo | Nível | Previsão registrada | Resultado (IC95%, fonte) | Veredito final | Ressalvas |
|---|---|---|---|---|---|---|---|
| 1 | G-busca-x-modelo | G | N1 | "modelo": geração ≥ humano em ≥60% dos prompts e loop > humano em ≥50%. "busca": humano vence a geração em ≥80% | Humano − geração N=20000: −3,66 [−4,22; −3,15] nat/tok, humano vence 0/20. Loop −3,89 [−4,08; −3,70]. T=1: −0,19 [−0,97; 0,33]. Concordância ES×PLL 88,9% [TF, r1_G] | **Promove em termos estatísticos, mas a interpretação foi corrigida.** "Previsão modelo confirmada" foi retirada. Sobe para N2 só redesenhada (seção 4) | Armadilha da verossimilhança: o loop também vence no GPT-2 (−2,12 [−2,31; −1,93]) e no Pythia (−1,81 [−2,04; −1,57]) [LMd]. A vitória da geração se explica por autoconsistência. ~38% dos tokens no piso log(1/4000). 20 prompts |
| 2 | F-dispersao-vs-margem | F (sem treino) | N1 | Amostras a ≥1,5σ em ≥70% das posições. Decodificar a média ≥2× a acurácia por token. ES plano (<2%) e acurácia de bloco >15% entre a=0,8 e 1,2 | 99,1% das posições a ≥1,5σ (mediana 3,38σ). Média: +0,053 [0,047; 0,058] de acurácia por token (1,54×). Em a*=0,6, metade B: acurácia de bloco +0,0012 [0,0004; 0,0022], ES varia 5,6% [TF, r1_F] | **Não promove** | Superdispersão confirmada, mas o ganho de estreitar a nuvem é pequeno (0,9% → 1,0% de acurácia de bloco) e o Brier-1 piora −0,026 [−0,035; −0,019]. Vira evidência para N3 |
| 3 | C-quimeras-pmi | C | N1 | Dependência entre posições do CALM <70% da referência. PMI do bloco verdadeiro <1 nat | Excesso de MI por pares CALM/ref = 0,314 [0,254; 0,381]. TC (medida original do Adendo 1): 0,80 [0,56; 1,11]. PMI: média 1,45, mediana 0,86 nat (5,5% das posições) [TF, r1_C] | **Promove com ressalvas** (as duas validações passaram) | Medida trocada duas vezes, a última depois do teste rápido: pela TC o critério não se cumpre. Controle GPT-2: 1,60 [1,22; 2,08] [GPT2-C]. Ref. com 2 tokens: 1,28 → 1,54 (o déficit não vem da referência). Mostra falta de dependência, não o mecanismo. A guarda N=500 não está pareada |
| 4 | E-kvcache-vs-forward | E | N1 | Nula: erro relativo <1e-2 e top-1 ≥99%. Bug se >5e-2 | fp32: máximo 8,5e-7, top-1 100%. bf16: mediana 0,0049, máximo 0,0123, top-1 90,6% [86,3; 95,0]. Correlação com o passo −0,01 [TF, r1_E-kvcache] | **Falsificada (não há bug). Encerrada** | O top-1 de 90,6% em bf16 vem de empates (~3 votos em 2000) |
| 5 | E-cascata-escala | E | N1 | O espalhamento cresce no contexto gerado (sinal negativo). Atenuado no XL | log(colisão gerado) − log(colisão humano) no passo 16: M +7,84 [+4,06; +11,10], XL +7,28 [+4,52; +9,88] [TF, r1_E-cascata] | **Falsificada** (sinal oposto: concentração) | Contexto gerado a T=1/2 confunde cópia com autoconsistência. 60% do contexto humano no piso de colisão. Só uma métrica. Sem as linhas no piso: M +6,20 [+1,79; +8,88] |
| 6 | A-prompt-limpo | A | N1 | Acurácia TF limpo − cru ≥2 p.p. Juiz prefere o limpo ≥60% | +2,9 p.p. [−4,7; +10,7]. Juiz 0,00 [−0,44; +0,44] [GER, r1_A] | **Inconclusivo** | 3 documentos. A limpeza não piora nada e pode virar convenção de formato |
| 7 | E-contexto-longo | E | N1 | Fração top ≥2× com c1024. Fallback −≥20 p.p. Juiz ≥65% para o longo | log(fração top) +0,365 [−0,036; +0,766]. Fallback −0,9 p.p. [−8,1; +6,1] (falsificado). Juiz +0,08 [−0,21; +0,38] [GER, r1_E-contexto] | **Não promove** | 5 documentos. Cópia de 4-gramas do contexto +7,7 p.p. [+1,6; +14,7]. Cabeça difusa com qualquer contexto |
| 8 | B-thethe-fase-decoder | B | N0+N1 | "the the" −≥70% ao restringir a posição 4. Duplicação concentrada em 3→4 (>25%). Margem p1−p2 <0,2 em ≥70% | −1,24 [−2,03; −0,59] /100 palavras (−68%). 3→4: 69%, Wilson [54%; 81%]. Margem <0,2 em só 13,8%, Wilson [5,5%; 30,6%] (mecanismo falsificado). Juiz 0,00 [0,00; 0,00] [GER, r1_B-thethe] | **Promove só como higiene de saída. Não sobe para N2 de GPU** | O corte é quase tautológico (77% dos casos em 3→4). Viés de posição: P(" the" \| pos4) = 0,285 contra 0,07–0,11 nas outras posições, e a regra não o remove (0,238). O defeito se desloca para outros loops. Juiz com 9 pares. 4 prompts |
| 9 | B-reprojecao-ciclo | B | N1 | 15–60% de amostras off-manifold. Filtrar melhora a coerência (≥60% de preferência) | Off-manifold 99,8% (N=2000). filtrado − oficial: juiz −0,06 [−0,50; +0,39]. Fallback +15,5 p.p. [+8,4; +22,7] [GER, r1_B-reprojecao] | **Não promove** (guarda de repetição violada: +32% e +125%) | O limiar absoluto não separa nada. Filtrar por r equivale a buscar o modo, o que leva a loops |
| 10 | D-filtro-candidatos | D | N1 | Repetição de 4-gramas <0,03. "the the" <0,3. Previsão principal: a coerência não melhora (loop é sintoma) | Repetição −8,0 p.p. [−11,3; −5,0], até 0,000. Juiz 0,00 [−0,44; +0,39]. Ppl 1,47× [1,20; 1,80] [GER, r1_D-filtro] | **Não promove** (guarda de ppl ≤1,3× violada). **Previsão principal confirmada** | Juiz no piso. 4 prompts |
| 11 | D-densidade-sigma | D | N1 | KDE com N=2000 ≥ oficial N=20000 (−0,2) a ~10× menos custo | kde2000 − oficial2000: −0,39 [−0,67; −0,11]. kde2000_med − oficial20000: −0,39 [−0,72; −0,06] [GER, r1_D-densidade] | **Falsificada** | KDE com c=1 degenerado (ESS/N 0,001). A versão justa (med) também perde |
| 12 | G-metrica-coerencia | G | N0 | Spearman(−S, juiz) ≥0,5 (≥0,6). Humano > todas as configurações CALM em S | 0,490 [0,215; 0,710]. Ppl crua 0,300 [0,008; 0,554]. S − crua +0,19 [0,009; 0,418]. XL N=20000 S 3,48 [3,28; 3,68] contra humano 3,56 [3,41; 3,71] [N0] | **Não promove** (guarda humano > CALM falhou) | n=40, notas no piso. S serve de triagem auxiliar |
| 13 | C-confianca-antes-do-loop | C | N0 | r ≥3 em ≥70% dos loops. Controle sem loop com IC contendo 1 | exp(d) = 3,56 [2,21; 5,95], mas controle 1,50 [1,33; 1,71] (exclui 1). r ≥3 em 52% [N0] | **Não promove** | Exploratório: excesso do loop sobre o controle, d = 0,86 [0,37; 1,39] (2,37×). Vira hipótese nova na rodada 2 |
| 14 | E-escala-local-global | E | N0 | XL: ≥50% dos loops com fonte no prompt. M: <30%. Spearman(início, escala) ≤−0,3 | XL 5,9% [2,0; 10,8], M 2,2% [0; 5,5]. XL−M +0,032 [−0,05; 0,12]. Spearman −0,19 [−0,30; −0,09] [N0] | **Falsificada** | Os loops são autocópia da própria continuação nos três modelos. 5 prompts |

Placar final:
- 3 promovem, todos com ressalva: G (redesenhada), C-quimeras e B-thethe (só como higiene).
- 7 não promovem ou ficam inconclusivas.
- 4 falsificadas.

Nenhuma validação refutou um achado. As duas de G mudaram a conclusão.

---

## 3. Coerência pelos juízes Claude

**Instrumento** [JUIZ, GER `_juizes`, N0]:
- 213 textos cegos (teto de 220), escala de 1 a 5, 2 juízes.
- Concordância entre juízes: Pearson 0,95, Spearman 0,84 [0,76; 0,91], kappa ponderado quadrático 0,95. Acordo exato em 91%, 100% dentro de ±1 ponto, flag de loop igual em 97%. Viés J1−J2 de +0,06.

**Âncoras**: humano 5,0 nos 10 textos e loop do E8 1,1. Diferença 3,9 [3,7; 4,0], AUC 1,0, separação perfeita.

**Limite**: efeito piso. A média geral é 1,47. Quase todo o CALM-M fica entre 1 e 2, com 56–100% de empates por comparação. Com n=9 pares (A/B/D) ou 12 (E), o instrumento não resolve efeitos < 0,5 ponto. Falta uma âncora intermediária, como um LM discreto de ~400M: sem ela não se sabe se 1,4 é anormal para esse porte.

**Efeitos por condição** (diferença pareada de nota, IC por par) [GER]:

| Comparação | Δ nota | Leitura |
|---|---|---|
| A: limpo − cru | 0,00 [−0,44; +0,44] | nulo |
| A: limpo_bos − limpo | 0,00 [−0,33; +0,33] | nulo |
| E: c1024 − c0 | +0,08 [−0,21; +0,38] | nulo |
| E: c256 − c0 | +0,46 [+0,08; +0,88]; por cluster [−0,04; +1,15] | não registrado, não monotônico. Provável ruído |
| B-thethe: restrito_pos4 − oficial | 0,00 [0,00; 0,00] (9/9 empates) | sem poder |
| B-reproj.: filtrado2000 − oficial2000 | −0,06 [−0,50; +0,39] | nulo |
| B-reproj.: relativo2000 − metade2000 | +0,39 [−0,06; +0,78]; por cluster [+0,13; +0,50] | ICs discordam. Só recupera o nível do oficial |
| D-filtro: filtro − oficial | 0,00 [−0,44; +0,39] | nulo (era a previsão) |
| D-densidade: kde2000 − oficial2000 | **−0,39 [−0,67; −0,11]** | piora (único efeito claro) |
| D-densidade: kde2000 − oficial20000 | −0,50 [−0,78; −0,22] | piora |
| D-densidade: oficial20000 − oficial2000 | +0,11 [−0,22; +0,50] | N=20000 não melhora a coerência de forma detectável |

**Exploratório por escala** (40 textos do G, sem teste pareado) [N0]: M 1,18 (n=14), L 1,33 (n=12), XL 1,82 (n=14). O único texto XL N=20000 julgado recebeu 2,0.

**Conclusão**: nenhuma intervenção de entrada, decodificação ou amostragem melhorou a coerência julgada. A única variação detectável foi uma piora (KDE). "Sem efeito" deve ser lido como "sem efeito ≥0,5 ponto", não como efeito nulo demonstrado.

---

## 4. Busca × modelo e a armadilha da verossimilhança

**O que G mediu** [TF, r1_G]: PLL por token (estimador por frequência de 2000 amostras da cabeça) de várias continuações dos mesmos 20 prompts.

| Comparação | Humano − candidata (nat/tok) |
|---|---|
| geração N=20000 | −3,66 [−4,22; −3,15], humano vence 0/20 |
| loop | −3,89 [−4,08; −3,70] |
| T=1 | −0,19 [−0,97; 0,33] |
| embaralhado | +1,28 [1,11; 1,46] |
| "the the" | +0,077 [0,009; 0,149] |

**Controle com LM discreto** (validação de interpretação, CPU, mesmas candidatas) [LMd]:

| Humano − candidata | CALM-M | GPT-2 124M | Pythia-410m |
|---|---|---|---|
| loop | −3,89 [−4,08; −3,70] | −2,12 [−2,31; −1,93] (0/20) | −1,81 [−2,04; −1,57] (0/20) |
| geração N=20000 do CALM | −3,66 [−4,22; −3,15] (0/20) | −0,49 [−1,21; 0,19] (40%) | −0,30 [−0,95; 0,29] (50%) |
| T=1 do CALM | −0,19 [−0,97; 0,33] | **+3,76 [2,76; 4,44]** (95%) | **+4,71 [3,71; 5,38]** (95%) |
| "the the" | +0,077 [0,009; 0,149] | 0,37–0,45 (faixa dos dois LMs; sem IC no resumo) | |

**Leitura:**

1. **Loop > humano não é específico do CALM.** Os LMs discretos fazem o mesmo, com 100% de concordância de sinal. É a armadilha da verossimilhança, e esse item da previsão "modelo" não discrimina nada.
2. **Geração > humano é quase tautológico.** A geração com T=1/2 e N=20000 é o modo da mesma cabeça que pontua o texto. A vantagem já aparece no bloco 0, antes de qualquer loop: −2,60 [−3,47; −1,78]. Nos 15 prompts com repetição < 0,2 ela fica em −3,51 [−4,22; −2,91] [LMd]. Os LMs discretos ficam indiferentes entre essa geração e o humano (os ICs contêm 0), mas ordenam os prompts do mesmo jeito: Spearman 0,68 e 0,86, sem IC.
3. **O sinal específico do CALM é o empate humano × T=1.** O texto T=1 é ilegível e o CALM lhe dá a mesma PLL do humano. GPT-2 e Pythia separam os dois por ~4 nat. Ou seja, o modelo não concentra massa no texto humano mais do que no próprio ruído. Isso aponta para **modelo, não busca**.
4. **Ressalva forte**: o estimador satura. 37,7% dos tokens humanos e 39,1% dos T=1 caem no piso log(1/4000) = −8,29, contra 2,6% na geração N=20000. Fora do piso as médias são −4,22 (humano) e −3,93 (T=1), sem IC [validação de código, r1_G]. "the the" cai só 0,077 nat no CALM, contra 0,37–0,45 nos LMs discretos: o estimador discrimina pouco. A magnitude −3,66 depende de N e do piso.

**Veredito sobre busca × modelo**: a evidência atual favorece "limite do modelo/cabeça". Duas linhas independentes apontam nessa direção:
- (i) o empate humano × T=1;
- (ii) nenhum amostrador testado (KDE, filtro de r, filtro de repetição, N=20000) melhora a coerência julgada [GER].

Ainda assim, (i) se apoia num estimador saturado e (ii) num juiz sem poder. O teste não está fechado.

---

## 5. Lacunas apontadas pelo crítico

Por prioridade. Todas têm teste barato proposto.

1. **Âncora intermediária (H-referência/E06) nunca testada.** Gerar com Pythia-410m nos mesmos prompts e rejulgar às cegas. É a lacuna mais cara de deixar aberta: sem ela, "1,4 é ruim" não tem escala.
2. **"Limite do modelo" apoiado num estimador saturado.** Trocar por um estimador Rao-Blackwell: média de p_decoder(token | z_i) sobre as amostras, sem piso. Opcionalmente N=20000 para humano e T=1.
3. **Mecanismo do C-quimeras em aberto.** É a cabeça, ou z ruidoso a ~3,4σ decodificado de forma independente por posição? Teste: z verdadeiro + ruído (0,5σ; 1,5σ; 3,4σ) → mesmo `medidas.py`. Complemento: embaralhar dimensões de z entre amostras e ver se o ES muda.
4. **O ganho do F (decodificar a média, 1,54×) nunca foi levado à geração.** Testar centróide ou medoide das N=2000 amostras.
5. **Penalidade de repetição latente (ramo D) não testada**, embora o E-cascata a aponte.
6. **Controle do E-cascata confundido.** Faltam três contextos: gerado a T=1 sem loop, humano com repetição inserida e gerado pelo Pythia.
7. **O juiz no piso sustenta todas as conclusões de "sem efeito".** Rejulgar com escolha forçada pareada, 32 pares, continuações de 96 palavras.
8. **Conclusões apoiadas numa só métrica:**
   - B-thethe: medir P(" the" | posição) por escala no E8, mais o humano alinhado na grade.
   - E-cascata: recalcular com entropia plug-in e contagem de blocos distintos.
   - C-quimeras: relatar TC e MI juntas.
9. **Fase da grade de 4 tokens (ramo A) não testada.** O viés de " the" na posição 4 sugere que a fase importa.
10. **Ramo F sem teste do objetivo de treino.** Um CALM de brinquedo em CPU (ES contra ES + λ·CE) testaria direto se o ES ensina marginais e não a conjunta.

Mais dois exploratórios que pedem registro: o excesso de concentração específico do loop (C-confianca, d = 0,86 [0,37; 1,39] [N0]) e o padrão c256 > c0 (provável ruído, mas sai de graça no item 7).

**Uso de GPU na rodada 1** (segundos_total dos r1_X.json; total 2893 s ≈ 48 min):

| Ramo | Tempo | Fatia |
|---|---|---|
| B | 795 s | 27,5% |
| D | 638 s | 22,1% |
| E | 590 s | 20,4% |
| G | 337 s | 11,6% |
| F | 238 s | 8,2% |
| A | 177 s | 6,1% |
| C | 118 s | 4,1% |

Nenhum ramo passou de 40%. O ramo D gastou 22% e o B 27,5% em intervenções de amostragem e decodificação que não mexeram na coerência.

---

## 6. Proposta da rodada 2 (não implementada)

**Princípio**: parar de gastar GPU em consertos de amostrador. A rodada 2 deve fechar dois pontos: busca × modelo com um instrumento que não sature, e o mecanismo das quimeras (cabeça × decoder). Também deve calibrar o juiz com uma âncora intermediária. Cada ramo aberto recebe ≥1 hipótese barata. Teto de 40% da GPU por ramo. Orçamento indicativo: ~45 min de GPU na Spark (job até 08/12 12:05).

### 6.1 Carteira (exploração obrigatória)

| Ramo | Hipótese (id proposto) | Nível | GPU estimada | Pergunta / critério a registrar |
|---|---|---|---|---|
| A | A-fase-grade | N1 (ou N0 em CPU, poucos documentos) | ~4 min | Deslocar o prompt em 1, 2 e 3 tokens muda o BrierLM/PLL do humano ou o "the the"? Promove se Δ entre fases tiver IC que exclui 0 |
| A/B | B-posicao-the-escala | N0 | 0 | P(" the" \| posição do bloco) em M/L/XL (E8 retokenizado) contra humano alinhado na grade. Testa se o viés da posição 4 cai com a escala, como o "the the" cai ~5× |
| B | B-ruido-z-mi | N0 (CPU, só autoencoder) | 0 | z verdadeiro + ruído a 0,5σ, 1,5σ e 3,4σ → razão de MI por pares. Se ~0,3 a 3,4σ, a culpa é superdispersão + decodificação independente, não "pontes entre modos" |
| C | C-quimeras-escala (N2) | N2 | ~8 min | A razão de MI se mantém em M, L e XL, com TC e MI relatadas juntas e referência pareada em N? |
| C | C-excesso-loop | N0 | 0 | Hipótese nova, com critério novo: concentração na entrada do loop menos controle pareado > 0 (d registrado antes) |
| D | D-centroide-medoide | N1 | ~5 min | Decodificar o centróide ou o medoide das 2000 amostras contra o oficial: juiz por escolha forçada, repetição, ppl ≤1,3× |
| D | D-penalidade-latente | N1 | ~6 min | Repesar candidatos por −λ·max cos(z, z anteriores), λ ∈ {0,5; 1}, contra oficial e D-filtro, com as guardas do D |
| E | E-cascata-controle | N1 (só M) | ~5 min | Colisão no passo 16 com contexto gerado a T=1 sem loop, humano com repetição e Pythia. Cópia × autoconsistência; relatar colisão, entropia plug-in e blocos distintos |
| F | F-brinquedo-ES-vs-CE | N0 (CPU) | 0 | Cabeça MLP com ES em dados sintéticos com dependência forte: a razão de MI ~0,3 se reproduz? ES + λ·CE corrige? |
| G | G-busca-x-modelo-v2 (N2) | N2 | ~15 min | Ver 6.2 |
| G | G-ancora-pythia + rejulgamento | N0 (CPU + juízes) | 0 | Gerar com Pythia-410m (T=1, top-p 0,9, T=1/2) nos prompts A/B/D/E. Rejulgar por escolha forçada pareada (32 pares, 96 palavras) |

Distribuição de GPU (~43 min): G 35%, D 26%, C 19%, E 12%, A 9%, B 0%, F 0%. Todos os ramos ficam abaixo de 40%. B e F só têm hipóteses N0, mas estão cobertos.

### 6.2 O que sobe para N2

Regra: sobe só o que passou no critério **e** nas validações.

- **G-busca-x-modelo, só redesenhada.** O critério e as duas validações passaram (refutado=false), mas ambas mudaram a conclusão. Repetir o desenho como está seria gastar GPU num teste que não discrimina. O N2 deve ter:
  - (a) métrica principal humano − T=1 (várias sementes) e humano − embaralhado, cada uma comparada à mesma diferença no GPT-2/Pythia;
  - (b) estimador sem piso (Rao-Blackwell) ou N maior, com a fração de tokens no piso como guarda;
  - (c) geração de baixa temperatura de um LM discreto como controle de autopreferência;
  - (d) M/L/XL e ~50 prompts.

  Previsão a registrar: se for "modelo", o CALM separa humano de T=1 em < 1/3 do que separa o LM discreto, nas três escalas.
- **C-quimeras-pmi.** Critério e validações passaram. Sobe para M/L/XL relatando TC e MI juntas, com a referência no mesmo N do CALM. Só deve rodar **depois** do N0 B-ruido-z-mi, que decide se a leitura é "cabeça" ou "decoder".
- **B-thethe-fase-decoder não sobe para N2 de GPU**, embora tenha passado. A validação mostrou que o efeito é mecânico (77% dos casos em 3→4) e sem ganho de coerência mensurável. Fica como higiene opcional de saída. A pergunta de escala vai para o N0 B-posicao-the-escala.

### 6.3 Congelado (não recebe GPU na rodada 2)

- E-kvcache-vs-forward: encerrado, não há bug.
- E-cascata como espalhamento: falsificado. Só segue o controle desconfundido do mecanismo inverso.
- D-densidade-sigma (KDE): falsificado.
- B-reprojecao-ciclo (filtro por r): guarda violada, e o filtro equivale a buscar o modo.
- D-filtro-candidatos: guarda de ppl violada, e o loop é sintoma.
- E-contexto-longo e E-escala-local-global: nulo e falsificado.
- A-prompt-limpo: inconclusivo. Adotar como convenção de formato sem alegar ganho.
- G-metrica-coerencia (S): fica só como triagem auxiliar.
- F-dispersao-vs-margem: congelado como intervenção (a escala a*). Fica como evidência para N3.

### 6.4 N3: pedir aprovação do Gustavo?

**Há base para pedir, mas condicionada.** A proposta é um fine-tune só da cabeça com ES + λ·CE pelo decoder, no CALM-M, por algumas horas. Três achados a apoiam:
- a cabeça tem 0,314 [0,254; 0,381] da dependência entre posições do texto real, enquanto um LM discreto tem 1,60 [1,22; 2,08] [TF, GPT2-C];
- as amostras ficam a 3,38σ do z verdadeiro, além da margem de 1,5σ [r1_F];
- nenhum amostrador melhorou a coerência julgada [GER].

**Recomendação**: pedir a aprovação só depois de dois N0 baratos.

1. **B-ruido-z-mi.** Se ruído a 3,4σ já reproduz a razão 0,3, o problema é dispersão, e um termo de CE que puxe para dentro da margem ataca a causa.
2. **F-brinquedo-ES-vs-CE.** Mostra se ES + λ·CE de fato recupera a dependência num caso controlado.

Se os dois apontarem para a cabeça, levar o N3 ao Gustavo. Nada de N3 ou N4 deve ser implementado sem a aprovação explícita dele.
