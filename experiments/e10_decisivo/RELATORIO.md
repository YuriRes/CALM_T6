# Relatório do experimento decisivo: legibilidade do h do CALM-M vs Pythia-410m

Escrito em 07/12/2026 ~23:35 pelo orquestrador horário. Fonte principal: `_spark/calm-fila/dec_aval_v4.json`, com guardas lidas de `dec_sonda_{calm,pythia}_v4.json`. O critério é o do Adendo 5 do PLANO, registrado antes de rodar. Os ICs são de 95%: Δ_k usa bootstrap pareado por documento (5000 reamostras); os bits absolutos usam IC por documento.

## Veredito v4 (sondas lineares por posição, último estado oculto): **INTERMEDIÁRIO**, com ressalvas de subtreino nos dois braços

- **Controle positivo: PASSA.** A sonda k=1 da Pythia dá 3,926 [3,861; 3,989] bits/token, igual à Pythia completa no 1º token (3,926). O melhor ponto de validação foi a própria identidade.
- Conjunto inédito 2026: 141 docs, 742 151 bytes. Δ_k = bits_k(CALM) − bits_k(Pythia), em bits/token:

| k | CALM sonda | Pythia sonda | Δ_k [IC95] |
|---|---|---|---|
| 1 | 6,92 [6,82; 7,01] | 3,93 [3,86; 3,99] | **+2,99 [2,92; 3,06]** |
| 2 | 9,43 [9,34; 9,52] | 8,85 [8,76; 8,93] | +0,58 [0,49; 0,68] |
| 3 | 10,67 [10,58; 10,77] | 10,17 [10,09; 10,25] | +0,50 [0,41; 0,59] |
| 4 | 11,24 [11,14; 11,34] | 10,65 [10,57; 10,74] | +0,59 [0,49; 0,69] |

- **Classificação:** não é A, porque todo Δ_k passa de +0,3. Não é B, porque só k=1 passa de +1,0. Fica **intermediário**, e nenhum IC cruza um limiar, logo nenhuma célula é "fronteira".
- **Sensibilidade:** WikiText dá intermediário; inédito sem `wikipedia_2026` também; o veredito auxiliar normalizado por bytes também. Portanto **não é frágil** e o auxiliar não diverge.
- **Bits por byte em k=2..4:** CALM 1,885 / 2,123 / 2,237; Pythia 1,853 / 2,135 / 2,235. Os dois ficam praticamente iguais, e a diferença em bits/token em k ≥ 2 vem quase toda do tokenizer (CALM 5,01 bytes/token vs Pythia 4,77). Esses valores são pontuais, sem IC no JSON. A diferença só é grande em k=1: 1,39 vs 0,83 bit/byte.
- BPB do bloco das sondas: CALM 1,910 [1,884; 1,936]; Pythia 1,762 [1,736; 1,789]. Pela regra do Adendo 5, esse número não se compara com o da Pythia completa (0,828).
- **Guarda de convergência (queda nos últimos 30%, limite 0,10 bit):**
  - CALM: 0,12 / 0,15 / 0,20 / 0,19 em k=1..4. Nenhuma posição convergiu, então vale a ressalva **"Δ = limite superior (possível subtreino da sonda do CALM)"**.
  - Pythia: 0,35 / 0,35 / 0,25 em k=2..4. Também não convergiu, então Δ_{k≥2} pode estar subestimado; esse viés favorece o CALM.
  - As duas ressalvas apontam em direções opostas em k ≥ 2. O Δ_1 grande (+3,0) não depende delas: para virar A, a sonda k=1 do CALM teria de cair ~2,7 bits.
- **Leitura:** pelo conteúdo linearmente legível, o h do CALM é muito pior para o próximo token (k=1). Em k=2..4, ele empata com a Pythia por byte e fica ~0,5–0,6 bit/token atrás. A sonda linear dá só um limite inferior do que h contém (ressalva 4).

## Resultados exploratórios anteriores (controle reprovado, sem valor de decisão)
- **v2:** C = 2,00 [1,97; 2,03]; R inéditos = 0,950 [0,946; 0,953]; Wiki 0,905. Fonte: `NOTA_V2_EXPLORATORIA.md`.
- **v3:** C = 1,84 [1,82; 1,87]; R inéditos = 0,957 [0,950; 0,962]; Wiki 0,900. O CALM perde no k=1 e ganha em k=2..3. Fonte: `NOTA_V3_EXPLORATORIA.md`.

## v4b (complemento, Adendo 6)
- **Veredito: INTERMEDIÁRIO, igual ao da v4 (não muda).** A melhor camada na validação foi a última nos dois modelos: c16 no CALM e c24 na Pythia, em k=1..4. Por isso Δ_k é idêntico ao da v4: +2,99 [2,92; 3,06] / +0,58 [0,49; 0,68] / +0,50 [0,41; 0,59] / +0,59 [0,49; 0,69]. WikiText também dá intermediário; o resultado não é frágil.
- **Ganho sobre a linha de base de embeddings (emb4 / emb8), bits/token em k=1..4:**
  - CALM: 4,59/3,18/2,24/1,81 e 4,86/2,99/1,95/1,48.
  - Pythia: 5,88/2,02/0,92/0,58 e 6,29/2,03/0,82/0,43.
  - O h do CALM traz mais informação além dos últimos tokens em k ≥ 2.
- Fonte: `_spark/calm-fila/dec_aval_v4b.json`.

## v5 (Adendo 7: as sondas da v4 com N=3500)
- **Veredito: INTERMEDIÁRIO (fronteira).** O controle passa.
- Δ_k inéditos (bits/token): +2,62 [2,56; 2,68] / +0,41 [0,32; 0,50] / +0,31 [0,23; 0,39] / +0,39 [0,31; 0,47]. WikiText dá intermediário; não é frágil; o auxiliar não diverge.
- **Variação v4→v5:** −0,37 / −0,17 / −0,19 / −0,20.
- **Guarda de convergência (limite 0,10 bit):** ainda falha.
  - CALM: 0,09/0,14/0,15/0,16.
  - Pythia: 0,05/0,12/0,12/0,13.
  - Valem as duas ressalvas (Δ do CALM como limite superior; Pythia possivelmente subtreinada em k ≥ 2).
- Fonte: `_spark/calm-fila/dec_aval_v5.json`.

## v6 (Adendo 8: âncora E treinável)
- **Veredito: INTERMEDIÁRIO.**
- Δ_k: +2,34 [2,27; 2,40] / +0,18 [0,09; 0,27] / +0,08 [−0,01; 0,15] / +0,14 [0,06; 0,21].
- **Regra de leitura registrada:** a queda de Δ_1 de v5 para v6 foi 0,28 [0,27; 0,30] < 0,3. Portanto a âncora fixa **não explica** o gap do 1º token.
- A âncora treinável ajuda mais o CALM: ganho de 0,28/0,41/0,43/0,44 bit, contra 0/0,18/0,20/0,19 na Pythia. Com isso, k=2..4 fica abaixo do limiar de A (+0,3), e em k=3 o IC inclui 0.
- **Guarda de convergência:** ainda falha (CALM 0,09–0,12; Pythia 0,05–0,12).
- Fonte: `_spark/calm-fila/dec_aval_v6.json` (`comparacao_v5`).
- **Síntese v4→v6:** o gap em k=1 é robusto, ≥ +2,3 bits/token. Em k ≥ 2, a diferença encolhe a cada melhoria da sonda e tende a empate.
