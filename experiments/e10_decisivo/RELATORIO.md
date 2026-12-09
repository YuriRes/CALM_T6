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

## v7 (Adendo 9: decoder Llama-3.2-1B congelado + LoRA + prefixo de h)
- **Veredito registrado (campo `decisao`): INTERMEDIÁRIO.** Ressalva: F é um limite inferior, porque a leitura do CALM parou pelo teto de passos (2000) e ainda melhorava 0,15 bit nas últimas validações. A corrida longa v7L (seção abaixo) removeu essa ressalva.
- F_calm = 0,605 [0,599; 0,610]. Limiares: A se F ≥ 0,8; B se F ≤ 0,5. Não é fronteira nem frágil (WikiText 0,542 [0,536; 0,547]; inéditos sem wikipedia_2026 0,607 [0,601; 0,613]).
- Sanidades: com h de outro documento, F = −0,48 [−0,49; −0,47] (≤ 0,1, ok); ordem teto > CALM > piso ok; conjunto válido. O piso sem h parou por platô (1500 passos).
- BPB no inédito: teto Llama-1B 0,710; Pythia-1b 0,783; Pythia-410m 0,828; 160m 0,944; 70m 1,069; **CALM+leitura v7 1,123**; leitura v3 1,459; piso 1,753.
- Réguas Pythia (F equivalente): 1b 0,93; 410m 0,887; 160m 0,775; 70m 0,656. O CALM (0,605) fica abaixo da Pythia-70m.
- Por posição k: bits [5,94; 5,65; 5,50; 5,39]; F [0,71; 0,60; 0,53; 0,47].
- BrierLM da leitura v7: 1,07 [0,71; 1,40], contra 5,61 da cabeça oficial e 4,49 da v3. Isso não é defeito (diagnóstico registrado no ESTADO, 08/12 13:09): a leitura a T=1 é difusa. O BrierLM inverte a ordem dada pela log-verossimilhança e pelo juiz cego.
- Geração v7: `dec_geracao_v7.json` chegou. O julgamento cego (complemento 4) é do orquestrador.
- Fonte: `_spark/calm-fila/dec_aval_v7.json` (`decisao`, `teto`, `reguas_extras`, `brierlm`).

## v7L (complemento 3: corrida longa)
- A leitura parou por platô no passo 4000, então o F deixa de ser limite inferior. **Veredito: INTERMEDIÁRIO.** F_calm = 0,627 [0,621; 0,633]; BPB 1,099; WikiText 0,568. Bits por k: [5,82; 5,53; 5,38; 5,29]. Continua 0,03 BPB acima da Pythia-70m (F 0,656).
- Julgamento cego da geração v7L: K1 leitura × oficial 1,00 e 0,98; K2 leitura × pythia 0,09 e 0,08. Fontes: `_spark/calm-fila/dec_aval_v7L.json` e `decisivo/julgamento_v7L/analise.json`.

## v7, braço llama (qualificação, Adendo 9)
- Leitura igual à v7, mas o prefixo é o vetor único de um LM comum (Llama-1B). F_llama = 0,745 [0,739; 0,751]; BPB 0,976 [0,956; 0,996]; bits por k [4,32; 5,01; 5,12; 5,10].
- F_calm − F_llama = −0,140 [−0,145; −0,136], com F_calm da v7. Fica entre −0,20 e −0,05, então **não qualifica** pela regra (o campo `qualificacao` diz `nao_qualifica`). A classe continua intermediário. Com o F da v7L (0,627), a diferença fica em ≈ −0,12 (só descritivo): também não qualifica.
- Leitura: em k=2..4 o h do CALM fica perto do vetor do Llama (diferença de 0,3 a 0,6 bit). A diferença se concentra em k=1 (5,94 × 4,32 bits).
- Fonte: `_spark/calm-fila/dec_aval_v7_llama.json` (`decisao.comparacao_llama`).

## v7L, braço llama (complemento 5: referência longa)
- Mesma receita da v7L; os três braços pararam por platô (calm 4250, semh 1500, llama 4250 passos). F_llama = 0,775 [0,769; 0,780]; BPB 0,945; bits por k [4,14; 4,83; 4,98; 4,97].
- F_calm(v7L) − F_llama = −0,148 [−0,153; −0,144] → **não qualifica** (regra do complemento 5). A classe continua intermediário. Razão F_calm/F_llama = 0,81. F_llama iguala o da Pythia-160m (0,775). Confirma a previsão registrada (0,78; −0,15; 0,80).
- Fonte: `_spark/calm-fila/dec_aval_v7L_llama.json`.


## v7L sobre o CALM-XL (complemento 6)
- Mesma leitura v7L sobre o h do CALM-XL; parou por platô (4250 passos). F_XL = 0,719 [0,714; 0,725]; BPB 1,003; bits por k [5,17; 4,99; 4,98; 4,95]; F por k [0,80; 0,72; 0,65; 0,60]; WikiText 0,675.
- F_XL − F_M(v7L) = +0,092 (escala ajuda; não é "ajuda pouco"). F_XL − F_llama(0,775) = −0,056: não atinge a margem de −0,05 de "a escala conserta" (falta 0,006; fronteira). Previsão registrada (0,70 [0,66; 0,75]) confirmada.
- Julgamento cego (feito pelo orquestrador; `decisivo/julgamento_v7L_xl/analise.json`, controles perfeitos): X1 leitura XL × leitura M = 0,656 [0,566; 0,738]; X2 leitura XL × Pythia-410m = 0,20 e 0,125 (Pythia vence).
- Fonte: `_spark/calm-fila/dec_aval_v7L_xl.json` (números conforme ESTADO_LACO.md 08/12 22:05–22:10). Braço CALM-L: ver seção seguinte.

## Julgamento cego exploratório da v3 (Adendo 9a)
- Controles perfeitos nos 2 juízes.
- J1, leitura × oficial: 0,86 [0,75; 0,92] e 0,97 [0,85; 0,995]; média 0,805 [0,746; 0,859]. O critério registrado (≥ 0,70 nos dois juízes) foi atendido. Notas absolutas no piso: 1,5 × 1,0–1,1.
- J2, calm_leitura × pythia_leitura: 0,66 / 0,64.
- J3, pythia_leitura × pythia_T1: 0,02 / 0,00. A leitura fraca destrói a Pythia.
- Fonte: `decisivo/julgamento_v3/analise.json`.

## v7L sobre o CALM-L (complemento 6)
- Mesma leitura v7L sobre o h do CALM-L (d_h 1536); parou por platô (4250 passos). Campo decisao: **intermediário**, válido, não frágil, sem ressalvas. F_L = 0,666 [0,660; 0,672]; BPB 1,059 [1,038; 1,079]; bits por k [5,55; 5,28; 5,22; 5,16]; F por k ≈ [0,75; 0,67; 0,60; 0,54] (calculado dos bits por k: piso sem h, teto Llama completo); WikiText 1,316 BPB.
- Sanidade: outro documento F = −0,52 [−0,53; −0,50] (ok); embaralhado −0,36.
- Escala: F_M 0,627 < F_L 0,666 < F_XL 0,719 (monótono). F_L − F_llama(0,775) = −0,109. Réguas Pythia (mesma avaliação): 70m 0,656; 160m 0,775; 410m 0,887; 1b 0,930 — o CALM-L fica no nível da Pythia-70m.
- Fonte: `_spark/calm-fila/dec_aval_v7L_l.json`. Sem julgamento cego aqui (orquestrador no Mac).
