# r2 D-centroide-medoide — plano (registrado antes de rodar, 06/12/2026)

**Pergunta.** O ganho de decodificar a média das amostras da cabeça (1,54× de acurácia por token em teacher forcing,
r1_F) chega à geração? Decodificar o centróide ou o medoide das N = 2000 amostras melhora a coerência julgada sem gerar loops?

**Ramo:** D (amostrador/decodificação). **Nível:** N1 (CALM-M, ~5 min de GPU).

**Hipótese.** As amostras da cabeça são superdispersas (3,38σ do z verdadeiro, r1_F); o centróide (ou o medoide, que fica
no manifold) está mais perto do z verdadeiro e, decodificado, daria blocos mais corretos também na geração.

**Previsão registrada (cética).**
- Escolha forçada centróide × oficial: preferência pelo centróide < 55% (nula).
- Repetição de 4-gramas do centróide ≥ oficial + 5 p.p. (o centróide é busca do modo e leva a loops; o teste rápido
  com 2 prompts e 16 tokens, feito só para checar o código, já mostrou "the the that ...").
- Medoide entre os dois (em preferência e em repetição).
- Promoção exige preferência ≥ 60%.

**Métrica principal.** Preferência na escolha forçada pareada às cegas (julgada no workflow seguinte; pares em
`pares_juiz.centroide_vs_oficial` e `pares_juiz.medoide_vs_oficial`, 32 pares cada, preparados junto com o G-ancora-pythia).
Por ora: repetição de 4-gramas e PLL/ppl GPT-2 (diferenças pareadas com IC por bootstrap de prompts).

**Guardas.** Repetição de 4-gramas ≤ oficial + 5 p.p.; ppl GPT-2 ≤ 1,3× a do oficial (razão geométrica, também pareada com
IC); fallback relatado: contrafactual da regra oficial nos mesmos candidatos, fração de passos em que o bloco do centróide
está entre os N candidatos e em que é o mais votado; diversidade de blocos por geração.

**Controle pareado.** Os 16 prompts do G-ancora-pythia (`prompts16.json`, copiado para esta pasta: WikiText-103 teste
limpo, BOS + 76/80 tokens com corte entre palavras; continuação humana gravada em `humanos`) × sementes 0 e 1; CALM-M,
N = 2000, pesos fp32 com autocast bf16. **Desvio registrado: 160 tokens novos** em vez de 128, como no G-ancora-pythia,
para que as continuações cheguem às 96 palavras da escolha forçada (com 128 tokens o CALM dá ~85–95 palavras). Braços:
`oficial` (T = 1/2, regra do calm_t6; mesmos prompts e regra do CALM-M da âncora), `centroide` (argmax do decoder na média
das N amostras) e `medoide` (amostra com menor soma de distâncias L2 às outras). `set_seed(semente)` antes de cada braço:
os três consomem o mesmo fluxo de ruído do torch, passo a passo (um lote por comprimento de prompt, na mesma ordem).
Os pares D são montados pelo `montar_pares.py` do G-ancora-pythia a partir deste JSON (`--d-arquivo`,
`--d-pares D-centroide-oficial:centroide:oficial D-medoide-oficial:medoide:oficial`).

**Critério de promoção (N2).** Preferência ≥ 60% com IC de Wilson excluindo 50% e guardas cumpridas
(rep ≤ oficial + 5 p.p.; ppl ≤ 1,3×; fallback relatado).

**Custo.** ~5 min de GPU (carga 30 s; 3 braços × 2 sementes × 40 passos × 32 000 decodificações; GPT-2).

**Dependências.** Nenhuma. Alimenta os pares do G-ancora-pythia (mesmos prompts).
