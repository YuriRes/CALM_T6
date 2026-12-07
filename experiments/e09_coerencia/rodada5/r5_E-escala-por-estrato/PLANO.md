# r5_E-escala-por-estrato — a escala melhora só onde o contexto determina o bloco? (M, L, XL na mesma régua)

*Rodada 5 · ramo E · nível N1 (Spark: geração do CALM-L, ~1 min; 3050: pontuação Pythia-1b, ~3 min) + etapa N0 (CPU)
· registrado em 07/12/2026 ANTES de rodar qualquer etapa (inclusive a N0). Escolhas do implementador marcadas "(impl.)".*

## Pergunta
No r4_C-vazamento-reverso a diferença XL − M (mediana por posição do log p reverso sob Pythia-1b) parecia crescer
do estrato aberto ao topo. Escalar o CALM fecha a lacuna nas posições determinadas pelo contexto e quase não mexe nas abertas?

## Problema de desenho detectado antes de rodar (impl.)
Os estratos do r4 (`posicoes_c.json`) foram definidos pelo **c4 do CALM-XL** (aberta c4<1e-3, intermediária, topo c4≥0,05).
Usar esses estratos para comparar XL com M favorece o XL no topo por construção (seleção pelo desfecho de um dos braços).
Por isso a interação principal usa estratos **definidos sem nenhum CALM**:
- **S1 (principal)**: p_ref = exp(log p_Pythia-1b(bloco verdadeiro | contexto)), já gravado em `med_verdadeiro` do
  `fila3050/saidas/r4_C-vazamento-reverso.json` (forward exato, não amostral). Aberta p_ref < 1e-3; intermediária
  1e-3 ≤ p_ref < 0,05; topo p_ref ≥ 0,05 (mesmos limiares numéricos do r4).
- **S2 (sensibilidade)**: p̂ médio do bloco verdadeiro em 64 amostras T=1 da Pythia-410m e do GPT-2
  (`fila3050/saidas/r3_E-escala-cabeca-XL_lm.json`, campo `p_hat_bloco_verdadeiro`). Aberta = média 0; topo = média ≥ 0,05;
  intermediária = o resto.
- **S0 (só reprodução)**: o estrato original por c4 do XL, para reproduzir os números da R4 (−10,5 / −5,1 / −2,1 citados na
  carteira). Não entra no veredito.
- **Pesos**: as 500 posições foram sorteadas estratificadas pelo c4 do XL (300/1485, 100/359, 100/115). Reestratificar por S1/S2
  dentro dessa amostra herda a seleção pelo XL. A análise principal usa **pesos de probabilidade inversa** (população/sorteadas,
  contadas em `r3_E-escala-cabeca-XL.json`), que devolvem estimativas representativas das 1959 posições. A versão sem pesos
  vai junto como sensibilidade.

## Hipótese e previsões (registradas antes; transcritas da carteira, aplicadas ao estrato S1 com pesos)
Métrica: por posição, mediana do log p reverso (Pythia-1b, nats/bloco) das amostras válidas de cada gerador (≥ 8 válidas);
por estrato, média ponderada das diferenças pareadas por posição. Escalas: M (371M sem AE), L (735M), XL (1,83B).
- **P1 (interação)**: I = (XL − M)_topo − (XL − M)_aberto ≥ +5 nats, IC95% > 0.
- **P2 (aberto plano)**: no aberto, M, L e XL a ≤ 3 nats entre si (|XL − M|, |L − M|, |XL − L| ≤ 3), o que dá ≤ 1,5 nat por
  década de parâmetros (XL/M = 0,69 década).
- **P3 (topo ordenado)**: no topo, L entre M e XL (M ≤ L ≤ XL nas médias) e L − M ≥ 3 nats com IC > 0.
- **Falsifica** se o ganho de L ou de XL sobre M no aberto for ≥ 5 nats com IC > 0.
- Etapa N0 (só M e XL, já disponíveis): calcula I, (XL − M) por estrato em S0, S1, S2, com e sem pesos. Se I(S1, pesos)
  tiver IC contendo 0, a etapa N1 continua valendo como medida (o L entra na mesma régua), mas a narrativa "a escala só
  ajuda onde o contexto determina" fica sem base já no N0.

## Etapa N1
1. **Spark** (`rodar_calm.py`, cópia byte a byte do r4: sha256 e7159132…802a; `posicoes_c.json` sha256 95da5bd5…253d,
   hash interno conferido em `carregar_conferido`): `--modelos l`, 64 amostras da cabeça oficial do CALM-L por posição, fp32,
   ruído uniforme do gerador cuda semeado em 7000 + doc (noise_size 64 nos três modelos → o MESMO ruído do M e do XL),
   argmax do decoder do AE. Saída `$SAIDA/r5_E-escala-por-estrato_calm.json`.
2. Orquestrador: `bin/trazer.sh`.
3. **3050** (`pontuar_escala.py`): pontua com Pythia-1b (fp16, mesmo `pontuar_blocos` do r4, mesma retokenização,
   contexto = últimos 256 tokens Pythia com BOS) os blocos do L **e de novo** os do M, do XL e o verdadeiro, na mesma execução
   (as três escalas na mesma régua). As âncoras Pythia-410m e GPT-2-medium vêm do JSON do r4 (não regeradas).
   Guarda de reprodução: as medianas re-pontuadas do M e do XL têm de bater com as do r4 (|Δ| mediano ≤ 0,05 nat, máx ≤ 0,5).

## Métricas de guarda
- Estrato S1/S2 definido sem o XL (acima); S0 só reprodução.
- OOV (fração de palavras completas fora do léxico, mesmo léxico do r4) por escala e estrato; tokens Pythia por bloco por
  escala; blocos especiais/vazios por escala.
- L em fp32, mesmo script (hash acima), mesma semente; revisão HF do L gravada no JSON da Spark.
- n de posições por estrato (S1 com pesos: n efetivo de Kish gravado).

## Controle
Mesmas 500 posições (sha256 igual), mesma semente e mesmo ruído nas três escalas, fp32, mesmo pontuador e mesma retokenização;
Pythia-410m e bloco verdadeiro como âncoras; diferenças pareadas por posição; IC95% por bootstrap por documento
(5000 réplicas, semente 0; pesos IPW fixos por posição).

## Critério de promoção
Diagnóstico para os slides e para a decisão do job de 2 dias. Promove se I ≥ +5 com IC > 0 (S1, pesos) e a curva do aberto
ficar dentro de 3 nats. Guardas: estrato sem XL; reprodução M/XL ok; OOV e tokens/bloco por escala reportados.

## Custo
Spark: carga L ~20–40 s + 500 × 64 amostras (~10 s) ≈ 1 min (r4: M+XL juntos em 46 s).
3050: carga Pythia-1b + pontuação de ~4 × 64 blocos × 500 posições (r4: 191 s para 5 geradores) ≈ 3 min, pico < 3 GB.
CPU: análise < 1 min.

## Comandos
- Spark: `spark:r5_E-escala-por-estrato_calm|python3 <RAIZ_SPARK>/_laco/rodada5/r5_E-escala-por-estrato/rodar_calm.py --modelos l --saida "$SAIDA/r5_E-escala-por-estrato_calm.json"`
- 3050 (depois do `trazer.sh`): `3050:r5_E-escala-por-estrato|$PY rodada5/r5_E-escala-por-estrato/pontuar_escala.py --calm-l ../_spark/calm-fila/r5_E-escala-por-estrato_calm.json --saida "$SAIDA/r5_E-escala-por-estrato.json"`

---
## Resultado da etapa N0 (calculado DEPOIS do registro acima; `resultado_n0.json`)
XL − M por estrato (média das diferenças pareadas das medianas, nats/bloco, IC95% por documento):
- S0 (c4 do XL, sem pesos; reprodução da R4): aberta +2,09 [1,64; 2,57], intermediária +5,11 [3,77; 6,45], topo +10,47 [7,65; 13,14];
  I = +8,39 [5,63; 11,09].
- **S1 (p Pythia-1b, IPW; principal)**: aberta +2,46 [1,99; 2,96] (n 343), intermediária +4,67 [3,48; 5,94] (n 103), topo +6,37 [3,91; 9,12] (n 54);
  **I = +3,90 [1,44; 6,65]** → interação existe (IC > 0), mas abaixo do +5 registrado.
- S1 sem pesos: I = +5,94 [3,13; 8,64]. S2 (p̂ Pythia-410m/GPT-2, IPW): I = +6,04 [2,97; 9,28].
Leitura: cerca de metade da interação da R4 vinha da seleção pelo c4 do XL. A etapa N1 (L) segue registrada como está.

---
## Nota do revisor G3 (R5, 07/12)
- N0 conferido por leitura (S1 sem CALM, IPW pelo sorteio por c4_XL; S0 só reprodução). P1 já falha na N0 (I=+3,90 < +5): o N1 vale para P2/P3 e para pôr o L na régua.
- rodar_calm.py com sha256 igual ao do r4 e posicoes_c.json com o mesmo hash no Linux e na Spark (conferido pelo revisor).
- Dependência de fila: a linha 3050 só depois da Spark + bin/trazer.sh (pontuar_escala.py aborta sem o JSON do L).
- Aprovado.
