# r5_B-decodificacao-conjunta — decodificação conjunta pelo posterior do encoder × argmax por posição

*Rodada 5 · ramo B · nível N1 (3050, CALM-M fp32 e depois Pythia-1b fp16) · registrado em 07/12/2026 ANTES da fila.
Escolhas do implementador marcadas "(impl.)".*

## Pergunta
O argmax independente por posição pode formar, para z fora da região de treino, blocos que nenhum z próximo codificaria.
Reescorar os candidatos pelo posterior do encoder (sem descartar amostras, só trocando a regra de leitura) melhora a
plausibilidade das amostras da cabeça?

## Insumos fixados antes
μ_true = encoder eval fp32 (r5_C-alvo-modo-treino: diferença do alvo do treino 0,012·‖σ‖, nula). Mesmas 60 posições
abertas e mesmas 64 amostras (ruído do r4_C) do r5_B-cabeca-vs-decoder; independente dele.

## Regra
Para cada z: log softmax do decoder (4 × V); candidatos = produto dos top-4 por posição (256 blocos, contém o argmax);
cada candidato t é codificado (encoder eval fp32) e pontuado por log N(z; μ_enc(t), σ_enc(t)) =
−½ Σ_d ((z−μ_d)/σ_d)² − Σ_d log σ_d; escolhe o máximo, desempate por Σ log softmax.
- Placebo 1: escolher por Σ log softmax → deve reproduzir o argmax em ~100%.
- Placebo 2: σ(t) trocado por σ constante (média de σ_enc nos blocos verdadeiros das 500 posições) → vizinho mais próximo em μ.

## Conjuntos de z
- Abertas (60): (c) as 64 amostras da cabeça; μ_true; μ_true + σε (64); controle positivo μ_true + 1,5σε (64)
  (cuda, semente 6262).
- (impl.) Cobertura: 60 posições de intermediária + topo (`default_rng(2)`), 128 amostras da cabeça (cuda 90000 +
  1000·doc + j), mais μ_true e μ_true + σε. Nas abertas a cobertura n=128 é ~0 e não serve de guarda.

## Métrica principal
Log p reverso (Pythia-1b, nats/bloco, `pontuar_blocos` do r4_C): por posição, mediana(conjunta) − mediana(argmax) nas
mesmas amostras z; média sobre posições, IC95% bootstrap por documento (5.000). Secundária: mediana por posição das
diferenças por amostra. Também para o placebo 2 e para o controle positivo.

## Previsões (registradas)
- Erro do decoder: Δ ≥ +3 nats/bloco com IC excluindo 0 nas amostras da cabeça do M.
- Erro da cabeça (z no vazio): |Δ| < 1 nat.
- Controle positivo (μ_true + 1,5σε): a reescora corrige erros residuais (exato conjunta > argmax).
- (Nota do implementador, registrada antes: o r5_B-quase-acerto-hamming mostra que nas abertas 96–98% das amostras
  erram ≥ 3 dos 4 tokens; os top-4 por posição raramente contêm o token verdadeiro, então espero |Δ| pequeno.)

## Guardas
Recuperação exata em μ_true e μ_true + σε: conjunta ≥ argmax − 0,5 p.p. (≥ 99,9% nos posteriores verdadeiros μ_true);
tokens/bloco (tolerância 0,1) e OOV iguais; cobertura n=128 conjunta/argmax ≥ 0,9; placebo 1 ≥ 99%.

## Critério de promoção
Primeira intervenção sem treino com chance de N2: N2 (M/L/XL, ~50 prompts) na R6 se Δ ≥ +3 com IC>0 e todas as guardas
passarem. Se |Δ| < 1, o decoder sai da lista de suspeitos.

## Custo
3050 ~5–7 min (carga + h ~50 s; reescora ~256 candidatos × ~200 z × 120 posições no encoder do AE; Pythia ~2 min).

## Nota do revisor G1 (07/12, antes da fila; não muda previsão nem critério)
- Acrescentada métrica SECUNDÁRIA "por token Pythia" (mediana por posição de lp/ntok, diferença conjunta − argmax, IC por
  doc), porque o log p por bloco depende do nº de tokens Pythia e a regra conjunta tende a escolher blocos com menos
  tokens (teste rápido: 3,96 contra 4,10 tokens/bloco; a guarda de tokens já barra a promoção nesse caso). No teste
  rápido do revisor (4 posições, números fora de critério): +3,0 nats/bloco, mas só +0,36 nat/token [−0,32; 0,59].
  O analista deve ler o Δ por bloco junto com o por token; se o ganho por token tiver IC contendo 0, o Δ por bloco é
  atribuível a blocos mais curtos e não conta como evidência de "erro do decoder". Cópia do código anterior em
  rodada5/_revisao_G1/conjunta_rodar.py.orig.
- [orquestrador 08:45] 1ª execução: OOM na 3050 por concorrência com outro processo (1,4 GB, provável teste de implementador); reenfileirado como _v2 sem mudanças.
