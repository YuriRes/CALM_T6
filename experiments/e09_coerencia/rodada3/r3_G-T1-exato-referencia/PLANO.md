# r3_G-T1-exato-referencia — plano (registrado antes de rodar, 07/12/2026)

**Pergunta.** Em T=1 puro, CALM e Pythia amostram exatamente da própria distribuição. O déficit de coerência persiste
CALM-XL T=1 × Pythia-410m T=1 puro? Se sim → está no modelo; se sumir → está na busca/truncamento. Secundária (lacuna 1):
tabela Δ_CALM/Δ_LM sobre X comuns e R_self da Pythia, para resolver a assimetria do R da R2.

**Ramo:** G. **Nível:** N0 (geração Pythia-410m em CPU do Linux; pontuação Pythia/GPT-2 em CPU; 0 GPU). Os pares entram no
lote de juízes do r3_D-juizes-confundidores (W2).

**Previsão numérica (registrada).**
- Modelo: Pythia T=1 puro > CALM-XL T=1 em ≥ 75% (Wilson por juiz excluindo 50%). Busca: preferência em 40–60%.
- Calibração: Pythia T=1 puro × Pythia top-p 0,9: ≤ 35% para o puro.
- Controle nulo CALM-XL T=1 s0 × s1 ≈ 50% (IC contendo 50%).
- Lacuna 1: Δ_CALM/Δ_LM ≥ 0,7 nos X comuns e queda só nas próprias amostras → "amostrador sobredisperso"; < 1/3 também nos
  X comuns → "modelo".

**Geração (N0).** Mesmos 32 prompts válidos do G-busca-x-modelo-v2 (campo `prompt`: 128 tokens do CALM decodificados, sem BOS).
Pythia-410m fp32 CPU, `do_sample`, top_k=0, top_p=1, T=1 (puro) e top_p=0,9, T=1 (calibração), 200 tokens novos (min=max),
sementes 0 e 1. CALM-XL T=1 = `T1_s0`, `T1_s1` do r2_G-busca-x-modelo-v2_xl (já existe).

**Pares para o juiz (montados aqui, julgados no W2).**
- G-P1puro-XLT1: Pythia T=1 puro s × CALM-XL T1_s (s=0,1) → até 64 pares; gerações inválidas excluídas em par.
- G-P1puro-Pp09: Pythia T=1 puro × Pythia top-p 0,9 (mesma semente) → até 32 pares (s por hash do prompt).
- G-nulo-XLs0s1: CALM-XL T1_s0 × T1_s1 → até 32 pares.
Limpeza = a do R2 (montar_pares.detok, 96 palavras máx., lados cortados no mesmo nº de palavras). Como o CALM T=1 tem 64 tokens
(~45 palavras), os pares ficam com o comprimento do lado menor.

**Métrica principal (W2).** Preferência por Pythia T=1 puro sobre CALM-XL T=1, Wilson por juiz, Holm entre as 3 comparações,
e restrita a pares com coerência ≥ 2.

**Secundária (N0 aqui).**
- R_self da Pythia: Δ_self = PLL_Pythia(humano) − PLL_Pythia(Pythia T=1 puro, cortada em 64 tokens do CALM), nat/caractere,
  por prompt; R_P = Δ_Pythia(próprias)/Δ_GPT2(sobre as amostras da Pythia) — análogo exato do R do CALM; e
  R_self/Δ_LM(CALM T1) como no validador da R2.
- Tabela Δ_CALM/Δ_LM sobre X comuns (embaralhado, Pythia T=0,5) por escala, de `fila3050/saidas/r2_G-busca-x-modelo-v2_lm.json`
  (já pontuado); "humano em loop" NÃO tem logp do CALM salvo nos prompts do G-busca → fica pendente (precisa de GPU).

**Controles e guardas.** Controle nulo no mesmo lote; Pythia gerações sem EOS precoce (min_new_tokens); válidas se ≥ 64 tokens
do CALM após retokenização; A/B por hash; nenhum lote com prompt repetido.

**Critério.** Conclusão para os slides ("modelo" × "busca") só com o controle nulo em ~50%, IC excluindo o limiar e validação
adversarial. Sem isso, a frase continua fora.

**Custo.** 0 GPU; ~15–30 min de CPU (geração 4 × 64 × 200 tokens com 410M; pontuação ~200 textos).

## Emenda (07/12 ~02:05, ANTES de qualquer resultado da Pythia)
A CPU do Linux está disputada (carga ~20 em 12 núcleos; medido 3,5 s por passo de geração com lote 8), e 200 tokens × 4
configurações levariam ~3,5 h. Como os pares são cortados no comprimento do CALM T=1 (64 tokens, ~45 palavras) e o R_self usa
64 tokens do CALM, a geração passa a **80 tokens novos** (≈ 60 palavras, sempre > lado do CALM), e o top-p 0,9 é gerado **só
na semente sorteada por hash** para o par de calibração (a mesma regra do montar_lote). Nada mais muda.

## Adendo do revisor G4 (07/12, ANTES de qualquer julgamento do lote r3)
- Preferência Pythia T=1 puro × CALM-XL T=1: calculada sobre não-empates (Wilson, cluster por prompt), com a taxa de empate
  relatada. Empates altos nos dois lados = "ambos incoerentes", e isso NÃO conta como "busca" (40–60%).
- A leitura "amostrador sobredisperso" da tabela N0 tem um confundidor: o estimador RB do CALM (log da média de N=2000
  amostras) subestima mais os tokens longe das amostras da cabeça (humano) do que as próprias amostras. No r2_G-busca
  (M, 10 prompts), ao passar de N=2000 para 20.000 o PLL do humano sobe 0,27 nat/token e o do T1_s0 sobe 0,17. Esse viés
  diferencial também produz "queda só nas próprias amostras". A leitura só vale depois de controlar isso (ex.: R com N=20.000,
  ou só tokens acima do piso nos dois lados).
