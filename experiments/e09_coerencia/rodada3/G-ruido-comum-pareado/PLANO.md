# r3_G-ruido-comum-pareado — PLANO (registrado antes de rodar)

- **Pergunta**: números aleatórios comuns (CRN) por passo — ruído da cabeça de um torch.Generator de CPU semeado por
  sha256(semente, prompt, passo) e a escolha da votação com random.Random(sha256(semente, prompt, passo, "escolha")),
  independentes do braço/lote — tornam as comparações de geração realmente pareadas e reduzem a variância das diferenças?
- **Ramo**: G (instrumento). **Nível**: N1 (Spark, CALM-M, ~5 min).
- **Desenho**: 20 prompts (prompts_r3: 16 da âncora + 4 novos), sementes {0, 1}, 128 tokens (32 blocos), N=2000;
  braços T=1/2 e T=1/3, cada um em modo "global" (set_seed(semente) + gerador global do dispositivo + `random` do Python,
  como o laço fazia) e modo "crn". O laço é o mesmo (ger_comum.gerar, sem cache KV) nos 4 braços; pesos fp32 + autocast bf16.
  **Ressalva registrada**: neste laço o modo global já consome o RNG na mesma ordem por passo nos dois braços (1 sorteio de
  ruído e 1 random.choices por linha e passo); ele representa o melhor caso da "mesma semente". O CRN acrescenta independência
  de lote/ordem/consumo; se o ganho vier só disso, a razão de dp fica ≈1 aqui.
- **Sanidade (1)**: CRN T=1/2 semente 0 gerado duas vezes em fp32 puro (8 blocos, 20 prompts) → 20/20 idênticos. Idem em bf16 e global.
- **Previsão**: (2) passo mediano de divergência T=1/2×T=1/3 sobe ≥2× (CRN/global), e dp entre prompts de Δ=métrica(T=1/3)−métrica(T=1/2)
  (rep4 de tokens; log-ppl GPT-2) cai ≥30% (razão dp_crn/dp_global com IC por bootstrap de prompts excluindo 1).
  **Falsifica** se a divergência subir <1,5× ou a redução de dp for <15%.
- **Controle nulo**: mesmo braço (T=1/2) com sementes 0×1, com e sem CRN (dp e passo de divergência).
- **Métrica principal**: dp(Δ|CRN)/dp(Δ|global) entre prompts + passo mediano de divergência.
- **Critério**: instrumento; adotado como padrão de geração pareada (N2 do D-penalidade na R4, recanoniza, N3) se passar a sanidade (1)
  e reduzir o dp ≥30% com IC excluindo 1, após validação adversarial.
- **Custo**: ~5 min Spark (8 gerações × 20 prompts × 32 passos com N=2000 + sanidade curta + GPT-2).
