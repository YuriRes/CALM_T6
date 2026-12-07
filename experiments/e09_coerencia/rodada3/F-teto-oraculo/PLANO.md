# r3_F-teto-oraculo — teto de oráculo: quanto da variância de z é incerteza intrínseca do texto (lacuna 3)

*Rodada 3 · ramo F · nível N1 (RTX 3050 + CPU; 0 min de Spark) · registrado em 07/12/2026 antes da fila. Hipótese, previsões e
critério do seletor, transcritos; escolhas do implementador marcadas "(impl.)".*

## Pergunta
O R² ~0,11–0,14 das sondas h→μ (H-sonda) é um teto intrínseco (o próximo bloco é imprevisível) ou o h e o objetivo
desperdiçam informação?

## Hipótese e oráculo
Proposta do oráculo: 64 continuações da Pythia-410m por posição, retokenizadas para o Llama-3, codificadas pelo encoder do AE
e com média dos μ; o R² dessa média contra o μ verdadeiro estima o teto (o que um preditor "bom" do texto consegue).

## Previsões (registradas antes)
- R²_oráculo ≤ 0,15 (IC bootstrap) → teto intrínseco (impl.: limite superior do IC ≤ 0,15).
- R²_oráculo ≥ 0,25 com IC excluindo 0,15 → o h ou o objetivo desperdiçam informação → reabre N4.
- Na leitura "intrínseco", E[tr Var(μ|c)] / Var(μ) explica ≥ 70% do erro da média da cabeça oficial nas posições abertas
  (impl.: Σ tr Var_oráculo / Σ SSE_oficial corrigido, nas posições com p̂_oráculo(bloco verdadeiro) < 0,5).

## Métrica principal
R² = 1 − Σ‖m̂ − μ‖² / Σ‖μ − μ̄_treino‖² nas posições de avaliação do H-sonda, com correção do ruído de MC
(SSE − tr Var̂/n_válidas), comparado à oficial (0,110) e à MLP (0,142) do H-sonda no conjunto todo e à oficial recalculada
nas MESMAS posições (CPU, 64 amostras, mesma correção).

## Desenho (impl.)
- Posições: avaliação do H-sonda (dados.dividir semente 0 → 160 docs, página[:12000], 512 tokens Llama com BOS); 3 por doc
  (permutação semente = índice do doc) → 480 posições. μ̄_treino recalculado nos 3150 docs de treino (como no H-sonda).
- Oráculo: texto do prefixo → Pythia-410m (fp16, contexto completo ≤ 1024 tokens Pythia), 64 continuações de 8 tokens,
  retokenização Llama pela cauda do contexto (válida se reproduz os ids da cauda e sobram ≥ 4 tokens).
- Encoder: AE avulso = embutido (r3_B, idênticos bit a bit), CPU.

## Controles
Mesmas posições, docs e encoder do H-sonda; ruído de MC da média de 64 corrigido como na validação da R2; dois oráculos
(T = 1 puro e top-p 0,9) como sensibilidade (mesmo prefill).

## Guardas
Fração de continuações retokenizadas válidas ≥ 90% (senão a leitura leva "GUARDA FALHOU"); posições sem cauda reprodutível
são contadas e excluídas.

## Critério de promoção
Diagnóstico decisivo para N3 × N4: com ≥ 0,25 e IC excluindo 0,15, o N4 vai como proposta ao Gustavo; com ≤ 0,15, o foco
fica na forma da conjunta.

## Ressalvas registradas antes
- A Pythia-410m não é o processo gerador do texto: R²_oráculo é limite inferior do teto verdadeiro de um preditor perfeito,
  mas é um teto razoável para "o que um LM de 410M extrai do contexto". Um oráculo fraco empurra para "intrínseco".
- O oráculo vê o texto do prefixo (retokenizado), o h vê os mesmos tokens; WikiText está no Pile (os dois em domínio).
- Subamostra de 480 posições (custo); a oficial é recalculada nelas para a comparação justa.

## Custo
3050: ~1 s por posição com a CPU do Linux carregada (8 passos de decodificação de 128 linhas) → ~8–10 min; CPU: μ̄_treino
(~2–4 min), encoder (s), cabeça oficial do M em CPU em 160 docs (~5–8 min). Teste rápido (8 posições, 16 continuações): 124 s.
Pico de VRAM medido 1,4 GB (prefixo compartilhado; o cache HF padrão da Pythia guarda K em fp32 e estourava 3 GB).

## Dependência
r3_B-ae-embutido-vs-avulso: concluído (idênticos).

## Revisão (G2, rodada 3, 07/12 ~02h50, antes da fila)
- **Custo × timeout (40 min da fila 3050):** sob a carga observada da CPU do Linux (load 20–45), oráculo (~8–15 min) + μ̄ do treino
  (~9–15 min) + oficial em CPU (medido pelo revisor: 1,3 s/doc com load ~1, logo ~3,5 min nos 160 docs; até ~15 min sob carga)
  podia passar dos 40 min. Correção: o μ̄ do treino ganhou cache em disco (`_cache_mu_bar_treino.pt`, com a lista de docs
  conferida), pré-calculado pelo revisor em CPU com o mesmo código (`rodar.py --so-mu-bar`, log em `_revisao/mu_bar.log`).
  O resultado é idêntico ao cálculo dentro do item. O `--rapido` não usa o cache. Original em `_revisao/rodar_antes.py.txt`.
- **Ressalva a mais (direção do viés):** as posições são do WikiText-103 *train* (artigos da Wikipédia), que está no Pile, o corpus de
  treino da Pythia. Memorização da Pythia infla o R²_oráculo, ou seja, empurra para "h desperdiça" e para o N4. O CALM também
  foi treinado no Pile, mas a assimetria de capacidade de memorização é desconhecida. Uma leitura "≥ 0,25" exige, antes de ir ao
  Gustavo, checar se o p̂_oráculo do bloco verdadeiro é anômalo (muitas posições com p̂ ≈ 1 fora de cópia).
- O teste rápido (`_saida_teste/rapido.json`, 02:05) é anterior à versão atual do amostrador (02:08) e do rodar.py (02:09): ele
  rodou com ctx 256 e pedaço 16, e o pico foi 2,86 GB. O pico de 1,4 GB com prefixo compartilhado foi medido no lm_ref (mesmo
  amostrador). Risco de VRAM baixo (Pythia fp16 ~0,8 GB; 128 linhas × 8 tokens), mas não medido na configuração final.
