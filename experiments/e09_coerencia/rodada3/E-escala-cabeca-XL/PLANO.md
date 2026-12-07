# r3_E-escala-cabeca-XL — escala × cabeça: piso de variância, lift, sonda e J no XL

*Rodada 3 · ramo E · nível N1 (Spark: XL) + 3050 (referência LM) + N0 (CPU: J) · registrado em 07/12/2026 antes da fila.
Funde r3_E-piso-escala, lacuna 2/H-sonda-escala, o lift XL do R3-EMP-08 e o R3-EMP-05. Hipótese, previsões e critério do
seletor, transcritos; escolhas do implementador marcadas "(impl.)".*

## Pergunta
M e XL compartilham o AE e a arquitetura da cabeça. A dispersão da cabeça é estrutural (igual nas duas escalas) e a escala só
melhora a média nas posições abertas? A dependência intra-bloco que cresce com a escala vem do h ou da cabeça treinada?

## Hipótese
Se a dispersão for estrutural, o piso nas posições determinísticas é igual em M e XL, e a escala só reduz o erro da média nas
abertas. A sonda ridge/MLP sobre o h do XL diz se a dependência crescente vem do h (R² sobe) ou da cabeça (R² estável).
O índice J = Brier-4/Brier-1 por bloco do BrierLM oficial mostra o ganho de conjunta com a métrica oficial.

## Previsões (registradas antes)
- Razão de inflação XL/M ∈ [0,9; 1,1] nas determinísticas.
- Erro da média XL/M ≤ 0,85 nas abertas, IC excluindo 1 (impl.: erro corrigido de MC, truncado em 0 por posição).
- L_XL/L_M ≥ 1,2, IC excluindo 1.
- Sonda: R² ridge XL/M com IC; subida ≥ +0,3 relativa (razão ≥ 1,3) → dependência no h.
- J_XL/J_M ≥ 1,15 ajustado por log Brier-1 (bootstrap pareado por bloco).
- **Cai** se o piso também cair ≥ 15% com a escala (razão de inflação XL/M ≤ 0,85).

## Métricas
- **Principal**: razão XL/M de (Σ tr Cov/Σ tr Σ_post) nas determinísticas, IC bootstrap pareado por posição (pedido) e por
  documento (impl., mais conservador; o que vale para a leitura).
- Secundárias: R² ridge/MLP/oficial XL × M (pareado por documento, SST igual nas duas escalas); lift XL/M (razão de somas e
  geométrico); J (bruto, ajustado por log B1 via regressão log J = α + β log B1 + γ[XL] com β comum, e J/B1³).

## Controles
- Mesmas posições, documentos, AE, N = 2000, ruído e definição de determinística do r3_C (mesmo script, `--modelo xl
  --por-doc 32`; ver o ajuste "por-doc 32" no PLANO do r3_C: com 16/doc a guarda de ≥ 100 determinísticas falharia).
- Sonda com os mesmos docs de treino/validação/avaliação do H-sonda (dados.dividir semente 0, parquet idêntico); M vem do
  r2_H-sonda-cabeca.json (por documento). `sonda.py` é cópia do rodar.py do H-sonda com: sem cabeças retreinadas, guarda 1 só
  pelo h deslocado (a referência r1_F é do M) e SST por documento gravada.
- J nos mesmos 35 blocos e sementes 1–10: M = `_spark/calm-m-brierlm/e1_bs8192_s1-10.json` (as 10 primeiras das 840; mesma
  máquina GB10 e bf16 do XL), XL = `_spark/calm-fila/e2_xl_bs8192_s1-10.json`; L como extra.
- Lift LM (lm_ref.py, 3050): GPT-2 (contexto ≤ 256 tokens) e Pythia-410m (≤ 512, decodificação com prefixo compartilhado
  validada contra o HF: max |Δlogit| 0,0024 em fp32), 64 continuações T = 1 de 8 tokens, retokenizadas em 4 tokens Llama;
  braço embaralhado como controle.

## Guardas
Determinísticas ≥ 100 (senão a razão de inflação é inconclusiva); guarda 1 (deslocamento) e 2 (vazamento) da sonda;
fração válida do LM ≥ 90%.

## Critério de promoção
Diagnóstico. "A escala melhora a conjunta" nos slides só se lift e J tiverem IC excluindo 1, e só depois do
r3_E-paridade-maquinas. Base para N4 só se o R² do XL subir e o r3_F-teto-oraculo der ≥ 0,25.

## Custo
Spark: cabeça XL ~7–9 min (carga 60 s + 1959 posições) + sonda XL ~6 min (extração ~2 min, ridge+MLP ~20 s, avaliação ~1,5 min) ≈ 14 min
(acima dos 9 min estimados pelo seletor; o L fica de fora). 3050: lm_ref nas 1959 posições ~15–25 min (depende da carga de CPU do Linux;
teste rápido 8 posições: 34 s com carga de modelos). CPU: J já feito (segundos).

## Nota de transparência
O N0 do J (`j_brier.py`) foi executado às ~02h20 de 07/12, minutos antes deste arquivo ser escrito; a previsão
(≥ 1,15 ajustado, IC excluindo 1) e o ajuste por log B1 já estavam registrados pelo seletor da rodada 3.

## Dependências
r3_C (mesmas posições e rótulos); r3_E-paridade-maquinas para interpretar M × XL.

## Correção do revisor (G2, rodada 3, 07/12 ~02h50, ANTES da fila)
- Determinística passa a ser a prospectiva do r3_C corrigido: p_max (Pythia-410m ou GPT-2 alinhado) ≥ 0,5. São 27 posições,
  e a guarda de ≥ 100 falha por construção. As previsões de inflação XL/M ([0,9; 1,1] e "cai se ≤ 0,85") ficam exploratórias
  (`previsoes.inflacao_guarda_det_ge_100 = false`). A definição antiga (cópia do alvo) é reportada só como regime descritivo
  (`regime_def_antiga_*`). Motivo: "cópia" usa o bloco verdadeiro, e as cópias têm p_Pythia mediano 0,08 (ver PLANO do r3_C).
- Sonda: "R² estável" agora exige IC95 da razão XL/M com limite superior < 1,3, ou seja, excluindo a subida de 30%. Antes
  bastava o limite inferior ≤ 1,1, o que rotulava como estável um IC largo. Caso contrário a leitura é "inconclusivo (IC largo)".
- J (N0) recalculado pelo revisor: bate exatamente (`_revisao/J_recalc.json`). A previsão está FALSIFICADA.
  B4/B1⁴ por bloco, XL/M ≈ 0,60. Ou seja, nem o J bruto nem o J ajustado sustentam "escala melhora a conjunta" pela métrica oficial.
- Original da análise em `_revisao/analisar_antes.py.txt`.
