# r5_C-alvo-modo-treino — o alvo (μ, log σ) do treino oficial é o mesmo que usamos como "z verdadeiro"?

*Rodada 5 · ramo C · nível N0 (CPU do Linux, 0 GPU) · registrado em 07/12/2026 ANTES de rodar.
Escolhas do implementador marcadas "(impl.)".*

## Pergunta
O `train_calm.py` (HF Trainer) chama `model.train()` a cada passo (`trainer.py:3311`, transformers 4.43), o que
propaga o modo treino ao `ae_model` (submódulo registrado do EnergyTransformer; o `self.ae_model.eval()` do `__init__`
é desfeito). No `Encoder.forward` (`modeling_autoencoder.py:70-71`) o ramo `if self.training` converte os embeddings
para bf16, e o `--bf16 True` do `train_energy.sh` põe o forward sob autocast bf16 (accelerate). O alvo da cabeça
oficial (`EnergyTransformer.forward`, linha 226: `self.ae_model.encoder(input_ids=labels)`) veio então de um encoder
diferente do fp32/eval usado em todas as nossas medidas.

## Leitura do código (feita antes de rodar)
- `train_energy.sh`: sem `--model_name_or_path` → `model_class._from_config(config)` em fp32; `--bf16 True` → autocast bf16.
- `EnergyTransformer.__init__`: `ae_model.eval()` e `requires_grad=False`; nada sobrescreve `train()` em `models/`
  (grep sem ocorrência de `def train`). Logo o `model.train()` do Trainer liga `ae_model.encoder.training=True`.
- O alvo chama só `ae_model.encoder` (não `Autoencoder.forward`): a máscara de dropout de tokens (ae_dropout 0,15) e o
  dropout em z ficam FORA do caminho do alvo. O encoder não tem `nn.Dropout` (AELayer = RMSNorm + LlamaMLP); isso é
  conferido no script (contagem de módulos Dropout gravada). Logo "dropout desligado nos dois braços" vale por construção.
- `LlamaRMSNorm` (4.43) calcula em fp32 e devolve `weight(fp32) * h.to(bf16)`: sem autocast, o cast bf16 só arredonda
  os embeddings e a saída normalizada; com autocast, todas as Linear rodam em bf16.

## Hipótese e previsão (resultado nulo esperado)
Em 2.000 blocos do WikiText-103 **train**: mediana por bloco de ‖μ_treino − μ_eval‖/‖σ_post‖ < 0,05 e mediana de
|Δlog σ| (média sobre as 128 dimensões) < 0,02.
**Falsifica "alvo idêntico"** se a mediana ≥ 0,2 (com IC inferior > 0,1): vira CORREÇÃO obrigatória e os itens
r5_B-cabeca-vs-decoder e r5_B-decodificacao-conjunta passam a usar o alvo do treino como "verdadeiro".

## Braços (mesmos 2.000 blocos, mesmos pesos do CALM-M via `carregar_calm("m")`, CPU)
- **E0** eval fp32 (referência; é o que todas as rodadas usaram).
- **Piso** eval fp32, segundo forward independente → Δ deve dar **exatamente 0**.
- **T-cast** `encoder.train()`, sem autocast (só o cast bf16 do `if self.training`).
- **T-oficial** `encoder.train()` + `torch.autocast("cpu", bfloat16)` — braço do código oficial.
- **E-autocast** (impl.) eval + autocast bf16 — separa o cast do autocast.
- (impl.) Se a 3050 estiver livre: T-oficial também em `cuda` (autocast cuda bf16, como no treino real) nos mesmos
  blocos, só o encoder do AE (~0,3 GB, segundos). O CPU continua sendo o resultado principal; o cuda é conferência.

## Métricas
- Principal: por bloco r = ‖μ_braço − μ_E0‖₂ / ‖σ_E0‖₂ (σ = exp(log σ)); mediana sobre os blocos, IC95% por bootstrap
  por documento (2.000 réplicas, semente 0).
- |Δlog σ| = média sobre as dimensões de |log σ_braço − log σ_E0|; mediana e IC por documento.
- Secundárias: fração de blocos em que argmax dec(μ) muda (decoder sempre eval fp32); versão por dimensão
  rms(Δμ/σ_E0); p95 de r; fração de blocos em que dec(μ_E0) reproduz o bloco (sanidade ≈ 1).

## Dados
WikiText-103 train (parquet já baixado do H-sonda, R2), documentos que não estão no teste (hash), ≥ 64 tokens,
cortados em 1024, grade de 4 sem o bloco do BOS (mesmo filtro do r4_B-saida-ae). (impl.) 400 primeiros documentos ×
5 blocos sorteados por documento (`default_rng(2026)`) = 2.000 blocos.

## Guardas
Piso exatamente 0 (senão o resultado é inválido); dtype dos μ conferido em cada braço; módulos Dropout no encoder = 0;
`encoder.training` conferido em cada braço.

## Critério
Higiene; não promove intervenção. Mediana ≥ 0,2 com IC inferior > 0,1 → CORREÇÃO (ressalva no relatório e alvo do
treino nos itens do G1). Entre 0,05 e 0,2 → "diferença pequena", registrada como ressalva sem refazer contas.

## Custo
CPU, ~2–4 min (carga do CALM-M ~30 s; 5 braços × 2.000 blocos de 4 tokens). 0 GPU (a conferência cuda leva segundos).
