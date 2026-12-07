# r3_B-ae-embutido-vs-avulso — PLANO (registrado antes de rodar)

- **Pergunta**: o AE embutido nos checkpoints M/L/XL (chaves `ae_model.*` do `pytorch_model.bin`) é o mesmo
  do CALM-Autoencoder avulso (`checkpoints/CALM-Autoencoder/model.safetensors`, o "checkpoint-30000" do `ae_path`)
  usado por `carregar_autoencoder` em E01, F-dispersão, H-sonda e B-ruido?
- **Ramo**: B. **Nível**: N0 (CPU; M e L no Linux; XL como item curto só CPU na Spark — o XL não existe no Linux).
- **Nota de código**: `carregar_calm` aponta `ae_path` para o avulso, mas depois o `from_pretrained` do EnergyTransformer
  SOBRESCREVE com as chaves `ae_model.*` do checkpoint. Logo a geração usa o embutido; as análises com `carregar_autoencoder`, o avulso.
- **Hipótese nula registrada**: idênticos. **Previsão**: max|Δ| = 0 (≤1e-6 por cast) em todos os tensores `ae_model.*` de M, L e XL.
  **Falsifica** se algum tensor tiver max|Δ| > 1e-4 (ou faltar/sobrar chave, ou forma diferente).
- **Métrica principal**: por tensor, max|Δ|, ‖Δ‖/‖avulso‖, igualdade exata (torch.equal); hash SHA-256 dos bytes de cada tensor.
- **Controles**: (a) embutido contra ele mesmo recarregado do disco (Δ=0 por construção, checa o pipeline);
  (b) M × L (× XL na Spark, via hashes por tensor gravados no JSON) entre si; (c) conjunto de chaves e formas.
- **Estágio condicional** (só se max|Δ| > 1e-4 em algum modelo): reconstrução cruzada em 2000 blocos de 4 tokens do WikiText-103 teste
  (os mesmos para todos os braços, semente 0): acurácia de bloco de encoder_avulso→decoder_embutido, embutido→embutido, avulso→avulso,
  com μ (sem ruído) e com ε~N(0,1)·σ do encoder com a mesma semente. Abaixo de 99,9% → bandeira vermelha (reabrir E01/F/H-sonda/B-ruido).
- **Guarda**: state_dicts carregados um por vez com mmap (23 GB de RAM); nada de GPU.
- **Critério**: diagnóstico, não promove. Δ>1e-4 com reconstrução cruzada <99,9% → bandeira vermelha para o sintetizador.
- **Custo**: 0 GPU; ~2 min CPU (M, L); XL ~1–2 min de CPU no nó da Spark.
- [orquestrador 02:12] correção pós-falha: hash de tensores bf16 via view(int16) (numpy sem bf16); lógica inalterada; reenfileirado como _xl_v2.
