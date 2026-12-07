# Resultados do E9 fora do git

Arquivos de resultado (ou dados usados por um resultado) que ficaram fora do repositório: JSONs maiores que 5 MB,
cabeças treinadas e tensores (`.pt`) e arrays (`.npy`/`.npz`). Os originais continuam nas máquinas onde foram gerados.
O sha256 permite conferir uma cópia. Caminhos relativos à raiz do projeto em cada máquina.

Total: 37 arquivos, 1,28 GB.

## Spark: `_spark/calm-fila/`

| Arquivo | Tamanho | sha256 | Máquina |
|---|---|---|---|
| `bk_vazamento-cabeca-decoder-escala.json` | 155,5 MB | `3557587367ef0937500cbbcdfc3f5fb6e515af9a0ac19b472ac01f66253b6bfa` | DGX Spark (GB10) |
| `r1_B-reprojecao-ciclo.json` | 5,3 MB | `62a00e86182101e3cbaeb58e134b8f20b02a30ccb6f0110a5af87156f4b76214` | DGX Spark (GB10) |
| `r2_D-penalidade-latente.json` | 5,1 MB | `94a1efa17bf1a44e44a2e74c022d94b8d36f77f31d32c2985f6e77f982bb6b1e` | DGX Spark (GB10) |
| `r3_C-calibracao-orcamento-M.json` | 8,9 MB | `28a88f1f632eed7713403defaeb8032befd5f46ea5bc8e6c5c41533ae81019e9` | DGX Spark (GB10) |
| `r3_E-escala-cabeca-XL.json` | 8,9 MB | `b43673de3edec32269262e04f0bcf402ebdb4af0e27612ff88e226b9911cb0c6` | DGX Spark (GB10) |
| `r3_E-paridade-maquinas_spark.tensores.pt` | 4,3 MB | `17b9aac7f63d13abb958e935825d085170894b0abfed4d43643e03fa40387f3a` | DGX Spark (GB10) |
| `r4_C-subtreino-cabeca-M_cabeca_final.pt` | 104,9 MB | `24e58c20013cb9c1f3c16a9a712599d4bd06553b027e32458c25191dfa982e52` | DGX Spark (GB10) |
| `r4_C-vazamento-reverso_calm.json` | 5,9 MB | `d6c7263aafc6c23b3d627386b54526049464c1bd646f3b2ec20456bb79b4731b` | DGX Spark (GB10) |
| `r4_F-dominio-continuacao_cabeca_final.pt` | 104,9 MB | `439722c59e03234b6879f7bb0ad91232643c37f6aafdbdd1804ed563893808dc` | DGX Spark (GB10) |
| `r5_F-beta-real-pile_forcado_cabeca_b025.pt` | 104,9 MB | `9968bce8846aab83177724ded0ef22318ba2aa27adb31cbea1b73fd44f7587ce` | DGX Spark (GB10) |
| `r5_F-beta-real-pile_forcado_cabeca_b1.pt` | 104,9 MB | `6f757a0257e47b2e8589540e60069bf97c1a51894737fe1e3a68451c1b78a078` | DGX Spark (GB10) |
| `r5_G-pontuador-nativo.json` | 5,2 MB | `5a3641cc4b155816f49ad1c37a81256551de1396c06247862724c09938d98056` | DGX Spark (GB10) |

## RTX 3050: `_laco/fila3050/saidas/`

| Arquivo | Tamanho | sha256 | Máquina |
|---|---|---|---|
| `saidas/r3_E-paridade-maquinas_3050.tensores.pt` | 4,3 MB | `0433507ae8595c43508914f7664a5a6f83ad94de6d1bcc8aac77abb7f136646f` | RTX 3050 (Linux) |
| `saidas/r4_F-convergencia-brinquedo_bracos/ar16k_s0.cabeca.pt` | 6,4 MB | `9c4dcd2bf044a5e914938a3d61a8e5571a9e8fc028aca76b7e6fa71dac545bee` | RTX 3050 (Linux) |
| `saidas/r4_F-convergencia-brinquedo_bracos/ar_s0.cabeca.pt` | 6,4 MB | `778cf8e113bc0f9b9987c810539fba4c0876799cf71131c517b388e04a245e7f` | RTX 3050 (Linux) |
| `saidas/r4_F-convergencia-brinquedo_bracos/es_b0.25_16k_s0.cabeca.pt` | 6,4 MB | `6c3a6ab26ce4d5de57dc17ead9bdffc823da7aceb9129e2a742e3e6208706b87` | RTX 3050 (Linux) |
| `saidas/r4_F-convergencia-brinquedo_bracos/es_b0.25_s0.cabeca.pt` | 6,4 MB | `347a98e6f3e15abb581875badfa9f8cc93b0a4643be294275f3130ece615a6be` | RTX 3050 (Linux) |
| `saidas/r4_F-convergencia-brinquedo_bracos/es_rep8_s0.cabeca.pt` | 6,4 MB | `22e665ad03ad23141cc268c4505bd16c62efe377bd8ac2ab58f9a3ed5b758261` | RTX 3050 (Linux) |
| `saidas/r4_F-convergencia-brinquedo_bracos/es_s0.cabeca.pt` | 6,4 MB | `44aa83420c828a3fbdc824ebecb1f7090cf3468e00c5479e88ed07e518daa093` | RTX 3050 (Linux) |
| `saidas/r4_F-convergencia-brinquedo_bracos/es_vs_s0.cabeca.pt` | 6,4 MB | `530298dafaf921016fb884d82e53587735fbea175febd12a63cf1783af9ffd05` | RTX 3050 (Linux) |
| `saidas/r5_F-beta-pequeno-16k_bracos/es_b0.25_16k_r8_s0.cabeca.pt` | 6,4 MB | `da97ab29f0e27049b141fb57a78197ea82035b6fda69a890b85b6f16eb6636de` | RTX 3050 (Linux) |
| `saidas/r5_F-beta-pequeno-16k_bracos/es_b0.25_16k_r8_s1.cabeca.pt` | 6,4 MB | `e088c140286df19dcf1a9fd44dd3bceda6e1bc43ff68e8ce9ff459936be455ed` | RTX 3050 (Linux) |
| `saidas/r5_F-beta-pequeno-16k_bracos/es_b0.25_16k_r8_s2.cabeca.pt` | 6,4 MB | `9b4b3347783dbf300c0862f1b97d36418c1c49344e628c0e37fe32213b1509cd` | RTX 3050 (Linux) |
| `saidas/r5_F-beta-pequeno-16k_bracos/es_b0.25_16k_s0.cabeca.pt` | 6,4 MB | `6c3a6ab26ce4d5de57dc17ead9bdffc823da7aceb9129e2a742e3e6208706b87` | RTX 3050 (Linux) |
| `saidas/r5_F-beta-pequeno-16k_bracos/es_b0.25_16k_s1.cabeca.pt` | 6,4 MB | `eb8395cce5156e80744adcfbb0b3ab14e0ed260d402db68fd98dd100a2e38249` | RTX 3050 (Linux) |
| `saidas/r5_F-beta-pequeno-16k_bracos/es_b0.25_16k_s2.cabeca.pt` | 6,4 MB | `27591a322fc3f0d5dc4a372cb198f7dfdd2ba31a9269cd28970068c74d7d2c87` | RTX 3050 (Linux) |
| `saidas/r5_F-beta-pequeno-16k_bracos/passos16k_r8_s0.cabeca.pt` | 6,4 MB | `c982d0e0f5c3868cf9a98e1593c954f35ef5e61d1962ef435153637e59c2acb9` | RTX 3050 (Linux) |
| `saidas/r5_F-beta-pequeno-16k_bracos/passos16k_r8_s1.cabeca.pt` | 6,4 MB | `6b518700e8c6ad1ca8b757cabbce79d2eb6d204bbbe9ee4ebdf2119e6863f420` | RTX 3050 (Linux) |
| `saidas/r5_F-beta-pequeno-16k_bracos/passos16k_r8_s2.cabeca.pt` | 6,4 MB | `b747eeb88e8c067150bea088c431673c93fcf973aaf3c33ebce358358c7bb88c` | RTX 3050 (Linux) |

## Pasta do laço no Linux (`_laco/`)

| Arquivo | Tamanho | sha256 | Máquina |
|---|---|---|---|
| `rodada2/B-ruido-z-mi/fontes/fontes.npz` | 3,0 MB | `1a1d4ca793f56d10111b99173181d200831d1b846558dba10557680f18f4113d` | Linux (CPU/3050), pasta do laço |
| `rodada2/B-ruido-z-mi/_saida_dados/anterior_treino.npy` | 114,4 MB | `53c722aeea8517f420d62b1a55ce6ca08e1cd692f9f5f133bff51752804edb56` | Linux (CPU/3050), pasta do laço |
| `rodada2/B-ruido-z-mi/_saida_dados/blocos_treino.npy` | 457,5 MB | `57c8042fb828ed43775b33d623e35acd8eaacd3ccd9e523db01d172cc2ea9197` | Linux (CPU/3050), pasta do laço |
| `rodada3/E-paridade-maquinas/ruido.pt` | 4,0 MB | `907d721de062d1d049fc95d824d3c7f8857022fe9dd5895a340e33aa80ca9443` | Linux (CPU/3050), pasta do laço |
| `rodada3/F-teto-oraculo/_cache_mu_bar_treino.pt` | 11 KB | `642bd25a6d461e7c1742f1eda006f3e809d4d4cd6d531fe4b5d6281f7d971a90` | Linux (CPU/3050), pasta do laço |
| `rodada3/F-objetivo-conjunta/_ae/ae.pt` | 3,1 MB | `13c96b8cfd070bd50a00e514cc6c2f25574fb7a9b5f853b69c5f12d4287affaf` | Linux (CPU/3050), pasta do laço |
| `rodada4/F-convergencia-brinquedo/_ae/ae.pt` | 3,1 MB | `13c96b8cfd070bd50a00e514cc6c2f25574fb7a9b5f853b69c5f12d4287affaf` | Linux (CPU/3050), pasta do laço |
| `rodada5/r5_F-beta-pequeno-16k/_ae/ae.pt` | 3,1 MB | `13c96b8cfd070bd50a00e514cc6c2f25574fb7a9b5f853b69c5f12d4287affaf` | Linux (CPU/3050), pasta do laço |

Observações:
- `bk_vazamento-cabeca-decoder-escala.json` (163 MB) é o resultado bruto do backlog, ainda sem análise.
- `r1_B-reprojecao-ciclo.json`, `r2_D-penalidade-latente.json`, `r3_C-calibracao-orcamento-M.json`, `r3_E-escala-cabeca-XL.json`,
  `r4_C-vazamento-reverso_calm.json` e `r5_G-pontuador-nativo.json` passam de 5 MB porque guardam amostras por posição; os números
  dos relatórios saem deles e das análises que estão no git (`experiments/e09_coerencia/rodadaN/analise_*.json`).
- As cabeças `*_cabeca_final.pt` e `*_cabeca_b0*.pt` (≈ 105 MB cada) são as continuações de treino da cabeça do CALM-M (R4 e o run
  forçado de β da R5); as `*.cabeca.pt` são as cabeças dos brinquedos.
- `anterior_treino.npy` e `blocos_treino.npy` são dados intermediários do B-ruido-z-mi (item inválido na R2); `ae.pt` é o
  autoencoder de brinquedo (o mesmo arquivo nas três pastas, sha256 igual).
