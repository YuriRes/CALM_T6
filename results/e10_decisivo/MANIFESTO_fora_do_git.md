# Resultados do E10 fora do git

Arquivos que ficaram fora do repositório: checkpoints e pesos (`.pt`), os dados de treino tokenizados (`.npy`) e o
texto do conjunto inédito 2026 (`textos.jsonl`), que é texto de terceiros. Os originais continuam nas máquinas onde
foram gerados; o sha256 permite conferir uma cópia. Caminhos relativos à pasta `experimentos/` do projeto.

Total: 12 arquivos, 1,92 GB.

| Arquivo | Tamanho | sha256 | Máquina |
|---|---|---|---|
| `_laco/decisivo/dados_ineditos/textos.jsonl` | 1,1 MB | `debf59275c755569de7cd3714aada1058396916d9fd84e0d266f2217b6e618b7` | Linux (CPU) |
| `_spark/calm-fila/dec_leitura_pythia.pt` | 178,5 MB | `e5380bcf27080dade2523c26cd84d562c33c2a23b056713a3f333893717e2fa9` | DGX Spark (GB10) |
| `_spark/calm-fila/dec_ckpt/dec_pythia.pt` | 535,4 MB | `eeae61a91f9b8f126de6f6c36cd249dcefcbd3c90f90e731c367b71371696fb2` | DGX Spark (GB10) |
| `_spark/calm-fila/dec_dados/bytes_alvo_treino_calm.npy` | 625,1 KB | `827019ad1be93cf1eb8a32ec6dbf4a015394851c36dfd7369956cabd068efbbf` | DGX Spark (GB10) |
| `_spark/calm-fila/dec_dados/bytes_alvo_treino_pythia.npy` | 625,1 KB | `ed285233d809e4f4194e4cc03d6a7906d02b2147d02c7534cd3ec86a8141ac00` | DGX Spark (GB10) |
| `_spark/calm-fila/dec_dados/bytes_alvo_val_calm.npy` | 1,4 KB | `25d02d4d943dac09a9675ec8cde2910f391de2497dbb24e52bde300ae0cd3410` | DGX Spark (GB10) |
| `_spark/calm-fila/dec_dados/bytes_alvo_val_pythia.npy` | 1,4 KB | `48fd3dc88fa37400ad90a0322bb7bc25146becdf42b82c398389da35269540db` | DGX Spark (GB10) |
| `_spark/calm-fila/dec_dados/meta.json` | 4,5 KB | `c01007f7a4d8e0d880219b43b2fac9d2a3f53773db23bf099f1c3ea7a19fe5c6` | DGX Spark (GB10) |
| `_spark/calm-fila/dec_dados/treino_calm.npy` | 625,0 MB | `cd26ac71e110f7e63593725fcaf171408fec2003a1fa7338ef0035327ee153be` | DGX Spark (GB10) |
| `_spark/calm-fila/dec_dados/treino_pythia.npy` | 625,0 MB | `9ce0b63c636a232736422836b7e696796e6b770f30448e586a2c78012d860c67` | DGX Spark (GB10) |
| `_spark/calm-fila/dec_dados/val_calm.npy` | 1,3 MB | `c260d14aac51dfd5a9f1933c7907440cfbf16b58733165ffd4d7ce310f8b170e` | DGX Spark (GB10) |
| `_spark/calm-fila/dec_dados/val_pythia.npy` | 1,3 MB | `82d80006b8e176d6763c4ed975ccb1cbdf365b758a0d3a0f46e2ebace21cc2c8` | DGX Spark (GB10) |

Observações:
- `textos.jsonl`: os 205 documentos de 2026 (The Conversation, Global Voices, Grist, KFF Health News, Wikipedia e
  Wikinews), com licenças de terceiros. O sha256 confere com o registrado em `experiments/e10_decisivo/dados_ineditos/LEIAME.md`
  e no `manifesto.json`, que estão no git com as URLs, datas e fontes; `baixar.py` e `selecionar.py` recriam o conjunto.
- `dec_leitura_pythia.pt` e `dec_ckpt/dec_pythia.pt`: leitura AR da v2 sobre a Pythia (pesos finais e checkpoint de retomada).
- `dec_dados/`: fluxo do Pile tokenizado para o treino e a validação das leituras e sondas (os dois tokenizers).
  O resumo está em `results/e10_decisivo/dec_dados.json`.
- As pastas `dec_ckpt_v3`, `dec_ckpt_v4`, `dec_ckpt_v4b` e `dec_ckpt_v5` estão vazias na cópia local (os checkpoints de
  retomada são apagados no fim). As sondas `.pt` da v4 a v6 e a leitura do CALM não estão na cópia local da fila; se existirem,
  ficaram na Spark.

## v7, v7L e braço Llama (08/12/2026)

- Nenhum `.pt` da v7 está na cópia local da fila: as leituras treinadas (`dec_leit7_calm.pt`, `dec_leit7_semh.pt`,
  `dec_leit7L_calm.pt`, `dec_leit7_llama.pt`) e os checkpoints de retomada (`dec_ckpt_v7`, `dec_ckpt_v7L`), se existirem,
  ficaram na Spark. Os JSONs de treino e de avaliação registram o nome de cada `.pt` usado.
- A corrida longa da referência (`dec_leit7L_llama`, `dec_aval_v7L_llama`) ainda estava rodando e não entrou.

## Referência longa do Llama e complemento 6 (08 e 09/12/2026)

- Nenhum `.pt` dessas corridas está na cópia local da fila: `dec_leit7L_llama.pt`, `dec_leit7L_calm_l.pt`,
  `dec_leit7L_calm_xl.pt` e os checkpoints de retomada em `dec_ckpt_v7L`, se existirem, ficaram na Spark (o job já foi
  encerrado). Os JSONs de treino e de avaliação registram o nome de cada `.pt` usado.
- A conferência humana não deixou arquivo fora do git além do próprio formulário, que fica na conta pessoal do Gustavo e
  cujo link não entra no repositório.
