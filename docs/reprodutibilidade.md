# Reprodutibilidade

O que é preciso fixar para refazer qualquer número do projeto, e as diferenças em relação ao código
oficial do CALM. As fichas de cada experimento estão em [experimentos.md](experimentos.md).

## Ambiente de referência

Todos os resultados de `results/` foram gerados nesta máquina. Cada JSON repete esses dados no bloco
`meta`.

| Item | Versão |
|---|---|
| Sistema | Windows 11 Home (build 26300) |
| GPU | NVIDIA GeForce RTX 4050 Laptop, 6 GB; driver 596.21; CUDA 12.4 (runtime do PyTorch) |
| CPU e RAM | Intel (família 6, modelo 186); 7,6 GB de RAM |
| Python | 3.11.18, instalado pelo uv 0.13.13 só para o projeto |
| PyTorch | 2.5.1+cu124 |
| Hugging Face | transformers 4.43.0, tokenizers 0.19.1, datasets 3.1.0, accelerate 0.30.1, huggingface-hub 0.35.3, safetensors 0.5.3 |
| Numéricas | numpy 2.1.3, scipy 1.17.1, matplotlib 3.11.2 |

- `requirements.txt` fixa as bibliotecas que importam e é o que os scripts de instalação usam.
- `requirements-lock.txt` lista **todas** as versões do ambiente de referência, inclusive as
  dependências indiretas.

Para reproduzir o ambiente exato, rode depois do `setup_env`:

```powershell
python -m uv pip install --python .venv\Scripts\python.exe -r requirements-lock.txt
```

### Por que essas versões

- **transformers 4.43.0:** é a versão exigida pelo código oficial (issue #16). Ela pede tokenizers
  0.19.x, que não tem pacote pronto para Python 3.13 no Windows. Por isso o projeto usa Python 3.11.
- **flash-attn e deepspeed ficaram de fora.** O primeiro não existe para Windows; o segundo só serve
  ao pré-treino em 8 GPUs.

## Código oficial

Submódulo `external/calm`: [shaochenze/calm](https://github.com/shaochenze/calm), commit
`0249935517df77466a0ef76e33e5a8f18e3fd90a` ("Update README.md"). O projeto não altera nenhum arquivo
dele: importa as classes (`EnergyTransformer`, `Autoencoder`) e acrescenta o que falta em
`src/calm_t6/`.

## Checkpoints

Baixados por `scripts/baixar_checkpoints.py`, com a revisão do Hugging Face fixada. Licença MIT.

| Nome | Repositório | Revisão | Tamanho | Parâmetros |
|---|---|---|---|---|
| autoencoder | `cccczshao/CALM-Autoencoder` | `615a8d00f37f3aebb34e43271d7b61f171bd0c56` | 0,3 GB | 75,8M |
| m | `cccczshao/CALM-M` | `391dbc2b40aa292e8dd6dd8506fd8de46d5e1af6` | 1,8 GB | 371,7M + autoencoder |
| l | `cccczshao/CALM-L` | `95a52d74ee413e353bb2431a0bcdd07330a60726` | 3,2 GB | 735M (paper) + autoencoder |
| xl | `cccczshao/CALM-XL` | `c02d00a9b6fd20cff9dd544de85b186581c8201b` | 3,9 GB | 1,82B (paper) + autoencoder |

O CALM-M foi reenviado pelo autor em 02/12/2025 porque o arquivo anterior estava corrompido
(issue #14). A revisão acima já é a corrigida.

**Arquitetura** (dos `config.json`):

| Parte | Configuração |
|---|---|
| Autoencoder | K = 4 tokens → latente de 128. Encoder e decoder com 2 camadas cada; largura 512, MLP 1280, 8 cabeças. O decoder reaproveita o embedding (pesos amarrados). No treino: KL com peso 0,001 e piso de 0,5 por dimensão; 15% dos tokens zerados e dropout de 15% em z. |
| CALM-M | Llama com 16 camadas, largura 1024, MLP 2752, 16 cabeças e contexto de 2048 vetores (8192 tokens). A entrada são os 4 tokens anteriores embutidos e comprimidos por um MLP (`embed_proj`). A cabeça geradora recebe ruído de 64 dimensões e passa por 4 blocos MLP residuais. Energy loss com β = 1. Vocabulário de 128.257 (Llama 3 + `[PAD]`). |

## Dados

- **Avaliação:** os 62 documentos do WikiText-103 (teste), no arquivo
  `external/calm/data/wikitext_document_level-test.json` do próprio código oficial. O tokenizador é
  o Llama 3 que vem com cada checkpoint. O protocolo está em `src/calm_t6/data.py` e na ficha do E1.
- **Cache:** o `datasets` grava a tokenização em `data/cache/`, fora do git. Pode ser apagado à
  vontade.
- **Treino** (E3 e E4, ainda a fazer): o plano é usar o Pile sem material protegido
  (`monology/pile-uncopyrighted`), o mesmo domínio do pré-treino do CALM, por streaming.

## Diferenças em relação ao código oficial

Nenhuma muda o resultado; a última coluna diz como sabemos.

| Diferença | Por quê | Como sabemos que não muda nada |
|---|---|---|
| Atenção `sdpa` do PyTorch no lugar de `flash_attention_2` | flash-attn não existe para Windows | mesma conta; BrierLM igual ao do paper (5,713 × 5,72) |
| `ae_path` trocado ao carregar (`calm_t6/upstream.py`) | o `config.json` público aponta para o servidor dos autores | os pesos carregam sem chaves faltando ou sobrando (o carregador verifica) |
| BrierLM com 2 amostras por posição (o oficial sorteia 8 e usa as 2 primeiras), sem calcular a energy loss | economia de tempo e memória | `--verificar`: mesmas amostras, diferença de 0,0 contra `CALM.eval_brier` |
| Decodificação em pedaços de 512 vetores | o caminho oficial cria ≈ 4 GB de logits de uma vez | o decoder age bloco a bloco, então dividir é exato; coberto pela mesma verificação |
| `lm_head` do autoencoder reamarrado ao embedding depois de carregar | o `from_pretrained` do CALM inteiro carrega uma cópia separada (valores iguais) | o carregador confere que os valores são iguais antes de amarrar; BrierLM idêntico bloco a bloco antes e depois; −0,26 GB de GPU |
| Windows e Python 3.11 | máquina do grupo | os números batem com o paper e com a reprodução independente da issue #20 |

## Determinismo

- **Mesma máquina e mesmas sementes:** os resultados se repetem exatamente.
  - O E1 foi rodado duas vezes, antes e depois do reamarre do `lm_head`, e os valores de Brier
    ficaram idênticos bloco a bloco.
  - O E0.2 e o E0.3 também se repetiram bit a bit depois da mudança no registro.
- **Outra GPU ou outro driver:** pode haver diferenças pequenas por causa do bf16 e da ordem das
  somas na GPU. Elas devem ficar bem dentro do desvio entre sementes (±0,06 no BrierLM).
- **Brinquedos em CPU:** usam sementes fixas. O E0.1 fixa 4 threads, porque o número de threads
  pode mudar a ordem das somas.

## Registro de cada execução

Todo script grava um JSON em `results/` com:
- **`meta`** (`src/calm_t6/registro.py`):
  - experimento, data e hora, comando;
  - `commit_repositorio` e `repositorio_modificado`, que diz se havia código não commitado (mudanças
    dentro de `results/` não contam);
  - `arquivos_modificados`, `commit_upstream`;
  - versões das bibliotecas e hardware;
  - nos experimentos com checkpoint, a revisão do Hugging Face de cada modelo usado.
- **`config`:** todos os parâmetros, inclusive as constantes internas do script.
- **Os resultados:** médias, desvios, ICs e os valores por semente ou por bloco, quando existem.

Nada pessoal é gravado (sem nome de máquina, usuário ou caminhos absolutos).

**Fluxo para um resultado "oficial":**
1. Commitar o código.
2. Rodar com o repositório limpo, até ver `"repositorio_modificado": false`.
3. Commitar os resultados num commit separado.

Assim, o `commit_repositorio` do JSON aponta exatamente para o código que gerou o número.

## Refazer tudo do zero

Na ordem: `setup_env` → `scripts/baixar_checkpoints.py` → os comandos da tabela "Como rodar" do
[README](../README.md). Os tempos estão lá. Para conferir, compare os campos de resultado dos JSONs
novos com os do git (`git diff results/`). Só `meta` e os tempos (`segundos`) devem mudar.
