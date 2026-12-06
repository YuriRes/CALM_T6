# Diário de bordo

O que foi feito, em ordem, com as decisões e os becos sem saída. Serve para quem continuar o projeto
não repetir erros. Entradas novas vão no fim, com data. Os resultados completos estão nas
[fichas](experimentos.md).

## 05/12/2026: montagem do repositório e piloto

**Ambiente**
- O código oficial exige `transformers==4.43.0` (issue #16), que exige `tokenizers` 0.19.x. Essa
  versão não tem pacote para Python 3.13 no Windows. **Decisão:** um Python 3.11 só para o projeto,
  instalado pelo uv (`setup_env.ps1`).
- O script oficial fixa `attn_implementation="flash_attention_2"`, que não existe para Windows.
  **Decisão:** carregar as mesmas classes com atenção `sdpa`, que faz a mesma conta
  (`src/calm_t6/upstream.py`).
- O `config.json` dos checkpoints públicos aponta o `ae_path` para o servidor dos autores.
  **Decisão:** trocar pelo caminho local ao carregar.
- O código oficial entrou como submódulo git com commit fixado (`external/calm` @ 0249935). Os
  checkpoints entraram com revisões do Hugging Face fixadas (`scripts/baixar_checkpoints.py`).

**E1, BrierLM do CALM-M**
- O `eval_brier` oficial monta os logits de todas as posições de uma vez, ≈ 4 GB. Não cabe nos
  6 GB junto com o modelo. **Decisão:** decodificar em pedaços (`src/calm_t6/brier.py`). O decoder age
  bloco a bloco, então o resultado é o mesmo, conferido com `--verificar` (diferença 0,0).
- Resultado: **5,713 ± 0,058** em 10 sementes (paper: 5,72).
- **Achado:** o bootstrap dos 35 blocos dá IC 95% de [4,89; 6,58], uma incerteza do conjunto de
  teste bem maior que o ruído das sementes. Daí a regra de comparar modelos de forma pareada.
- Com block_size 1024, o BrierLM cai para 3,97 (−30%), como na issue #20.

**E1b, E1c e E1d**
- O autoencoder reconstrói 99,987% dos tokens e aguenta ruído até s ≈ 0,5 no latente, com perda
  desprezível.
- A geração do CALM-M saiu ilegível com T = 1, 1/2 e 1/3. Suspeitamos de bug no nosso uso do
  `generate()`.
  - **Teste:** comparar o estado oculto da geração com o da avaliação no mesmo contexto. Deram
    iguais, então o código está certo.
  - O diagnóstico do E1d mostrou a causa real: com N = 200, em 67% das posições as 200 amostras são
    blocos todos diferentes, e a temperatura cai para T = 1.
  - Isso também explica por que T = 1/2 e T = 1/3 geraram o mesmo texto em 4 dos 5 prompts.

**E0, brinquedos ligados ao Bishop**
- **E0.1, primeira versão** (4000 passos, 2 camadas ocultas, 8 amostras por exemplo): o gerador com
  energy score ficou subtreinado, com energy score 0,121, pior que a gaussiana (0,113). Concluir daí
  que "o energy score é pior" seria um erro de otimização, não de modelo.
  - **Decisão:** 8000 passos, 3 camadas ocultas e 16 amostras, iguais para todos os modelos.
  - Resultado: gerador β = 1 com 0,099, contra 0,097 da MDN.
- **E0.2:** a correlação de Spearman entre CE e Brier saía negativa quando as duas concordavam (uma é
  "menor é melhor", a outra "maior é melhor"). **Decisão:** calcular sobre −CE, para que ρ > 0
  signifique concordância.

**Correções ao resumo do grupo** (detalhes no README)
- Os 371M do CALM-M não incluem o autoencoder.
- Usar T ≤ 0,5 não conserta o texto.
- O BrierLM depende do block_size.
- O código oficial devolve o BrierLM em [0, 1], e o paper multiplica por 100.

**`lm_head` desamarrado**
- O `from_pretrained` do CALM inteiro carrega a matriz de saída do decoder do autoencoder como uma
  cópia separada do embedding. Os valores são iguais, mas:
  - a contagem de parâmetros saía errada (autoencoder com 141,5M em vez de 75,8M; total de 513M em
    vez de 447,6M);
  - a cópia gastava 0,26 GB de GPU.
- **Decisão:** reamarrar depois de carregar, conferindo antes que os valores são iguais.
- O E1 foi rodado de novo: os valores ficaram idênticos bloco a bloco, e o pico de memória caiu de
  3,77 para 3,51 GB.

**Repositório**
- Commits sem coautoria, a pedido do grupo. Os três primeiros commits locais foram reescritos antes
  do primeiro push.
- **Registro padronizado (`src/calm_t6/registro.py`):** todo JSON passou a ter `meta` (commit,
  versões, hardware, comando) e `config` (todos os parâmetros). `requirements-lock.txt` guarda o
  ambiente exato.
- Todos os experimentos foram rodados de novo a partir do commit limpo `078f9be`, com os resultados
  no commit `1a07b68`. Os números conferem bit a bit com os anteriores: valores por semente, por
  bloco e os textos gerados.
- **Aviso para quem rodar na GPU do notebook:** uma execução do E1 caiu com
  `CUDA error: CUBLAS_STATUS_EXECUTION_FAILED`. Repetida logo depois, rodou normalmente e com os
  mesmos números. Parece uma falha transitória da GPU, que é dividida com outros programas (launchers
  de jogos e overlays). Se acontecer, feche esses programas e rode de novo; não é bug do código.
- Repositório publicado em <https://github.com/YuriRes/CALM_T6>.

## Próximas entradas

Ao continuar, registre aqui:
- a data e o que foi rodado (com o commit);
- decisões e o motivo;
- o que não funcionou e por quê.

O próximo passo planejado é o E2 ([plano](plano-de-experimentos.md)).
