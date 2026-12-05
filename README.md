# CALM-T6: como melhorar o CALM?

Trabalho final de **Aprendizado de Máquina Supervisionado** (UFG). O ponto de partida são os
checkpoints públicos do **CALM** (*Continuous Autoregressive Language Models*, Shao et al.,
[arXiv 2510.27688](https://arxiv.org/abs/2510.27688), rejeitado no ICLR 2026). O trabalho tem três
partes:

1. reproduzir a avaliação do paper, agora com barras de erro;
2. responder com medidas às críticas dos revisores;
3. testar uma melhoria barata, sempre contra um grupo de controle.

Tudo fica amarrado ao livro-texto da disciplina: Bishop & Bishop, *Deep Learning: Foundations and
Concepts* (Springer, 2024). As seções citadas como §x.y são desse livro.

## A ideia em um parágrafo

Um modelo de linguagem comum prevê um token por vez, com softmax e entropia cruzada (§5.4.4,
§12.3). O CALM faz diferente:

- um autoencoder variacional (§19.2) comprime cada bloco de K = 4 tokens num vetor z ∈ ℝ¹²⁸, e o
  modelo prevê o próximo vetor;
- prever um vetor contínuo é regressão, mas quem minimiza a perda quadrática é a média condicional
  (§4.2), e a média cai entre os modos (§6.5);
- por isso a saída é uma cabeça **geradora**, treinada com o *energy score*, uma regra estritamente
  própria que dispensa verossimilhança;
- sem verossimilhança não há perplexidade, e o paper avalia com o **BrierLM**, que é estimado por
  amostragem (§14.1).

## Onde estamos

| Exp. | Pergunta | Resultado | Bishop |
|---|---|---|---|
| E1 | O BrierLM do paper se reproduz? (CALM-M, WikiText-103, protocolo oficial) | **5,713 ± 0,058** em 10 sementes (paper: 5,72). Nossa conta é idêntica à do código oficial. | §14.1.1 |
| E1 | Qual a incerteza do conjunto de teste? | IC 95% por bootstrap dos 35 blocos: **[4,89; 6,58]**. É bem maior que o ruído das sementes. | §1.2.6 |
| E1 | O protocolo importa? | Com block_size 1024 em vez de 8192, o BrierLM cai para 3,97 ± 0,13 (−30%). | §1.2.6 |
| E1b | O autoencoder reconstrói o texto? | 99,987% de acerto por token. Aguenta ruído de até ≈ 0,4 em z. | §19.1, §19.2 |
| E1c | O texto gerado é bom? | Não: é ilegível com T = 1, 1/2 e 1/3, e T = 1/2 e 1/3 dão o mesmo texto. | §12.3.2 |
| E1d | A temperatura funciona? | Com o padrão de N = 200 amostras, **ela não atua em 67% das posições**. | §14.1.3 |
| E0.1 | MSE, MDN ou energy score no problema inverso do livro? | Energy score no teste: MSE 0,153; MDN 0,097; gerador β = 1 0,099; β = 2 0,57 (colapsa). | §4.2, §6.5 |
| E0.2 | Brier e entropia cruzada ordenam modelos do mesmo jeito? | Na maioria dos casos (ρ = 0,66). A ordem se desfaz (ρ = 0,19) com modelos que zeram tokens possíveis. | §5.2, §14.1.1 |
| E0.3 | Quanto custa a temperatura exata por rejeição? | Num bloco sintético de 4 tokens, T = 1/2 já exige ~2,6 × 10⁵ sorteios por amostra aceita. | §12.3.2, §14.1.3 |

**Próximo passo:** E2, a comparação pareada CALM-M × CALM-L. Depois vêm uma melhoria (E3–E5) e uma
tarefa medida por amostragem (E6). Tudo está em [docs/plano-de-experimentos.md](docs/plano-de-experimentos.md).

## Correções ao resumo do grupo

O piloto mudou quatro afirmações do [resumo](docs/resumo-grupo-calm.pdf):

- **Os 371M parâmetros do CALM-M não incluem o autoencoder.** São backbone 333,7M + compressor de
  entrada 10,5M + cabeça 27,5M. Com o autoencoder (75,8M), o total é 447,6M.
- **"Use T ≤ 0,5" não resolve o texto ruim.** Com N = 200 amostras, em 67% das posições as 200
  amostras são blocos todos diferentes. Sem repetição, a aproximação em lote cai para T = 1 (E1d).
- **O BrierLM depende do protocolo.** O valor oficial usa block_size = 8192; com 1024 ele cai 30%
  (E1, issue #20). Só compare números medidos com o mesmo protocolo.
- **O código devolve o BrierLM em [0, 1]**, e o paper multiplica por 100 (issue #17). Nossos
  números já estão × 100.

## Como rodar

### 1. Ambiente (uma vez; ≈ 15 min, ≈ 3 GB de download e ≈ 5 GB em disco)

O código oficial exige `transformers==4.43.0`, e por isso usamos Python 3.11. Os scripts de
instalação baixam esse Python só para o projeto, com o [uv](https://docs.astral.sh/uv/).

```powershell
git clone --recursive <endereço do repositório>    # ou, depois de clonar: git submodule update --init
cd CALM-T6
powershell -ExecutionPolicy Bypass -File setup_env.ps1          # Windows com GPU NVIDIA
powershell -ExecutionPolicy Bypass -File setup_env.ps1 -Cpu     # Windows sem GPU NVIDIA
```

No Linux ou WSL, use `bash setup_env.sh`; no Google Colab, `bash setup_env.sh --colab`.

### 2. Checkpoints (≈ 2,1 GB para autoencoder + CALM-M)

```powershell
.venv\Scripts\python scripts\baixar_checkpoints.py          # autoencoder + CALM-M
.venv\Scripts\python scripts\baixar_checkpoints.py l        # + CALM-L (3,2 GB)
```

As revisões do Hugging Face estão fixadas no script, então todo o grupo usa os mesmos arquivos.

### 3. Experimentos

Rodar da raiz do repositório. Os tempos foram medidos num notebook com RTX 4050 (6 GB).

| Exp. | Comando (`.venv\Scripts\python ...`) | Tempo | Saída em `results/` |
|---|---|---|---|
| E1 | `experiments\e01_piloto\avaliar_brierlm.py --modelo m --sementes 1 2 3 4 5 6 7 8 9 10 --verificar` | 3 min | `e01_piloto/brierlm_m_bs8192_bf16.json` |
| E1 | `experiments\e01_piloto\avaliar_brierlm.py --modelo m --sementes 1 2 3 --block-size 1024` | 2 min | `e01_piloto/brierlm_m_bs1024_bf16.json` |
| E1b | `experiments\e01_piloto\reconstrucao_ae.py` | 1 min | `e01_piloto/reconstrucao_ae.json`, `.png` |
| E1c | `experiments\e01_piloto\gerar_texto.py` | 2 min | `e01_piloto/geracoes_m.md` |
| E1d | `experiments\e01_piloto\diagnostico_temperatura.py` | 3 min | `e01_piloto/diagnostico_temperatura_m.json` |
| E0.1 | `experiments\e00_brinquedos\colapso_media.py` | 18 min (CPU) | `e00_brinquedos/colapso_media.png`, `.md`, `.json` |
| E0.2 | `experiments\e00_brinquedos\brier_monte_carlo.py` | 1 min (CPU) | `e00_brinquedos/brier_monte_carlo.png`, `.json` |
| E0.3 | `experiments\e00_brinquedos\temperatura_rejeicao.py` | 1 min (CPU) | `e00_brinquedos/temperatura_rejeicao.png`, `.json` |

Cada script grava um JSON com a configuração usada, as versões das bibliotecas e a revisão do
checkpoint. Os experimentos E0 não precisam de GPU nem de checkpoints.

## Estrutura

```
CALM-T6/
├── docs/                    guia de estudo, plano de experimentos e o resumo do grupo
├── src/calm_t6/             código compartilhado pelos experimentos
│   ├── upstream.py          carrega os modelos oficiais (atenção sdpa, ae_path, pesos amarrados)
│   ├── data.py              WikiText-103 em blocos, igual ao script oficial
│   ├── brier.py             BrierLM por amostragem, bootstrap e cabeça trocável (para o E3)
│   ├── scoring_rules.py     energy score para qualquer β
│   └── plot_style.py        cores e estilo das figuras
├── experiments/
│   ├── e00_brinquedos/      E0.1–E0.3: problemas pequenos, em CPU, ligados ao livro
│   └── e01_piloto/          E1–E1d: o CALM-M de verdade
├── results/                 saídas dos experimentos (JSON, MD e PNG; entram no git)
├── scripts/                 download dos checkpoints
├── external/calm/           código oficial (submódulo git, commit 0249935 fixado)
└── checkpoints/             pesos baixados (fora do git)
```

Cada experimento novo ganha sua pasta `experiments/eNN_nome/` e grava em `results/eNN_nome/`.

## Documentos

- [docs/guia-de-estudo.md](docs/guia-de-estudo.md): o que estudar para apresentar, em 8 etapas
  (≈ 21 h), com as seções do Bishop, as equações e as perguntas prováveis da banca.
- [docs/plano-de-experimentos.md](docs/plano-de-experimentos.md): E0–E7, com a crítica que cada um
  responde, o custo e o status.
- [docs/resumo-grupo-calm.pdf](docs/resumo-grupo-calm.pdf): o resumo original do grupo.

O livro do Bishop não está no repositório, por direitos autorais. Os checkpoints do CALM têm
licença MIT.
