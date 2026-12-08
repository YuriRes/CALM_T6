# E10: experimento decisivo (código como executado)

Esta pasta guarda o código, o plano e as notas do experimento decisivo, que continua a investigação de coerência do
[E9](../e09_coerencia/). A ficha está em [docs/experimentos.md](../../docs/experimentos.md#e10-experimento-decisivo);
o resumo, na seção "Continuação: E10" de [docs/investigacao-coerencia.md](../../docs/investigacao-coerencia.md).

## A pergunta e o método em um parágrafo

O E9 deixou de pé "a distribuição que a cabeça põe em z, dado h". O decisivo pergunta se isso é **(A)** a cabeça
que não expressa o que o backbone sabe ou **(B)** o próprio h que é pobre. Treina-se uma leitura nova sobre o backbone
**congelado** do CALM-M e a mesma leitura, com a mesma receita, sobre a Pythia-410m, que serve de controle positivo
(um backbone que sabidamente "sabe"). A leitura vai direto de h para tokens, com entropia cruzada, sem passar pelo
autoencoder. A avaliação usa um conjunto **inédito de 2026** (posterior ao treino dos dois modelos) e o WikiText-103.
O [PLANO.md](PLANO.md) foi registrado antes de qualquer código; cada versão nova entrou como adendo gravado **antes de
rodar** (Adendos 1 a 9 e 9a), com o critério de decisão de cada uma.

## Versões

| Versão | Adendo | O que muda | Código |
|---|---|---|---|
| v2 | PLANO, 1 a 3 | leitura autorregressiva (transformer 6 × 512) treinada do zero | `leitura.py`, `treinar.py`, `avaliar.py`, `gerar.py`, `dados.py`, `smoke.py`, `comum.py`, `fila_dec.txt`, `fila_dec_v2.txt` |
| v3 | 4 | a mesma leitura, ancorada no vocabulário congelado do backbone | `leitura_v3.py`, `treinar_v3.py`, `avaliar_v3.py`, `gerar_v3.py`, `fila_dec_v3*.txt` |
| v4 | 5 | sondas lineares por posição k = 1..4, sobre a matriz de vocabulário fixa | `sonda_v4.py`, `treinar_v4.py`, `avaliar_v4.py`, `fila_dec_v4.txt` |
| v4b | 6 | melhor camada de cada modelo e linha de base só com embeddings | `sonda_v4b.py`, `treinar_v4b.py`, `avaliar_v4b.py`, `fila_dec_v4b.txt` |
| v5 | 7 | as sondas da v4 com 5× mais passos (3500) | `treinar_v4.py`, `avaliar_v4.py`, `fila_dec_v5.txt` |
| v6 | 8 | matriz de vocabulário treinável (mesma classe de funções nos dois braços) | `sonda_v6.py`, `treinar_v6.py`, `avaliar_v6.py`, `fila_dec_v6.txt` |
| 9a | 9a | julgamento cego exploratório dos textos gerados pela v3 | `montar_juiz_v3.py`, `analisar_juiz_v3.py`, `julgamento_v3/` |
| v7 | 9 | leitura com decoder pré-treinado (**em andamento**) | fora desta pasta; entra num PR próprio |

Outros arquivos:
- `LEIAME.md`: notas do implementador e dos revisores, por versão (inclui a seção da v7, gravada antes de rodar);
- `NOTA_V2_EXPLORATORIA.md`, `NOTA_V3_EXPLORATORIA.md`: leitura das versões com controle reprovado;
- `analise_tendencia_v4_v5.{py,json,md}`: extrapolação da tendência de Δ_k entre a v4 e a v5 (N0 na CPU);
- `analise_curvas.py`: trajetória de R na validação do Pile, pedida pelo revisor (Adendo 2); `g3_comum.py`: cópia da
  amostragem oficial da cabeça (rodada 2);
- `RELATORIO.md`: o `RELATORIO_DECISIVO.md` do laço, com o veredito de cada versão;
- `dados_ineditos/`: scripts de coleta e seleção do conjunto inédito 2026, o `manifesto.json` (fontes, URLs, datas e
  sha256 de cada documento), os `prompts.json` da geração e a checagem de contaminação contra o WikiText-103.

Os resultados (`dec_*.json`) estão em [results/e10_decisivo/](../../results/e10_decisivo/), com os nomes originais.
O que ficou fora do git está em `results/e10_decisivo/MANIFESTO_fora_do_git.md`, com sha256.

## Cópia congelada: não roda sem ajustar caminhos

- O código foi copiado **como executado**. Além da troca de caminhos e de um e-mail (abaixo), nada foi editado.
- Os scripts rodaram **fora** do repositório, na pasta do laço (`_laco/decisivo/`), e importavam a biblioteca `calm_t6`
  no commit **23eaa40**. Todos os `dec_*.json` registram `meta.commit_repositorio = 23eaa40…` com
  `repositorio_modificado: false`; esse é o commit da biblioteca, não o do script.
- Para rodar de novo é preciso trocar os marcadores por caminhos reais, recriar `dados_ineditos/textos.jsonl` (com
  `baixar.py` e `selecionar.py`, conferindo o sha256 do `manifesto.json`) e regenerar `dec_dados/`.
- O PLANO e o LEIAME entram inteiros, com o Adendo 9 e a seção da v7, porque são registro prévio. Os scripts da v7
  (`*_v7.py`) e a `fila_dec_v7.txt` ficaram de fora.

## Sanitização

Trocas feitas em todo arquivo que entrou, byte a byte:

| Original | Marcador | Ocorrências | Arquivos |
|---|---|---|---|
| raiz do projeto na Spark (pasta pessoal no sistema de arquivos do cluster) | `<RAIZ_SPARK>` | 313 | 37 |
| raiz do projeto no Linux (disco de trabalho montado na pasta do usuário) | `<RAIZ_LINUX>` | 2 | 2 |
| e-mail de contato no User-Agent de `dados_ineditos/baixar.py` | `<EMAIL_CONTATO>` | 1 | 1 |

Também foram procurados, sem ocorrência depois das trocas: pastas pessoais do Linux e do macOS, nome da máquina Linux,
nomes de nó da Spark, outros e-mails e tokens. Um texto gerado pela leitura da v3 (`dec_geracao_v3.json`) contém uma
pseudo-URL inventada pelo modelo com "@"; não é endereço real e não foi editada.

## Pastas renomeadas

- `julgamento_v3/_chave` → `julgamento_v3/chave` (gabarito do julgamento cego 9a).

## O que ficou de fora e por quê

- **v7** (em andamento): `avaliar_v7.py`, `gerar_v7.py`, `leitura_v7.py`, `treinar_v7.py` e `fila_dec_v7.txt`.
- **`dados_ineditos/textos.jsonl`** (1,1 MB): é texto de terceiros (notícias de The Conversation, Global Voices, Grist e
  KFF Health News, mais Wikipedia e Wikinews, com licenças CC BY, CC BY-ND, CC BY-NC-ND e outras). Vai para o manifesto
  com sha256. O `manifesto.json` e o `prompts.json` entraram; o `prompts.json` traz trechos curtos dos 64 documentos de
  prompt (~240 bytes de prompt e ~400 bytes de continuação humana cada).
- **`dados_ineditos/_saida_bruto/`** (downloads brutos) e **`dados_ineditos/docs.jsonl`** (link simbólico para `textos.jsonl`).
- **`_saida_teste/`** (testes rápidos na CPU, versões antigas de arquivos `.antes_*`, checkpoints de teste) e `__pycache__`.
- **Binários e dados de treino:** `dec_leitura_pythia.pt`, `dec_ckpt/` e `dec_dados/` da Spark (no manifesto).
