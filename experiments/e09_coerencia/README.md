# E9: investigação de coerência (código como executado)

Esta pasta guarda o código e os planos do laço que investigou **por que o CALM não gera texto coerente**.
A síntese para quem não acompanhou está em [docs/investigacao-coerencia.md](../../docs/investigacao-coerencia.md);
a ficha, em [docs/experimentos.md](../../docs/experimentos.md#e9-investigação-de-coerência).

## O método em um parágrafo

Foram 5 rodadas automáticas em 06 e 07/12/2026, com 68 itens nas rodadas e mais 7 de ampliação de amostra
(`backlog/`). Cada item tem um `PLANO.md` gravado antes de rodar, com pergunta, ramo da pipeline (A entrada, B
autoencoder, C cabeça, D amostrador, E backbone/escala, F treino, G avaliação), nível de custo, previsão
numérica, métrica principal, guardas, controle pareado e critério de promoção. Depois de rodar, juízes Claude
cegos julgam os textos, analistas aplicam o critério registrado e validadores adversariais (lentes de bug, de
métrica e de recálculo) tentam derrubar cada conclusão. O `RELATORIO.md` de cada rodada traz o veredito pós-validação
e a carteira da rodada seguinte. O método completo está em [CONTEXTO.md](CONTEXTO.md); as correções feitas depois das
validações, em [ESTADO_LACO.md](ESTADO_LACO.md). Quando o texto de um relatório e o `ESTADO_LACO.md` divergem, vale o
`ESTADO_LACO.md`.

## Organização

```
e09_coerencia/
├── CONTEXTO.md              método, ramos, níveis N0–N4 e regras do laço
├── ESTADO_LACO.md           estado e correções pós-validação (prevalecem sobre os relatórios)
├── RESUMO_NOITE_07-12.md    resumo da noite de 06 para 07/12
├── rodada1/ … rodada5/
│   ├── RELATORIO.md         julgamento, vereditos pós-validação, lacunas e proposta da rodada seguinte
│   ├── carteira.json        itens da rodada com hipótese, previsão e critério (R3 a R5)
│   ├── analise_*.json       análises transversais citadas nos relatórios
│   ├── fila_*.txt, rN_*.txt linhas de fila: o comando exato de cada item na Spark e na 3050
│   ├── grava_*, reconf_*, recalc_*, _val_*.py, ...   scripts soltos de análise e validação
│   ├── julgamento/          textos cegos, notas dos juízes, gabarito (chave/) e scripts de análise
│   ├── analise_*/, revisao_*/, val_*/   pastas de análise e validação (sem o "_" inicial; ver abaixo)
│   └── <item>/              um por item: PLANO.md, rodar.py e módulos, entradas pequenas
└── backlog/<bk_item>/       ampliação de amostra enfileirada depois da R5 (LEIAME.md em cada um)
```

Os resultados estão em [results/e09_coerencia/](../../results/e09_coerencia/):
- `r1_*.json` … `r5_*.json` e `bk_*.json` da DGX Spark (GB10), com os nomes originais;
- os da RTX 3050 do Linux (fila `fila3050/saidas`), também com os nomes originais, incluindo as pastas `*_bracos/`
  dos brinquedos;
- `n0/rodadaN/<item>/`: as saídas de N0 (CPU do Linux) que estavam dentro das pastas dos itens (`resultado*.json`,
  `log*.txt` e `n0_fase.json`, `parte0.json`, `parte1.json`, `rotulos_n0.json`, `piloto_sigma.json`,
  `fontes_meta.json`). Saíram daqui para seguir a regra "código em `experiments/`, resultados em `results/`". Um
  relatório que cita `rodada3/<item>/resultado_n0.json` se refere a `results/e09_coerencia/n0/rodada3/<item>/resultado_n0.json`;
- `MANIFESTO_fora_do_git.md`: nome, tamanho, sha256 e máquina de cada resultado que ficou fora do git.

## Cópia congelada: não roda sem ajustar caminhos

- O código foi copiado **como executado**, sem nenhuma edição além da troca de caminhos abaixo.
- Os scripts rodaram **fora** do repositório, na pasta do laço. Importavam a biblioteca `calm_t6` do CALM_T6 no
  commit **23eaa40** (os JSONs registram `meta.commit_repositorio = 23eaa40…` com `repositorio_modificado: false`).
  Esse commit é o da biblioteca, não o do script.
- Os caminhos absolutos viraram marcadores. Para rodar de novo, é preciso trocar os marcadores por caminhos reais e
  recriar as entradas que ficaram de fora (checkpoints, caches do Hugging Face, `.pt` intermediários).
- Os scripts esperam a estrutura da pasta do laço (`_laco/rodadaN/<item>/`, `_spark/calm-fila/`,
  `_laco/fila3050/saidas/`), não a deste repositório. As pastas renomeadas (abaixo) também quebram caminhos internos.

## Sanitização

Trocas feitas em todo arquivo que entrou (código, `.md`, `.json`, `.txt`), byte a byte e sem outra edição:

| Original | Marcador | Ocorrências | Arquivos |
|---|---|---|---|
| raiz do projeto na Spark (pasta pessoal no sistema de arquivos do cluster) | `<RAIZ_SPARK>` | 165 | 50 |
| raiz do projeto no Linux (disco de trabalho montado na pasta do usuário) | `<RAIZ_LINUX>` | 500 | 230 |
| disco de trabalho do Linux, fora da raiz do projeto | `<DISCO_LINUX>` | 2 | 2 |
| nome de usuário na Spark (dentro de um caminho temporário) | `<USUARIO_SPARK>` | 2 | 2 |

Também foram procurados, sem ocorrência depois das trocas: pastas pessoais do Linux e do macOS, outros caminhos no
disco do Linux, nome da máquina Linux, nomes de nó da Spark (`spark` + número), e-mails e tokens (`hf_`, `ghp_`, `sk-`).
O nome "Gustavo" aparece no texto dos planos e relatórios como o responsável que aprovava os níveis de custo, como no
diário do repositório; não é usuário de sistema nem caminho.

## Pastas renomeadas

Pastas cujo nome começava com `_` e que só têm scripts e JSONs pequenos usados como evidência entraram **sem o `_`
inicial**: análises transversais (`_analise_*` → `analise_*`), validações adversariais (`_validacao_*`, `_val_*`,
`_validador` → sem `_`), revisões (`_revisao*` → `revisao*`) e gabaritos dos juízes (`_chave` → `chave`). Lista completa:

- rodada1: `analise_geracao`, `analise_n0`, `analise_tf`, `C-quimeras-pmi/validacao_interp`,
  `G-metrica-coerencia/chave`, `juiz_piloto/chave`, `julgamento/chave`
- rodada2: `B-ruido-z-mi/validacao_bug`, `F-brinquedo-ES-vs-CE/validador`, `G-ancora-pythia/chave`, `julgamento/chave`
- rodada3: `analise_cabeca_real`, `analise_n0_e_juizes`, `C-calibracao-orcamento-M/revisao`,
  `E-escala-cabeca-XL/revisao`, `F-receita-posto-brinquedo/validacao_metrica`, `F-teto-oraculo/revisao`,
  `julgamento/chave`, `julgamento/val_E_recalc`, `r3_D-juizes-confundidores/lote/chave`
- rodada4: `analise_cobertura`, `analise_juizes_geracao`, `julgamento/chave`, `r4_A-fronteira-palavra/revisao`,
  `r4_C-vazamento-reverso/validacao_metrica`, `r4_G-deriva-geracao/validacao_metrica`,
  `r4_G-juiz2-normalizado/lote/chave`, `r4_G-paradoxo-TF-cobertura/revisao`
- rodada5: `analise_instrumentos`, `revisao_G1`, `val_reproj_metrica`, `julgamento/chave`,
  `r5_B-decodificacao-conjunta/val_metrica`, `r5_D-busca-vs-pythia/lote/chave`,
  `r5_D-busca-vs-pythia/lote_juiz3/chave`, `r5_G-reverso-como-juiz/revisao`

Arquivos soltos que começam com `_` (scripts e saídas de validação, como `_val_*.py` ou `_an_juiz_objbusca.json`)
mantiveram o nome. Nenhum arquivo de resultado precisou ser renomeado.

## O que ficou de fora e por quê

- **Saídas de teste e caches:** pastas `_saida_teste*`, `_saida_dados`, `_saida_calib`, `_teste*`, `_ae` (autoencoders
  de brinquedo em `.pt`), `_tok_unsloth`, `__pycache__`, `*.pyc`, arquivos `_cache_*` e `_saida_teste_log*.txt`. São
  testes rápidos de desenvolvimento ou dados intermediários regeráveis, e somam centenas de MB.
- **Caches do Hugging Face** (`datasets--*`, `hf/`, `blobs`) dentro de `_saida_dados`.
- **Binários:** `*.pt`, `*.npy`, `*.npz` (cabeças treinadas, tensores de paridade, fontes do B-ruido). Os que são
  resultado estão no manifesto, com sha256.
- **Arquivos grandes:** entradas de texto > 1 MB (as duas cópias de `wikitext_document_level-validation.json` do
  backlog, 1,16 MB cada, que vêm do dataset público) e JSONs de resultado > 5 MB (no manifesto).
- **Cópias e backups:** `*.bak*`, `rodada5/_ESTADO_LACO.antes_sintese.md` e as cópias antigas `ESTADO_LACO.md.bak_r*`.
- **Arquivos ocultos do macOS** (`._*`) que vieram junto na rodada 1.
- **Orquestração dependente das máquinas:** `bin/` (acesso à Spark, sincronização), os `.sh` da fila da 3050, os logs de
  execução da fila (`fila3050/log_*.txt`) e `ambiente.txt`/`ckpt-l-xl.log` da Spark. As linhas de fila (`fila_*.txt`,
  `rN_*.txt`, `bk_*.txt`) entraram, porque registram o comando exato de cada item.
- **`decisivo/`:** experimento em andamento (leitura discreta treinada sobre o backbone congelado), sem resultado.
- Os arquivos `e2_*` e `e8_*` da Spark já estão no repositório (E2 e E8).

## Atualização de 08/12/2026: backlog

- Entraram os resultados de `bk_sensibilidade-ES-escala` (M, L e XL), `bk_cobertura-escala-3000` (o JSON da Spark, de 8,3 MB,
  acima do corte de 5 MB porque é a entrada da análise) e a parte 3 da referência LM da cobertura (`_lm3`), que já existia em
  07/12 e tinha ficado de fora por engano.
- As análises N0 foram rodadas pelo próprio repositório, com os scripts desta pasta sem mudança:
  `results/e09_coerencia/bk_sensibilidade-ES-escala_analise.json` e `bk_cobertura-escala-3000_analise.json`.
- As gerações `bk_e8-{m,l,xl}-64` estão em `results/e08_n_extremo/ampliacao_64/` (ampliação do E8).
