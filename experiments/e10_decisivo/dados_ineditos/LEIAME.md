# dados_ineditos — texto inédito de 2026 do experimento decisivo (item `dec_ineditos`)

Conjunto congelado em **07/12/2026**, antes de qualquer `dec_treino_*`. Gerado sem GPU, na CPU do Linux. Os detalhes estão no PLANO §2.5, §2.6 e na guarda 4.

## sha256 (conferir no `dec_aval` com `sha256sum textos.jsonl prompts.json manifesto.json`)

| arquivo | sha256 |
|---|---|
| `textos.jsonl` | `debf59275c755569de7cd3714aada1058396916d9fd84e0d266f2217b6e618b7` |
| `prompts.json` | `ccde9924beeffd39a49f33a486c843441c880a08c819e299afd7b7db751c3359` |
| `manifesto.json` | `bd029e91f673c6ebdb5448e7dcdad185d0dc2f07ed57ead9f80829459f1b6725` |

O `manifesto.json` também traz o sha256 de `textos.jsonl` e de `prompts.json`, além do sha256 do texto de cada documento. `docs.jsonl` é um link simbólico para `textos.jsonl`, porque o PLANO usa esse nome.

## Conteúdo

São **205 documentos** em inglês, publicados entre **2026-01-03 e 2026-12-07**:

- **141** para o BPB (`papel = "bpb"`), com 750 577 bytes;
- **64** reservados para os prompts de geração (`papel = "prompt"`).

| fonte | docs | prompts | data / licença |
|---|---|---|---|
| The Conversation (feeds Atom com texto completo: edições global, us, uk, au, africa, ca, nz e seções) | 40 | 12 | out–dez/2026, CC BY-ND |
| Global Voices (RSS completo, páginas espalhadas) | 40 | 13 | abr–dez/2026, CC BY |
| Grist (RSS completo, páginas espalhadas) | 40 | 12 | jan–dez/2026 |
| KFF Health News (RSS completo) | 40 | 12 | mar–dez/2026, CC BY-NC-ND |
| Wikipedia (en), páginas do espaço principal **criadas** em 2026 (log de criação, jan–nov) | 40 | 12 | 12/jan–21/nov; data = criação da página |
| Wikinews (en) 2026 | 5 | 3 | jan–mar/2026; o projeto fechou em mai/2026 |

`textos.jsonl` tem um documento por linha, com os campos `id`, `texto`, `fonte`, `data`, `url`, `titulo`, `papel`, `n_bytes`, `n_palavras`, `n_palavras_original`, `frac_13g_wikitext` e `sha256`. Os parágrafos são separados por `\n\n`.

### Desvio do PLANO §2.5 (registrado)

O Wikinews rendeu só 5 documentos com ≥ 400 palavras. Os outros 31 artigos de 2026 eram curtos, e o projeto foi fechado em maio de 2026. Por isso entraram duas fontes no lugar dele: **Grist** (clima e ambiente) e **KFF Health News** (saúde). O teto passou a 40 por fonte, em vez de ~45. Os prompts ficaram em rodízio entre as fontes, e não 16 por fonte.

O total ficou acima da meta: 205 documentos contra ≥ 180, e 141 de BPB contra ≥ 116.

As datas de The Conversation (out–dez) e Global Voices (abr–dez) ficaram concentradas no fim do ano, porque os feeds só alcançam os itens recentes. Todas as datas são ≥ 2026-01-01, posteriores ao treino da Pythia (2023) e do CALM (2025).

## Critérios (fixados em `selecionar.py`, antes de olhar resultados de modelo)

1. `data ≥ 2026-01-01` e texto em inglês (heurística de palavras funcionais).
2. Limpeza:
   - só parágrafos de prosa, sem menus, legendas, embeds, tabelas ou títulos de seção;
   - a Wikipedia é cortada em "See also", "References" e similares;
   - saem os parágrafos de rodapé editorial (divulgação de financiamento do The Conversation, rodapé do KFF, avisos de republicação);
   - **é descartado** o texto que se declara republicação de antes de 2026 (4 casos).
3. Truncamento em ≤ 6000 bytes no fim de um parágrafo. Exige-se ≥ 2000 bytes e ≥ 400 palavras depois do corte. O menor documento tem 2452 bytes e 402 palavras.
4. **Contaminação × WikiText-103.** Foram comparados os 13-gramas de palavras normalizadas (minúsculas, alfanuméricos, `@-@` desfeito) com **train, validation e test** do WikiText-103 raw, document level, 29 566 documentos ao todo. O documento é descartado se mais de 1% dos seus 13-gramas aparecer no WikiText.
   - Resultado: **0 13-gramas em comum** no conjunto final (fração global 0,0) e nenhum documento descartado.
   - Entre todos os candidatos, só 5 13-gramas foram achados.
   - Controle positivo: um documento do WikiText teste, re-pontuado, dá 99,8% de 13-gramas encontrados, então o detector funciona.
   - Os detalhes por documento estão em `contaminacao_wikitext.json`.
   - O cruzamento com o shard de treino do Pile fica com o `dec_dados` (guarda 4).
5. Quase-duplicatas entre documentos, com ≥ 20% de 13-gramas em comum: ficou o de url menor. Foram 6 removidas.
6. No máximo 40 por fonte, em amostra com semente 0. A reserva de 64 prompts é feita em rodízio entre as fontes (semente 0), deixando ≥ 1/3 de cada fonte para o BPB.

Rodar `selecionar.py` de novo com os mesmos candidatos reproduz os sha256 acima; isso foi conferido.

## `prompts.json` (PLANO §2.6)

São 64 itens, `p00`..`p63`, embaralhados com semente 0. A semente de geração de cada prompt é `int(prompt_id[1:])`. Cada item tem:

- `doc_id` e `fonte`;
- **`prompt`**: os primeiros ~240 bytes do documento, cortados em fronteira de palavra, como registrado no PLANO. São 36–40 palavras, e alguns contêm `\n\n`;
- `n_bytes_prompt`;
- **`continuacao_humana`**: os ~400 bytes seguintes ao `prompt`, cortados em fronteira de palavra. É o braço "humano" dos pares cegos;
- `prompt_60_palavras` e `continuacao_humana_apos_60_palavras`: a alternativa com as primeiras 60 palavras, que era a sugestão do pedido. Não é usada por padrão.

## Pares cegos para os juízes (`montar_pares.py`)

Para montar os pares:

```
python3 -I montar_pares.py montar --prompts prompts.json --geracao <dec_geracao.json> [outros.json] \
    [--braco_arquivo calm_oficial_T1=<arquivo>.json] [--alias nome_no_json=nome_padrao] \
    --saida pares --chave _chave
```

Para apurar os votos:

```
python3 -I montar_pares.py apurar --chave _chave/chave_pares.json --votos juiz_sonnet.json juiz_haiku.json --saida apuracao.json
```

**Formatos de geração aceitos:**

- `{"bracos": {braco: [{prompt_id|indice, texto|continuacao|geracao}]}}`;
- `{"amostras": [{braco, prompt_id, texto}]}`;
- `{braco: [...]}`.

As chaves com `_` (por exemplo `_chave`) são ignoradas. Se o texto vier com o prompt na frente, o prompt é removido.

**Nomes padrão dos braços (PLANO §2.6):** `calm_leitura_T1`, `calm_leitura_p09`, `calm_oficial_T1`, `pythia_leitura_T1`, `pythia_leitura_p09`, `pythia_T1` e `pythia_p09`. O braço `humano` vem de `prompts.json`.

**Comparações padrão:**

| comparação | braços |
|---|---|
| J1 | `calm_leitura_T1` × `calm_oficial_T1` |
| J2 | `calm_leitura_T1` × `pythia_leitura_T1` |
| J2b | `calm_leitura_T1` × `pythia_T1` |
| J3 | `pythia_leitura_T1` × `pythia_T1` |
| p09 (exploratórios) | as mesmas comparações com p09 |
| H_* | `humano` × cada braço |

Uma comparação só é montada se os dois braços existirem.

**Normalização:** é a mesma em todos os braços, inclusive o humano. O `@-@` é desfeito, os tokens especiais são removidos, os espaços são colapsados e o texto é cortado em 400 bytes na fronteira de palavra.

**Cegueira:**

- a ordem A/B é sorteada por item, com semente;
- os itens são embaralhados e recebem ids opacos;
- os lotes têm nomes opacos (`lote_Lxx.json`, com a instrução ao juiz) e há também um `pares_cegos.jsonl` com todos.

**Gabarito:** fica em `_chave/chave_pares.json` e **não vai aos juízes**.

**Votos:** cada voto é `{item_id, escolha: "A"|"B"|"empate", juiz?, coerencia_A?, coerencia_B?}`. A apuração dá as vitórias do 1º braço sem empates, com Wilson 95% por juiz, e a média entre juízes.

O teste com gerações falsas sobre os 64 prompts reais montou 8 comparações × 64 pares; está em `_saida_teste/`, fora da sincronização.

## Arquivos

- `baixar.py`: fase 1, download. O cache bruto e o `candidatos.jsonl` ficam em `_saida_bruto/` (39 MB, que não vão para a Spark).
- `selecionar.py`: fase 2, seleção, contaminação, congelamento e prompts.
- `montar_pares.py`: monta os pares cegos e apura os votos.

## Ameaças registradas

- As fontes são jornalismo e enciclopédia, com estilo mais próximo da Wikipedia e da web do Pile do que de código ou ficção.
- As páginas da Wikipedia criadas em 2026 podem ser traduções de artigos mais antigos de outras línguas. O texto em inglês é novo e não tem nenhum 13-grama em comum com o WikiText.
- Os documentos citam fatos anteriores a 2026, por exemplo biografias. O que torna o texto inédito é a redação, não o assunto.
