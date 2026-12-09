# decisivo — leitura discreta AR sobre o backbone congelado do CALM-M × a mesma leitura sobre a Pythia-410m

*Experimento decisivo, pedido pelo Gustavo em 07/12/2026. Ramos E/F, nível N3: treino de uma leitura nova, backbone congelado. Máquinas: Spark (GB10), 3050 só para teste rápido, CPU do Linux para dados e análise.
Este plano foi registrado em 07/12/2026, ANTES de qualquer código. O que o desenhista escolheu sem vir do pedido está marcado "(des.)".
Código só em `experimentos/_laco/decisivo/`. Na Spark: `$P/_laco/decisivo/`. Ids de fila com prefixo `dec_`.*

---

## 1. Pergunta

Por que o CALM não gera texto coerente? As rodadas 1–5 tiraram de cena a busca, a temperatura, o decoder por argmax, o acúmulo de erro e bugs. O que sobrou foi "a distribuição que a cabeça põe em z, dado h" (R5 §1). A pergunta é se isso é **falha da cabeça** ou **pobreza do próprio h**:

- **(A) O backbone sabe e a cabeça não expressa.** h_j tem a informação do próximo bloco. A cabeça contínua com energy score (mais o decoder do AE) não consegue transformar isso em amostras coerentes.
- **(B) O próprio h é pobre.** Treinado sob o objetivo do CALM, o backbone aprendeu representações fracas. Nenhuma leitura, por boa que seja, tira dele um próximo bloco no nível de um LM comum de tamanho parecido.

As duas podem valer ao mesmo tempo. O desenho mede (B) em escala contínua (eixo de BPB) e (A) pelo juiz e pelo BrierLM no mesmo tokenizer (eixo de geração). A decisão sai de uma tabela 2D (§5).

Por que as rodadas anteriores não respondiam isso: a H-sonda (R2) e a sonda linear (R5) mediam h → **z** (R² da média, 0,11–0,16) e ficavam presas à geometria do AE. Elas também não tinham controle positivo treinado do mesmo jeito. Aqui a leitura vai direto de h para **tokens**, com entropia cruzada, sem passar pelo AE. O controle positivo usa a mesma arquitetura e a mesma receita sobre um backbone que sabidamente "sabe".

---

## 2. Desenho

### 2.1 Estados h (os mesmos que a cabeça oficial recebe)
- **CALM-M:** `h = calm_t6.brier.estados_ocultos(modelo, input_ids)`, ou seja, `modelo.transformer(inputs_embeds=embed_proj(embed_tokens(ids).reshape(b, L/4, -1))[:, :-1])[0]`. Tem forma (B, L/4 − 1, 1024). O h_j vê os blocos 0..j e prevê o bloco j+1: os tokens 4(j+1)..4(j+1)+3. As sequências começam com BOS 128000, como no treino do CALM. Backbone em `eval()`, `torch.no_grad()`, autocast bf16. h é calculado on the fly e **nunca** é gravado em disco.
- **Pythia-410m (controle positivo):** `GPTNeoXModel(...).last_hidden_state`, a saída depois de `final_layer_norm`, ou seja, a entrada de `embed_out`. Também tem d = 1024, a mesma largura do CALM-M. O estado vem da posição 4j+3, o último token do bloco j no tokenizer da Pythia. Ele vê os tokens 0..4j+3 e prevê os tokens 4j+4..4j+7. O conjunto de informação é o mesmo do CALM (tudo até o fim do bloco j). (des.) Usar a última camada, e não a melhor camada intermediária, por simetria com o CALM: a cabeça oficial também recebe a última. O token 0 é `<|endoftext|>` (id 0), separador de documento.

### 2.2 Leitura discreta autorregressiva (idêntica nos dois braços, exceto pelo vocabulário)
(des.) Arquitetura fixada aqui:
- **Prefixo:** `LayerNorm(h)` → `Linear(1024 → 4×512)` → 4 vetores de prefixo. São 4, e não 1, para não comprimir h de 1024 para 512 antes de qualquer processamento. Esse gargalo artificial puniria os dois braços e diluiria a diferença.
- **Sequência por bloco:** `[p1, p2, p3, p4, e(x1), e(x2), e(x3)]`, com 7 posições e embeddings posicionais aprendidos. Atenção causal só **dentro** do bloco: a leitura não vê nenhum token anterior a não ser através de h. As saídas nas posições p4, e(x1), e(x2) e e(x3) preveem x1, x2, x3 e x4. Teacher forcing.
- **Corpo:** 6 camadas pre-LN, d = 512, 8 cabeças, MLP 4× GELU, dropout 0. Cerca de 18,9 M parâmetros no corpo mais 2,1 M na projeção, ou seja, **~21 M não-embedding, idênticos nos dois braços**.
- **Embeddings de entrada e saída atados.** Llama-3: 128 257 × 512 = 65,7 M, total ~87 M. GPT-NeoX: 50 304 × 512 = 25,8 M, total ~47 M. A diferença vem só do vocabulário e fica registrada como assimetria (§8).
- Inicialização aleatória nos dois braços (semente 0). **Nada** é copiado dos embeddings ou do `embed_out` dos backbones. Assim o controle positivo não ganha vantagem herdada.

### 2.3 Treino (receita idêntica nos dois braços)
- **Dados:** `monology/pile-uncopyrighted`, revisão `refs/convert/parquet`, `default/partial-train/0000.parquet` e seguintes, até atingir o orçamento. É a mesma fonte do r4_F; o CALM foi treinado nos shards 02–29. **Ficam fora os documentos com `pile_set_name` = "Wikipedia (en)"**, para não contaminar o WikiText-103 teste. Também saem os documentos com < 1500 caracteres. Os primeiros 300 documentos elegíveis viram **validação**; o resto vira treino.
- **Mesmos documentos, na mesma ordem, nos dois braços.** O item `dec_dados` tokeniza o mesmo fluxo de documentos com os dois tokenizers e empacota cada um em sequências de 2048 tokens. Uma sequência de 2048 tokens são 512 blocos, logo 511 blocos-alvo por sequência nos dois braços. Os separadores são BOS (Llama) e EOT (NeoX). Só **tokens** são gravados (uint32), nunca h.
- **"Mesmos tokens de treino"** quer dizer, por definição (des.): mesmos documentos, mesma ordem, mesmo número de passos e mesmo número de tokens-alvo por passo. Os bytes vistos diferem cerca de 10%, porque o Llama-3 é mais compacto, e são registrados.
- **Lote:** 32 sequências × 2048 tokens = 65 536 tokens-alvo por passo (16 352 blocos). Microlotes de 8 sequências com acumulação 4×. A entropia cruzada é calculada em pedaços de blocos, para não materializar logits de 128k × 65k.
- **Otimizador:** AdamW com β (0,9; 0,95), wd 0,1 (exceto LN e bias), clip 1,0. lr de pico 3e-4, aquecimento linear em 5% dos passos, cosseno até 3e-5. Autocast bf16; perda em fp32.
- **Passos N:** fixados pelo `dec_smoke` com a regra registrada `N = min(2500, ⌊6600 s / max(t_passo_CALM, t_passo_Pythia)⌋)`, igual nos dois braços. Isso dá ≤ 1 h 50 de treino por braço. Com t ≈ 2,5 s/passo, N ≈ 2500 e ~164 M tokens. **Se N < 760 (< 50 M tokens), o experimento para** e volta ao Gustavo antes de treinar.
- **Validação:** perda nos 300 documentos de validação (~600 sequências) a cada 10% dos passos e no fim. Registrar bits por token por posição k = 1..4.
- **Checkpoints:** o completo (pesos + otimizador, ~1 GB) vai para `$T/dec/` a cada 15 min; se `$T` não existir, vai para `$SAIDA/dec_ckpt/`, que é apagado no fim. O final pequeno (pesos em bf16, CALM ~175 MB, Pythia ~95 MB) vai para `$SAIDA/dec_leitura_{calm,pythia}.pt`. Timebox interno: com 1 h 55 decorridas, salva e sai com `"incompleto": true`. Nesse caso o item de continuação (`_2`) retoma do checkpoint até o MESMO N.

### 2.4 Piso "sem h" (secundário, recomendado)
Mesma leitura e mesma receita, mas com h trocado por um vetor constante aprendido. Vira um LM de 4 tokens que só vê o próprio bloco. É treinado nos dois tokenizers, com os mesmos dados e o mesmo N se o tempo couber; se não couber, com N/4, marcado `"piso_aproximado": true`. Serve para medir **quanta informação h acrescenta**: ganho = BPB_sem-h − BPB_com-h, em cada tokenizer. Daí sai a fração **F = ganho_CALM / ganho_Pythia**.

### 2.5 Avaliação
- **Texto inédito 2026 (principal):** ≥ 180 documentos em inglês, publicados a partir de 01/01/2026, depois do treino de todos os modelos (o Pile é de 2020, a Pythia de 2023, o CALM de 2025). (des.) As fontes, com mistura para não ficar presa a um domínio, são:
  - Wikinews (en), artigos de 2026;
  - Global Voices (en, CC BY), 2026;
  - The Conversation (en), 2026;
  - artigos novos da Wikipedia (en) criados em 2026, pela API, com data de criação da página ≥ 2026-01-01.

  A meta é cerca de 45 por fonte. Cada documento é limpo (só texto corrido, sem menus) e precisa ter ≥ 2000 bytes; é truncado em ≤ 6000 bytes no fim de um parágrafo.
  O conjunto é **congelado** num manifesto `decisivo/dados_ineditos/manifesto.json`, com url, fonte, data de publicação, número de bytes e sha256 do texto limpo, mais o sha256 do arquivo inteiro. Isso acontece ANTES de `dec_treino_*` começar.
  64 documentos (16 por fonte, sorteados com semente 0) ficam reservados para os **prompts de geração**. Os outros, ≥ 116, são o conjunto de **BPB**.
- **WikiText-103 teste (comparabilidade):** os 60 documentos do formato documento (`calm_t6.paths.WIKITEXT_TESTE`), em segmentos de ≤ 6000 bytes. Ressalva: os dois backbones viram Wikipedia no pré-treino, então é secundário.
- **Métrica principal, BPB:** em cada segmento e em cada modelo, `bits = Σ −log2 p(token)` nos tokens a partir do 4º token de texto (os blocos 1.. no CALM; as posições ≥ 4 na Pythia), com o segmento cortado num múltiplo de 4 tokens. `bytes = len(decode(ids_pontuados).encode("utf-8"))`. BPB = Σ bits / Σ bytes, como razão de somas, com IC por bootstrap por documento (5000 reamostras). As comparações são pareadas por documento.
- **Modelos pontuados:** CALM+leitura, Pythia+leitura, Pythia-410m AR completa, Pythia-160m AR completa e os pisos sem h (se houver). As Pythias completas são pontuadas nas MESMAS posições da Pythia+leitura, com contexto completo do segmento.
- **Secundárias:**
  - bits por posição k = 1..4 dentro do bloco, para ver onde está o déficit;
  - bytes por token de cada tokenizer;
  - Pythia+leitura × Pythia-410m só no k = 1, para checar se a leitura reproduz o unembedding;
  - **BrierLM de CALM+leitura no protocolo do `calm_t6` (WikiText teste, 2 amostras exatas por posição), contra o oficial 5,699 ± 0,055.** Esse é o único confronto **no mesmo tokenizer e na mesma métrica do paper** entre a leitura e a cabeça oficial.

### 2.6 Geração (para juízes cegos depois)
Os 64 prompts são os primeiros ~240 bytes de cada documento reservado, cortados em fronteira de palavra. Cada modelo tokeniza com o próprio tokenizer. No CALM, os tokens do prompt (com BOS) são cortados à esquerda até um múltiplo de 4. Uma semente por prompt e por braço (semente = índice do prompt).

| braço | como gera |
|---|---|
| `calm_leitura_T1` | backbone do CALM + leitura amostrando x1..x4 autorregressivamente a T=1. O bloco volta pelo caminho oficial (`embed_tokens` + `embed_proj`, com KV cache, como em `d_comum.gerar_lote_multi`) |
| `calm_leitura_p09` | o mesmo, com top-p 0,9 por token |
| `calm_oficial_T1` | cabeça oficial + decoder, amostragem exata a T=1 (passo oficial do `g3_comum`) |
| `pythia_leitura_T1` / `pythia_leitura_p09` | Pythia-410m + leitura, o bloco volta como 4 tokens normais da Pythia |
| `pythia_T1` / `pythia_p09` | Pythia-410m AR comum |

São 96 tokens novos no CALM e 104 na Pythia (≈ mesmo número de bytes). Os textos são truncados em 400 bytes na fronteira de palavra e normalizados (espaços, "@-@") antes de ir aos juízes. Tudo vai para `$SAIDA/dec_geracao.json`, com a chave de braços separada (`_chave`).

**Juízes (workflow do orquestrador, depois):** escolha forçada pareada às cegas, com a ordem sorteada. São 2 juízes de modelos diferentes (proposta R6: um Sonnet e um Haiku), cada um com nota de coerência por lado e empate permitido. Os pares, todos com a mesma amostragem dos dois lados:
1. **J1 (principal):** `calm_leitura_T1` × `calm_oficial_T1`, 64 pares.
2. **J2:** `calm_leitura_T1` × `pythia_leitura_T1`, 64 pares.
3. **J3 (validade da leitura na geração):** `pythia_leitura_T1` × `pythia_T1`, 64 pares.
4. Exploratório: os mesmos pares com p09.

---

## 3. Hipóteses e previsões numéricas (registradas antes)

Notação: R = BPB(CALM+leitura) / BPB(Pythia+leitura) no texto inédito 2026, como razão de somas pareada por documento. C = BPB(Pythia+leitura) / BPB(Pythia-410m completa).

**Previsões do desenhista** (pontuais, com intervalo de 80% subjetivo):

| quantidade | previsão |
|---|---|
| BPB Pythia-410m completa, inédito 2026 | 0,95 [0,85; 1,08] |
| BPB Pythia-160m / Pythia-410m | 1,10 [1,06; 1,15] |
| **C** (controle positivo) | 1,08 [1,03; 1,14] |
| **R** | **1,15 [1,03; 1,35]** |
| BPB piso sem h (cada tokenizer) | 1,9 [1,6; 2,3] |
| F = ganho_CALM / ganho_Pythia | 0,85 [0,65; 1,0] |
| bits por posição, CALM+leitura − Pythia+leitura | maior em k=1, decrescente até k=4 (a leitura compensa no intra-bloco) |
| BrierLM CALM+leitura (WikiText, protocolo) | 9 [7; 12] contra 5,70 oficial |
| J1: CALM+leitura vence CALM oficial | ≥ 0,90 dos não-empates |
| J2: CALM+leitura × Pythia+leitura | 0,35 [0,2; 0,5] para o CALM |
| J3: Pythia+leitura × Pythia T=1 | 0,45 [0,35; 0,55] (paridade aproximada) |

Probabilidades a priori do desenhista para o veredito: **A 0,40, A+B 0,45, B 0,15.** O motivo da inclinação para A: a sonda linear h → z do CALM-M (R² 0,118) ficou perto do oráculo Pythia-410m (0,162; R3). Além disso, o ES é estritamente próprio, então a perda do CALM só cai se h carregar informação sobre o bloco. A margem que sobra para (B) vem da compressão de 4 tokens numa só posição de entrada, que pode empobrecer o h.

---

## 4. Guardas (qualquer falha marcada INVÁLIDO → nenhuma conclusão sobre A/B)

1. **Controle positivo funciona (INVÁLIDO se falhar).** C ≤ 1,25, a curva de validação da Pythia+leitura desce e BPB(Pythia+leitura) < BPB(piso sem h, NeoX) com IC excluindo 0. Para conclusões do tipo **B**, exige-se mais: **C ≤ 1,15** (com C entre 1,15 e 1,25, o resultado vale só para A ou fica inconclusivo). Diagnóstico registrado: bits no k = 1 da Pythia+leitura ≤ 1,05 × os da Pythia-410m no token correspondente.
2. **Curvas de validação descendo (INVÁLIDO se falhar).** Nos dois braços, a perda de validação final fica ≥ 10% abaixo da do primeiro ponto (10% dos passos). A última avaliação fica ≤ mínimo anterior × 1,005, ou seja, não divergiu. A diferença entre os dois braços na inclinação dos últimos 30% fica registrada. Se o CALM ainda estiver caindo muito mais rápido que a Pythia no fim (inclinação relativa > 2×), o veredito B ganha a ressalva "possível subtreino da leitura do CALM".
3. **Paridade de h (INVÁLIDO se falhar).**
   - (a) O h do laço de treino é igual a `calm_t6.brier.estados_ocultos` em 4 documentos × 2048 tokens, com max |Δ| = 0 em fp32 (mesmo caminho) e erro relativo < 1% em bf16.
   - (b) O h do caminho de geração com KV cache é igual ao do forward completo no mesmo prefixo, com erro relativo < 1% em bf16.
   - (c) Pythia: `embed_out(h)` reproduz os logits do `GPTNeoXForCausalLM`, com max |Δ| < 1e-3 em fp32.
   - (d) Alinhamento: um teste unitário confere que o alvo do bloco j é `ids[4(j+1):4(j+2)]` e que o h usado é o de índice j (CALM) ou 4j+3 (Pythia).
4. **Nenhum documento de avaliação no treino (INVÁLIDO se falhar).**
   - Todo documento de avaliação tem data ≥ 2026-01-01.
   - Nenhum hash de texto em comum, nenhum 13-grama de palavras em comum entre treino e inédito (≤ 0,1% dos 13-gramas do inédito; o resto é frase feita) e nenhum entre treino e WikiText teste. É feito pelo `dec_dados` contra todos os documentos de treino usados.
   - A Wikipedia fica fora do treino.
   - O manifesto do inédito é congelado (sha256) antes do primeiro `dec_treino_*`. O sha256 é conferido de novo no `dec_aval`.
5. **Mesmos dados e passos.** Os dois braços registram o mesmo N, o mesmo hash da lista de documentos e o mesmo número de tokens-alvo. Se um braço terminar com N diferente, o resultado fica INVÁLIDO até se completar com `_2`.
6. **Sanidade dos backbones.** O BPB da Pythia-410m no WikiText teste fica em [0,75; 1,05], e o da Pythia-160m > Pythia-410m. A geração `calm_oficial_T1` reproduz o perfil conhecido: ilegível a T=1, com fallback e taxa de "the the" na faixa de E02/R1. Isso confirma que o backbone carregado é o oficial. Os hashes dos pesos dos backbones são iguais antes e depois do treino (estão congelados).
7. **BrierLM.** O BrierLM da cabeça **oficial**, recalculado no mesmo item e nas mesmas posições, fica dentro de 5,70 ± 0,3. Senão o BrierLM da leitura não é comparável.

---

## 5. Critérios de decisão (registrados antes)

Eixo 1, BPB: R com IC de 95% (bootstrap por documento), no texto inédito 2026.
Eixo 2, geração: J1 = fração de vitórias de CALM+leitura sobre CALM oficial (sem empates, média dos 2 juízes, Wilson por prompt).

| | **J1 ≥ 0,80** (a leitura escreve claramente melhor que a cabeça) | **0,65 ≤ J1 < 0,80** | **J1 < 0,65** |
|---|---|---|---|
| **R ≤ 1,10** (IC sup. ≤ 1,15) | **A**: o h sabe quase tanto quanto o da Pythia e a cabeça ES desperdiça | A fraco (BPB diz A; a geração não confirma, possível problema da leitura amostrada) | inconsistente → investigar a amostragem da leitura antes de concluir |
| **1,10 < R < 1,40** | **A+B**: a cabeça é gargalo E o h é mais pobre que o da Pythia. A partilha é dada por F e pela posição de R entre 1,0 e 1,4 | intermediário, sem veredito | **B parcial** |
| **R ≥ 1,40** (IC inf. ≥ 1,30) e C ≤ 1,15 | **B com cabeça também ruim**: h pobre, mas mesmo esse h permite texto melhor do que a cabeça produz | **B** | **B forte**: o h é o limite; trocar a cabeça não salva |

Justificativa dos limiares (des.):
- **1,10** cobre o confundidor de tokenizer. Um bloco de 4 tokens Llama-3 carrega ~10% mais bytes que 4 tokens NeoX, então o CALM prevê mais conteúdo por h. Uma diferença de até ~10% em BPB é compatível com "h igualmente bom".
- **1,40** equivale a cerca de +6 nats por bloco (≈ 17 bytes a ~1 bit/byte). Isso é um terço do déficit de ~20 nats/bloco das amostras do CALM medido na R4/R5. Acima disso, o h sozinho explica uma parte grande do problema.
- **0,80/0,65** segue o pedido (≥ 80%) e põe uma faixa de dúvida acima do acaso, compatível com a concordância observada dos juízes (0,72–0,87).

**Critérios auxiliares (refinam, não mudam a célula):**
- F ≥ 0,9 reforça A, e F ≤ 0,6 reforça B.
- BrierLM(CALM+leitura) ≥ 1,3 × 5,70 com IC fora reforça "a cabeça é gargalo". É o mesmo tokenizer e a mesma métrica, sem confundidor de tokenizer.
- J3 ≥ 0,35 mostra que a leitura amostrada não estraga texto quando o h é bom. Se J3 < 0,35, o J1 e o J2 só valem como direção.

**O que NÃO concluir:**
- Nada sobre o CALM-L/XL (só o M foi testado).
- Nada sobre "o objetivo ES é inadequado em geral". A leitura usa CE, que é outro objetivo e outra família de saída.
- R ≤ 1,10 não prova que o h é "tão bom quanto o da Pythia" em tudo, só para o próximo bloco sob esta leitura.
- Nada sobre o WikiText além de comparabilidade (contaminação dos dois backbones).

---

## 6. Orçamento

| máquina | item | teto |
|---|---|---|
| CPU Linux | `dec_ineditos` (baixar, limpar, congelar 2026; N0) | ~30–60 min de CPU/rede, sem GPU |
| 3050 | `dec_teste3050` (teste rápido: leitura minúscula, 20 passos, CALM-M + Pythia-410m, batch 1) | ≤ 3 min |
| Spark | `dec_dados` (download do Pile + tokenização dupla + filtro de contaminação) | ≤ 25 min (CPU do nó; GPU ociosa) |
| Spark | `dec_smoke` (paridades 3a–3d, 30 passos de cada braço, mede t_passo e memória, fixa N) | ≤ 10 min |
| Spark | `dec_treino_calm_1` (+ `_2` se `incompleto`) | ≤ 2 h no total |
| Spark | `dec_treino_pythia_1` (+ `_2` se `incompleto`) | ≤ 2 h no total |
| Spark | `dec_aval` (BPB inédito + WikiText de todos os modelos; BrierLM da leitura e recálculo do oficial) | ≤ 15 min |
| Spark | `dec_geracao` (7 braços × 64 prompts) | ≤ 15 min |
| Spark | `dec_semh` (pisos sem h, os dois tokenizers, sem backbone) | ≤ 45 min, **opcional**, último da fila |
| Spark | `dec_aval_semh` | ≤ 5 min |
| CPU Linux | `dec_analise` (N0: ICs, tabela de decisão) + juízes (orquestrador) | sem GPU |

Total de Spark: ~4 h 50 obrigatórias (2 h + 2 h + 30 min de avaliação/geração + 35 min de dados/smoke), mais 50 min opcionais. O `$SAIDA` final fica < 1 GB (leituras em bf16 ~0,3 GB, tokens em `$T` ou `$SAIDA/dec_dados/` ~1,3 GB, apagáveis depois da avaliação).
Estimativa de throughput (des., a confirmar no smoke):
- CALM: backbone ~0,1 GFLOP/token + leitura ~0,5 GFLOP/token.
- Pythia: backbone ~0,6 + leitura ~0,3 GFLOP/token.
- Com ~30–40 TFLOP/s efetivos, ~2,2–3 s por passo de 65k tokens, ou seja, ~2200–2500 passos (~145–165 M tokens) em 1 h 50.

---

## 7. Itens de fila e dependências

Formato: `<id>|<cmd>`. O cmd roda em `$P/CALM_T6` e grava em `$SAIDA`. **Só o orquestrador enfileira.** Os comandos exatos ficam no `LEIAME` do implementador. Os scripts previstos são `decisivo/{dados.py, leitura.py, treinar.py, avaliar.py, gerar.py}`, com cópias de `d_comum.py`/`g3_comum.py` (rodada 2) e `seqs_pile` (r4_F) adaptadas.

```
(0) dec_ineditos        [Linux CPU]  → decisivo/dados_ineditos/{manifesto.json, docs.jsonl}; bin/sincronizar.sh
(0') dec_teste3050      [3050]       depende de código pronto
(1) dec_dados           [Spark]      depende de (0) sincronizado (o filtro de 13-gramas usa o inédito)
(2) dec_smoke           [Spark]      depende de (1)        → $SAIDA/dec_smoke.json (N fixado, paridades)
    PORTÃO: paridades 3a–3d ok e N ≥ 760; senão para e avisa
(3) dec_treino_calm_1   [Spark]      depende de (2)        → $SAIDA/dec_treino_calm.json, dec_leitura_calm.pt
(3b) dec_treino_calm_2  [Spark]      só se (3) "incompleto"
(4) dec_treino_pythia_1 [Spark]      depende de (2)        → $SAIDA/dec_treino_pythia.json, dec_leitura_pythia.pt
(4b) dec_treino_pythia_2[Spark]      só se (4) "incompleto"
    ordem recomendada: (4) ANTES de (3). Se o controle positivo falhar (C > 1,25 na validação
    proxy do smoke/final), o orquestrador decide antes de gastar 2 h no CALM.
(5) dec_aval            [Spark]      depende de (3)/(3b) e (4)/(4b) → $SAIDA/dec_aval.json
(6) dec_geracao         [Spark]      depende de (3) e (4)  → $SAIDA/dec_geracao.json (pode rodar antes de (5))
(7) dec_semh            [Spark]      depende de (1); opcional, fim da fila
(8) dec_aval_semh       [Spark]      depende de (7)
(9) dec_analise + juízes [Linux CPU/orquestrador] depende de (5), (6) [e (8)]
```
A prioridade é sobre o backlog `bk_`, como registrado no ESTADO_LACO 11:35.
Se o job 4217 terminar no meio de um treino (08/12 12:05), o checkpoint de 15 min permite retomar no 4258 com o `_2`.

---

## 8. Ameaças à validade e assimetrias conhecidas
- **Tokenizer:** o bloco Llama-3 tem ~10% mais bytes. Isso desfavorece o CALM, e está absorvido no limiar de 1,10. O braço CALM vê ~10% mais bytes no treino, o que favorece o CALM. Os dois efeitos são registrados com os números medidos de bytes/token.
- **Vocabulário da leitura:** são 65,7 M contra 25,8 M de embedding. O corpo é idêntico. Um vocabulário maior aprende mais devagar com os mesmos tokens e desfavorece o CALM. A guarda 2 (inclinação final) sinaliza isso.
- **Pré-treino:** a Pythia viu o shard de treino da leitura (Pile completo); o CALM não viu (shards 02–29). A avaliação em 2026 elimina a memorização na métrica, mas o h da Pythia no treino pode ser "mais fácil". O efeito provável favorece o controle e é registrado.
- **Escala e dados dos backbones:** CALM-M (~370 M, ~230 B tokens do Pile sem copyright) × Pythia-410m (300 B tokens do Pile). Isso é parecido, mas não igual; a Pythia-160m dá a régua de "quanto vale ~2,5× de parâmetros".
- **Camada da Pythia:** a última camada pode ser pior que uma intermediária para prever 4 tokens. Isso desfavorece o controle; se C passar, ok.
- **A leitura amostrada na geração** pode acumular erro de exposição diferente da cabeça. O J3 mede isso no controle.
- **O BPB não captura coerência de longo alcance**; por isso existe o eixo do juiz.

---

## Adendo 1 (07/12/2026 ~11:40, implementador principal, ANTES de qualquer código de treino/avaliação)

Mudanças de execução (nenhuma muda hipótese, métrica, critério ou previsão):
1. **Checkpoints e tokens fora de `$T`.** Na Spark, `$T` é apagado no fim do job (servidor_flex.sbatch), então não sobrevive à passagem 4217 → 4258 que o §2.3/§7 prevê. Checkpoints completos vão para `$SAIDA/dec_ckpt/` (persistente, apagável depois do `dec_aval`); tokens do `dec_dados` vão para `$SAIDA/dec_dados/` (~1,4 GB, uint32). O final pequeno continua em `$SAIDA/dec_leitura_{calm,pythia}.pt`.
2. **Filtro de contaminação concreto (guarda 4).** Documentos do Pile que compartilham ≥ 2 13-gramas de palavras distintos com o inédito OU com o WikiText-103 teste, ou com hash de texto igual, são REMOVIDOS antes do empacotamento (1 13-grama isolado é tolerado como frase feita). O resíduo (fração dos 13-gramas do inédito presentes no treino) é registrado e precisa ficar ≤ 0,1%.
3. **Validação limitada.** Os 300 documentos de validação são truncados em 12 000 caracteres (como no r4_F) e a validação usa no máximo 512 sequências por braço. Motivo: um único livro (PG-19) dominaria a validação e o custo de 11 avaliações.
4. **Documentos de treino truncados em 100 000 caracteres** (mesma regra nos dois braços), pelo mesmo motivo (livros inteiros dominariam o fluxo).
5. **Corte do prompt na geração (§2.6).** "Cortados à esquerda até múltiplo de 4" = mantém o token inicial (BOS no Llama, EOT na Pythia) e remove os r = len mod 4 primeiros tokens de TEXTO logo depois dele; assim o prompt termina exatamente onde o texto termina. Pythia AR comum usa os MESMOS ids de prompt da Pythia+leitura.
6. **Reserva dos 64 prompts.** Se o JSONL do inédito trouxer um campo `uso` ("geracao"/"bpb"), ele manda; senão, 16 por fonte sorteados com `random.Random(0)` sobre os ids ordenados (fonte com < 16 documentos: completa com as outras fontes, em ordem).
7. **Testes rápidos no Linux em CPU** (a 3050 estava ocupada às 11:35, 3,3/4 GB e 100%); o `dec_teste3050` fica como linha opcional.
8. **Piso sem h:** o `h` constante é um vetor aprendido de dimensão 1024 que passa pela MESMA LayerNorm+projeção (mesma contagem de parâmetros). Regra de N do piso: N igual ao dos braços se `N × t_passo_semh ≤ 22 min`; senão N/4 com `"piso_aproximado": true` (t_passo_semh medido no `dec_smoke`).

---

## Adendo 2 (07/12/2026, revisor de justiça, ANTES de qualquer execução na GPU; nenhum limiar numérico foi mudado)

1. **Paridade de receita: confirmada no código.** Os dois braços usam o mesmo `treinar.py`, com os mesmos argumentos, a mesma semente, o mesmo lr, aquecimento e cosseno, o mesmo lote e microlote, o mesmo N do `dec_smoke` e a mesma arquitetura (só o vocabulário muda).
   - Ressalva de leitura: "mesmos documentos" quer dizer o mesmo fluxo. Em N passos, o braço Pythia consome um prefixo ~7% menor desse fluxo, porque gera mais tokens por documento.
   - O `hash_lista_docs_treino` é do fluxo inteiro (80 000 sequências), então a guarda 5 ("mesmo hash") passa automaticamente e não prova consumo igual. O consumo real fica em `bytes_alvo_vistos`. Isso não muda nada; é só como ler a guarda.
2. **BPB entre tokenizers: justo.** No teste, os trechos pontuados diferem ≤ 4 bytes em ~5000 (< 0,1%).
   - Correção de raciocínio no §5. O BPB já normaliza por byte, então "o bloco Llama carrega 10% mais bytes" NÃO gera mecanicamente +10% de BPB. O limiar 1,10 fica, mas a justificativa passa a ser: margem para as assimetrias da leitura (vocabulário 2,5× maior com o mesmo número de tokens de treino, o que deixa os embeddings raros subtreinados; qualidade do tokenizer; a Pythia ter visto o shard).
   - Aritmética do 1,40. Com BPB(Pythia+leitura) ≈ 1,03 e ~16 bytes por bloco Llama, +40% dá ≈ +6,6 bits ≈ **+4,6 nats/bloco**, não 6 nats. Isso é ~1/4 dos ~20 nats. Mas os 20 nats eram plausibilidade de amostras sob um pontuador externo, não verossimilhança do texto verdadeiro, então a comparação vale só como ordem de grandeza.
3. **Regra de decisão sem buracos** (completa o §5):
   - **Linha 1:** R ≤ 1,10 E IC sup ≤ 1,15.
   - **Linha 3:** R ≥ 1,40 E IC inf ≥ 1,30 E C ≤ 1,15.
   - **Linha 2:** qualquer outro caso, inclusive R ≤ 1,10 com IC sup > 1,15, R ≥ 1,40 com IC inf < 1,30, e R ≥ 1,40 com 1,15 < C ≤ 1,25. O motivo vai anotado.
   - **Coluna:** pelo valor pontual de J1, a média simples das frações de vitória (sem empates) dos 2 juízes.
     - Se o IC de Wilson (64 prompts) cruzar o limiar da coluna, a célula leva "(fronteira)".
     - Se os juízes caírem em colunas não vizinhas (um ≥ 0,80 e o outro < 0,65), o eixo 2 fica "inconclusivo" e vale só o eixo 1.
     - J3 < 0,35 → eixo 2 "inconclusivo" (já era "só direção").
   - **Sensibilidade à fonte:** a linha é recalculada com `R_sem_wikipedia_2026` (`dec_aval` → `resumo` / `sensibilidade_fonte`). Se a linha mudar, o veredito sai "frágil" e prevalece o R sem Wikipedia, que tem menos risco de split ou tradução de artigo antigo (ex.: "Wendat people", biografias dos séc. XVII–XIX).
   - **Nota:** J1 ≥ 0,80 é quase garantido (Pythia T=1 vence XL 59/60, R3/R4). Na prática, A × A+B × B sai do eixo de BPB. Não apresentar o J1 como evidência independente forte.
4. **"Treino curto" × "h pobre".** 164 M tokens são ~10% do ótimo de Chinchilla para 47–87 M parâmetros, então as curvas ainda vão descer. Além disso, o cosseno até 3e-5 achata o fim por cronograma, de modo que a inclinação dos últimos 30% (guarda 2) mede o cronograma, não a saturação.
   - **Critério novo:** `R_val(t)` nos mesmos 300 documentos de validação. `analise_curvas.py` roda na CPU do Linux e lê os 2 JSONs de treino.
   - R é **estável** se |R_val(100%)/R_val(50%) − 1| ≤ 0,02 e |R_val(100%)/R_val(80%) − 1| ≤ 0,01.
   - Se R não for estável e estiver caindo, todo veredito com componente B leva "B = limite superior (possível subtreino da leitura do CALM)". Uma célula da linha 3 é rebaixada para a linha 2 com essa anotação.
5. **Pisos sem h obrigatórios perto dos limiares.** Se R ∈ [1,05; 1,20] ou [1,30; 1,50], enfileirar `dec_semh_*` e `dec_aval_semh` antes de concluir. O F, calculado dentro de cada tokenizer, absorve parte do custo do vocabulário maior, que também pesa no piso Llama. Com `piso_aproximado` (N/4), F é só auxiliar.
6. **Portão do controle positivo antes do braço CALM.** Não há Pythia-410m completa na validação do Pile, e ela viu esse shard, o que enviesaria C para cima. Nova linha `dec_aval_pythia` (`avaliar.py` só com `--leitura-pythia --sem-brier`, ~5 min, testada na CPU) dá o C real no inédito antes de gastar 2 h no CALM:
   - C > 1,25 → parar e decidir;
   - 1,15 < C ≤ 1,25 → seguir sabendo que B fica inconclusivo.
7. **Vazamento.**
   - O inédito está ok: datas entre 2026-01-03 e 2026-12-07, 0 13-gramas em comum com o WikiText-103 inteiro, filtro de hash e 13-gramas contra o treino no `dec_dados`, validação fora do treino.
   - Risco residual: artigos da Wikipedia criados em 2026 que sejam split ou tradução de texto antigo visto pelos dois backbones. Por isso a sensibilidade do item 3.
   - Fato antigo com redação nova nas outras fontes é aceitável (já registrado pelo `dec_ineditos`).
8. **Assimetria a acrescentar ao §8.** O h da Pythia na posição 4j+3 foi treinado para prever só x1; o do CALM, para o bloco todo. Isso desfavorece o controle em k = 2..4 e entra em C, e é por isso que B exige C ≤ 1,15.
9. **Proposta não aplicada (custo médio):** bits por faixa de frequência do token no treino da leitura (contagens a partir de `dec_dados`). Mediria diretamente quanto do R vem de embeddings raros subtreinados no vocabulário de 128k.

## Adendo 3 (07/12/2026 ~14:00, orquestrador) — backbone da Pythia em fp32
- **Motivo.** dec_smoke (v1) fechou o portão: paridade da Pythia em bf16 deu relerr 0,19 (fp32 = 0,0 exato). As dimensões de grande magnitude do estado oculto da Pythia não suportam bf16; o CALM passou (bf16 0,5%).
- **Mudança.** O backbone da Pythia (BasePythia.h/iniciar/avancar) roda sempre em fp32, sem autocast, no treino, validação, avaliação e geração; a Pythia AR de referência (avaliar.nats_ar, gerar.gerar_ar) também em fp32. A leitura continua com autocast bf16 nos dois braços. O CALM fica como está.
- **Portão.** Pythia: exige só a paridade fp32 (3a max_abs ≤ 1e-5; 3b relerr < 1e-3); bf16 fica registrado como informativo. CALM: inalterado (fp32 e bf16 < 5%).
- **N.** O smoke v2 mede t_passo com a Pythia já em fp32; N = min(2500, ⌊6600/max(t_calm, t_pythia)⌋) e o MESMO N nos dois braços (regra inalterada).
- **Justiça.** A mudança favorece o controle (h da Pythia sem ruído numérico); não toca o braço CALM. Itens da fila: dec_*_v2 (dec_dados reaproveitado).

## Adendo 4 (07/12/2026 ~16:50, implementador v3, ANTES de rodar a v3) — leitura ancorada no vocabulário do backbone

- **Motivo.** O controle positivo da v2 falhou. No inédito 2026, `dec_aval_pythia.json` deu BPB 1,653 para a Pythia+leitura contra 0,828 da Pythia-410m completa (C = 2,00 [1,97; 2,03]). A guarda C ≤ 1,25 falhou.
  - Mesmo no k = 1 a leitura gasta 6,97 bits contra 3,93 da Pythia. Nesse token a Pythia completa é exatamente `embed_out(h)`, então a leitura não chegou nem a reproduzir o unembedding.
  - Diagnóstico: os embeddings atados começaram aleatórios (50 304 × 512) e 66 M tokens-alvo (N = 1013) não bastaram. A validação do treino ficou quase plana no fim (1,824 → 1,811 → 1,802 de BPB nos últimos 20%).
  - Como o controle não passou, a v2 não mede h; mede o aprendizado do vocabulário do zero. Os itens `_v2` que ainda rodam (CALM v2, geração, aval) ficam **exploratórios**.
- **Mudança (única).** A leitura passa a usar a matriz de vocabulário do **próprio backbone, congelada** (`leitura_v3.py`):
  - **Saída:** logits = s_out · (W_up · h_leitura) · E_outᵀ, com W_up: Linear(512 → 1024, sem bias) treinável.
  - **Entrada** dos tokens já vistos no bloco: e(x) = s_in · W_down · E_in[x], com W_down: Linear(1024 → 512, sem bias) treinável.
  - **Pythia:** E_out = `embed_out.weight` (o unembedding, 50 304 × 1024) e E_in = `gpt_neox.embed_in.weight`.
  - **CALM-M:** E_out = E_in = `transformer.embed_tokens.weight` (128 257 × 1024). O CALM não tem unembedding de tokens.
  - **E fica congelada nos dois braços** (mesma regra). Ela não é parâmetro nem buffer, não entra no otimizador nem no .pt e é emprestada do backbone na carga, com a escala conferida. O hash da guarda "backbone inalterado" passa a incluir as E usadas, já que o `embed_out` da Pythia não está em `gpt_neox`.
  - **Escalas fixas.** s_M = 1/√(média_v ‖M[v]‖²) é um escalar fixo calculado de cada matriz. Pythia: s_in 1,262, s_out 1,260. CALM: 0,927. O escalar só iguala a escala inicial à da v2, medida no teste:
    - desvio dos logits na init: Pythia 0,446 e CALM 0,454, contra 0,452 na v2;
    - desvio da entrada: 0,020, contra 0,020 na v2;
    - perda inicial ≈ ln V.
    A forma de E não muda.
  - **Todo o resto é idêntico à v2:** prefixo LN + Linear(1024 → 4 × 512), 6 camadas pre-LN d = 512, posicional, ln_f, N = 1013 (o do `dec_smoke_v2`), dados `$SAIDA/dec_dados`, lote 32 × 2048, microlote 8, lr 3e-4 com aquecimento de 5% e cosseno até 3e-5, AdamW, semente 0 e timebox de 117 min com `_2`.
  - Com a semente 0, o corpo recebe **a mesma inicialização da v2**: os 79 tensores comuns são iguais bit a bit, testado em `_saida_teste/v3/teste_unit_v3.py`.
  - Parâmetros treináveis: 22,07 M nos **dois** braços (21,02 M do corpo + 1,05 M de W_up/W_down). A assimetria de vocabulário treinável do §8 (65,7 M × 25,8 M) desaparece.
- **Por que W_up 512 → 1024, e não leitura com d = 1024 (escolha do implementador).**
  1. Mantém "mesma arquitetura no resto". Com d = 1024 o corpo passaria de 21 M para ~84 M e a mudança deixaria de ser única.
  2. Não cabe no tempo. Na v2, o passo do CALM levou 5,1 s e o da Pythia 6,6 s, este com 6991 s para 1013 passos, perto do timebox. Na v3, os logits já dobram de custo (dimensão 1024 contra 512, pesado no vocabulário de 128k). Estimativa: ~8 s/passo, ou seja, ~2,2 h por braço com `_2`. Com d = 1024 seriam ~13–14 s/passo (~3,8 h por braço), cerca de 7,7 h de Spark no total, contra ~4,6 h.
  - **Risco registrado:** W_up tem posto 512. Teste N0 (`_saida_teste/v3/diag_posto512.json`, Pythia-410m, 20 k tokens do inédito, PCA ajustada em outra metade): projetar h nos 512 primeiros componentes leva o k = 1 de 3,92 para 4,44 bits (+0,52). Com 768 componentes vai a 4,08; com 256, a 5,35.
  - A PCA é o melhor posto 512 em L2, não em CE. Um W_up treinado por CE deve perder menos, mas o gargalo sozinho pode consumir a margem de 0,5 bit.
  - Se o k = 1 falhar por ≲ 0,6 bit com C perto de 1,25, o candidato a explicação é esse gargalo. A correção (v4) seria d_saída = 1024, mas não se troca o critério da v3 por isso.
- **Previsão registrada (do pedido, antes de rodar).**
  - No 1º token do bloco (k = 1, inédito 2026), a Pythia+leitura fica a **≤ 0,5 bit** da Pythia-410m completa (3,93 bits), ou seja, ≤ 4,43 bits.
  - **C ≤ 1,25.**
  - Estimativa do implementador (des., subjetiva, 80%): k = 1 ≈ 4,4 [4,1; 4,9] bits; k = 2..4 ≈ 5,3 [4,6; 6,5] bits; **C ≈ 1,3 [1,12; 1,6]**. A previsão do pedido fica perto da fronteira; registro que não sei se ela passa.
- **Critério inalterado.** As guardas do §4 e as células do §5 e do Adendo 2 continuam valendo, agora sobre `dec_aval_pythia_v3.json` / `dec_aval_v3.json`.
  - **Se C > 1,25 de novo, o experimento é declarado INCONCLUSIVO** e só o R (v3) é relatado, como **exploratório**. Nenhuma conclusão A/B sai dele.
  - Com 1,15 < C ≤ 1,25 vale o Adendo 2: B fica inconclusivo.
  - O braço CALM v3 roda mesmo com C > 1,25, para dar o R exploratório, salvo decisão contrária do orquestrador.
- **Itens.** `dec_treino_pythia_{1,2}_v3` → `dec_aval_pythia_v3` (portão: C e k = 1) → `dec_treino_calm_{1,2}_v3` → `dec_geracao_v3` → `dec_aval_v3`.
  - Saídas com sufixo `_v3` e checkpoints em `$SAIDA/dec_ckpt_v3/` (`dec_{base}_v3.pt`), sem tocar nas saídas nem nos checkpoints `_v2`.
  - Pisos sem h não fazem parte da v3.
  - **`$SAIDA/dec_dados/` não pode ser apagado antes do fim da v3.**

## Adendo 5 (07/12/2026 ~21:00, implementador v4, ANTES de rodar a v4) — sondas lineares por posição

- **Motivo.** O controle positivo foi reprovado duas vezes: v2 C = 2,00 [1,97; 2,03]; v3 C = 1,84 (Pythia+leitura BPB 1,525 contra 0,828). Na v3, mesmo com o vocabulário congelado, a leitura AR (transformer 6×512) gastou 6,01 bits no 1º token do bloco no inédito. A Pythia completa gasta 3,93, e nesse token ela é exatamente `embed_out(h)`. Pelo Adendo 4, a v2/v3 é **inconclusiva**. A leitura AR não reproduz nem o unembedding em ~1000 passos, então ela mede a capacidade de aprender da leitura, não o conteúdo de h. A v4 troca a leitura por um leitor **linear**: o controle positivo vale por construção e o problema de otimização é convexo.
- **Desenho (único item novo; dados, h e avaliação vêm da v2/v3).**
  - Para cada posição k = 1..4 do bloco seguinte: `logits_k = s · E (A_k h + b_k)`.
    - h é o MESMO estado da v2/v3. No CALM-M, `estados_ocultos`: h_j prevê o bloco j+1. Na Pythia-410m em fp32, o `last_hidden_state` depois da `final_layer_norm` na posição 4j+3.
    - E é a matriz de vocabulário **congelada** do próprio modelo: na Pythia, `embed_out.weight` (50 304 × 1024, sem bias); no CALM, `transformer.embed_tokens.weight` (128 257 × 1024). Ela é emprestada do backbone e fica fora do otimizador e do .pt.
    - A_k ∈ R^{1024×1024} e b_k ∈ R^{1024} são treináveis: 4 × 1 049 600 = 4,2 M parâmetros por braço.
  - **Inicialização igual em todos os braços e posições:** A_k = I e b_k = 0.
  - **s fixo = 1,0 nos dois braços**, a mesma regra. A regra de escala da v3 (s = 1/√média‖E_v‖²) daria s = 1,26 na Pythia e quebraria a identidade pedida. No CALM ela dava 0,927 ≈ 1. Como A_k é livre, qualquer escala é absorvida por A_k; s só afeta a velocidade.
  - Com s = 1, A_1 = I e b_1 = 0, a sonda k = 1 da Pythia **é** a previsão de próximo token da Pythia. O teste N0 (`_saida_teste/v4/diag_init.json`, 2 sequências de validação reais, CPU fp32) deu max |Δ nats| = **0,0** e bits 4,111 = 4,111.
  - No CALM a identidade não tem significado, porque h não está no espaço de `embed_tokens`. Na init, os bits por k ficam em 17,1–17,2 ≈ log2 V (uniforme). O melhor s escalar na init dá 16,9, ou seja, a escala não ajuda.
  - **Cada k é uma sonda independente**, com parâmetros disjuntos e perda = soma das 4 CE, sem clip global. Por isso o problema é **convexo** em (A_k, b_k): os logits são lineares nos parâmetros e entram na CE. A init só muda a velocidade de chegada ao ótimo linear, não o ótimo.
- **Treino (`treinar_v4.py`, receita idêntica nos dois braços).**
  - Mesmo fluxo do Pile da v2/v3: `$SAIDA/dec_dados`, a sequência s·lote em diante, mesma ordem, seq 2048. O backbone fica congelado e h é calculado on the fly (CALM com autocast bf16 como na v2/v3; Pythia em fp32).
  - A·h + b é calculado sempre em fp32. O produto com E usa bf16 no treino e fp32 na validação e na avaliação.
  - AdamW com **lr de pico 3e-3**, wd 0, β (0,9; 0,999), sem clip, aquecimento linear de 2% e cosseno até 1e-4.
  - **Pré-condicionamento diagonal.** Os parâmetros otimizados são W_k e c_k, com A_k = W_k·diag(1/σ) e b_k = c_k − A_k μ. μ e σ são a média e o desvio por coordenada de h nas 32 primeiras sequências de TREINO do braço, a mesma regra nos dois braços.
    - É só uma reparametrização: a função continua A_k h + b_k, a classe de funções e a convexidade não mudam, e o .pt guarda A e b efetivos.
    - A init W = diag(σ), c = μ dá A = I e b = 0 **exatamente**, porque σ/σ = 1 e I·μ = μ são exatos. O teste na CPU confirma a identidade com max |Δ| = 0,0.
    - Motivo: o h da Pythia tem coordenadas com σ até 17 e |μ| até 20, contra mediana 2,5. Com o AdamW sem pré-condicionamento, essas colunas dominam e o k = 1 piora 0,6 bit em 20 passos.
  - **Diagnóstico N0 da lr (CPU, h em RAM, 8128 blocos reais do Pile, passos de 512 blocos; `_saida_teste/v4/diag_lr*.log`).** Bits de validação por k no passo 40:
    - Pythia sem pré-condicionamento, 1e-3: [4,73; 11,08; 12,41; 13,06].
    - Pythia pré-condicionada: 3e-4 → [4,27; 12,42; 14,22; 14,89]; 1e-3 → [4,40; 11,39; 12,98; 13,57]; 3e-3 → [4,73; 11,09; 12,37; 13,15].
    - CALM pré-condicionado: 1e-3 → k = 1 11,56; 3e-3 → [10,00; 13,34; 14,92; 15,85].
    - A convergência é lenta e limitada pela lr nas posições que começam longe do ótimo (todas no CALM; k ≥ 2 na Pythia). Por isso fica 3e-3, igual nos dois braços. O lote real é 8× maior que o do diagnóstico, o que reduz o ruído.
    - O k = 1 da Pythia pode piorar com o treino, mas o melhor ponto de validação por k preserva o passo 0.
  - **N = 700 passos, lote = 8 sequências** (4088 blocos por passo, 2,86 M blocos e 11,4 M tokens-alvo no total), iguais nos dois braços.
- **Dimensionamento (medido na v2/v3, Spark).**
  - Pythia: o backbone em fp32 custa ~4,5 s por 32 sequências. O passo da leitura v2 sem backbone (semh) levou 2,03 s e o passo completo 6,5 s; logo ~1,1 s por 8 sequências. A sonda, com logits de 1024 × 50 304, custa ≲ 0,4 s.
  - CALM: o passo v3 com logits 1024 × 128 257 levou 5,4 s por 32 sequências, ~1,35 s por 8. A sonda tem o mesmo produto de logits e não tem o corpo de 21 M.
  - Estimativa: ≤ 1,5 s por passo → ~17 min de treino. Somam-se 11 validações em fp32 de 64 sequências (~2 min), a carga (~1 min) e os hashes. O total fica **≤ ~21 min por braço**.
  - O timebox interno é de 24 min. Se ele estourar, o item salva o checkpoint em `$SAIDA/dec_ckpt_v4/` e sai com `"incompleto"`. Rodar a MESMA linha retoma até o mesmo N.
- **Validação e escolha do ponto.**
  - Bits por k em fp32 nas 64 primeiras sequências de `val_{base}` (Pile, fora do treino), no passo 0 e a cada 10%.
  - Para **cada k** guarda-se o melhor ponto de validação. Isso é legítimo porque as sondas são independentes, e a mesma regra vale nos dois braços.
  - A avaliação principal usa esse estado "melhor"; o "final" fica salvo no .pt.
  - O .pt pequeno (~34 MB) vai para `$SAIDA/dec_sonda_{base}_v4.pt`.
- **Avaliação (`avaliar_v4.py`).**
  - Inédito 2026 (conjunto 'bpb') e WikiText-103 teste, com **o mesmo trecho e a mesma contagem de bytes da v3**. As funções `dividir_trecho`, `ids_segmento`, `encolher_para_caber` e `nats_ar` são importadas de `avaliar_v3.py` sem alteração.
  - Modelos pontuados: `calm_sonda`, `pythia_sonda`, `pythia_sonda_passo0` (identidade, verificação no pipeline) e `pythia410m` (AR completa).
  - Medidas: bits por token em cada k, com IC por documento; bits por byte de cada k; BPB do bloco, ou seja, os bits das 4 posições sobre os bytes do trecho.
  - **Controle positivo:** sonda k = 1 da Pythia ≤ Pythia completa no 1º token + 0,05 bit. Ele passa por construção, porque o passo 0 já empata e a regra do melhor ponto de validação impede piorar no Pile. No inédito, piorar exigiria que o ajuste no Pile generalizasse mal. Se reprovar → **INVÁLIDO**.
- **Observação essencial.** A sonda em k ≥ 2 **não vê os tokens intermediários** x_1..x_{k−1}: ela prevê o k-ésimo token só a partir de h. A Pythia completa vê esses tokens. Por isso **não se compara k ≥ 2 com a Pythia completa**; a comparação em k ≥ 2 é sempre sonda contra sonda, com o mesmo leitor e o mesmo conjunto de informação, que é tudo até o fim do bloco j. Também não se compara o BPB do bloco das sondas com o BPB da Pythia completa.
- **CRITÉRIO DE DECISÃO (registrado antes).**
  - Para cada k, Δ_k = bits_k(CALM) − bits_k(Pythia), em bits por token, no inédito 2026, com IC 95% por bootstrap pareado por documento (5000 reamostras).
  - **"A"** (o h do CALM é tão legível quanto o da Pythia): Δ_k ≤ +0,3 bit em k = 1..4.
  - **"B"** (o h do CALM é mais pobre): Δ_k ≥ +1,0 bit em pelo menos 2 posições.
  - **Intermediário:** qualquer outro caso.
  - A classificação usa o valor pontual. Se algum IC cruzar o limiar que decide, a célula leva "(fronteira)".
  - Controle reprovado → INVÁLIDO, sem veredito.
  - Sensibilidade: o veredito é recalculado no WikiText e no inédito sem `wikipedia_2026`. Se mudar, ele sai "frágil".
- **Ressalvas registradas (não mudam o critério).**
  1. **Tokenizer.** Um token Llama-3 carrega ~10% mais bytes que um token NeoX, então, a qualidade igual, bits por token do CALM tendem a ser maiores. Com 4–8 bits por token, isso pode valer +0,4–0,8 bit, o que é comparável ao limiar de 0,3. Por isso o `dec_aval_v4` registra também Δ em bits por byte de cada posição e um Δ'_k reescalado para os bytes por token da Pythia, com o veredito auxiliar correspondente. Se o veredito principal e o auxiliar divergirem, o relatório diz isso.
  2. **Ponto de partida.** A Pythia em k = 1 já começa no ótimo (identidade), enquanto o CALM começa do uniforme. Em k ≥ 2 os dois começam longe. O problema é convexo, mas 700 passos podem não bastar para o CALM; o diagnóstico N0 mostra convergência lenta. A **guarda de convergência** é a queda de bits entre o ponto de 70% e o final, por k, em `dec_sonda_*_v4.json`. Se em alguma posição do CALM a queda for > 0,10 bit, todo veredito B ou intermediário leva "Δ = limite superior (possível subtreino da sonda do CALM)". O orquestrador pode então rodar mais passos nos dois braços com a mesma receita.
  3. Na Pythia, o h de 4j+3 foi treinado para prever só x_1; o do CALM, o bloco todo. Isso favorece o CALM em k ≥ 2 e é exatamente o que se quer medir: quanto do bloco está **linearmente** legível em h.
  4. Uma sonda linear mede a informação **linearmente** acessível em h no espaço de E. Isso é um limite inferior do que h contém.
- **Previsão do implementador** (subjetiva, intervalo de 80%, inédito 2026).
  - Pythia sonda: k = 1 ≈ 3,90 [3,85; 3,95] (controle passa); k = 2 ≈ 7,3 [6,6; 8,0]; k = 3 ≈ 8,0 [7,3; 8,8]; k = 4 ≈ 8,4 [7,6; 9,2].
  - CALM sonda: k = 1 ≈ 5,0 [4,4; 5,8]; k = 2 ≈ 6,7 [6,0; 7,6]; k = 3 ≈ 7,4 [6,6; 8,3]; k = 4 ≈ 7,9 [7,0; 8,8].
  - Logo, Δ_1 ≈ +1,1 [+0,5; +1,9] e Δ_2..4 ≈ −0,6 a −0,5 [−1,3; +0,3].
  - Base da previsão: na v3, com a mesma leitura e o mesmo passo (405), o CALM já lia melhor que a Pythia em k ≥ 2 (validação: CALM [5,15; 5,98; 6,43; 6,82] contra Pythia [5,59; 7,43; 7,69; 7,81]). Além disso, só a Pythia tem um unembedding treinado para k = 1.
  - **Veredito previsto: intermediário** (p ≈ 0,55; A 0,25; B 0,20). A leitura do resultado seria esta: o h do CALM perde no próximo token imediato, mas carrega mais do resto do bloco que o h de próximo token da Pythia.
- **Itens** (sufixo `_v4`; nada das saídas nem dos checkpoints v2/v3 é tocado):
  - `dec_sonda_pythia_v4` → `dec_sonda_pythia_v4.{json,pt}`
  - `dec_sonda_calm_v4` → `dec_sonda_calm_v4.{json,pt}`
  - `dec_aval_v4` → `dec_aval_v4.json`
  - Os checkpoints de retomada vão para `$SAIDA/dec_ckpt_v4/`.
  - `$SAIDA/dec_dados/` precisa continuar existindo até o fim da v4.

- **Nota do revisor v4 (07/12, antes de qualquer execução da v4; critério e limiares INALTERADOS).** O `dec_aval_v4` passa a escrever no campo `decisao` os rótulos que o Adendo 5 já define: `fragil` (o veredito muda no WikiText ou no inédito sem `wikipedia_2026`), `veredito_auxiliar_normalizado` e `auxiliar_diverge`, e a guarda de convergência dos dois braços, lida de `dec_sonda_{calm,pythia}_v4.json`. Com ela vêm `ressalva_limite_superior`, quando alguma posição do CALM cai mais de 0,10 bit nos últimos 30% e o veredito é B ou intermediário, e a guarda simétrica `ressalva_pythia_subtreino`, quando a sonda da Pythia cai mais de 0,10 bit em k=2..4 e o veredito é A ou intermediário. Nesse caso Δ_{k≥2} pode estar subestimado, o que favorece o CALM. Esses rótulos só qualificam o resultado e não mudam a classificação.

## Adendo 6 (07/12/2026 ~22:10, implementador v4b, ANTES de rodar a v4b) — melhor camada de cada modelo e linha de base de embeddings

*Complemento aprovado pelo Gustavo às 20:50 (ESTADO_LACO). Não muda nada da v4: a v4 roda como registrada no Adendo 5, e o veredito dela continua sendo relatado. A v4b acrescenta camadas, uma linha de base e um segundo veredito.*

- **Motivação (literatura de probing).**
  - **Melhor camada de cada modelo.** Nas comparações entre modelos, a prática é usar a melhor camada de cada um, e não a última por simetria. Referências: Tuned Lens (Belrose et al., 2023, arXiv 2303.08112), Future Lens (Pal et al., CoNLL 2023, arXiv 2311.04897), Hewitt & Liang (EMNLP 2019, *control tasks*).
    - A última camada da Pythia é especializada no próximo token.
    - O Future Lens mostra que a informação sobre tokens mais à frente (N+2, N+3…) fica melhor legível em camadas **intermediárias** do GPT-J.
    - O h final do CALM foi treinado para o bloco inteiro.
    - Conclusão: comparar só a última camada (v4) favorece o CALM em k ≥ 2. Isso é coerente com a v3 exploratória, em que a Pythia ganhou no k = 1 e o CALM em k = 2..3. O Adendo 2, item 8, e o §8 do PLANO já registravam esse viés.
  - **Linha de base.** Hewitt et al. (EMNLP 2021, *conditional probing*, arXiv 2109.09234) e Xu et al. (ICLR 2020, *V-information*) recomendam medir quanto a representação acrescenta além de uma linha de base óbvia (*usable information*), e não só a perda absoluta da sonda.
- **Desenho (`sonda_v4b.py`, `treinar_v4b.py`, `avaliar_v4b.py`; a sonda é `sonda_v4.Sonda`, sem alteração).**
  - **Camadas.** CALM-M: o backbone `LlamaModel` tem **16 camadas** (`num_hidden_layers` = 16, conferido no config). Usa c4, c8 e c12. Pythia-410m: **24 camadas**, usa c6, c12 e c18 (25/50/75%). "cN" é a saída do N-ésimo bloco, `hidden_states[N]` do HF.
    - **Norma antes da sonda:** a norma final do próprio modelo. No CALM, `transformer.norm` (RMSNorm); na Pythia, `gpt_neox.final_layer_norm` (LayerNorm). É a escolha da Tuned Lens e do logit lens: o espaço de saída fica o mesmo da última camada, e assim a init A = I tem o mesmo significado.
    - A última camada (c16 / c24) **é a v4**. Os números dela vêm de `dec_aval_v4.json` / `dec_sonda_*_v4.json`, com conferência segmento a segmento de doc e bytes. Se só houver o .pt da v4, o `dec_aval_v4b` pontua a sonda v4 pelo mesmo caminho.
    - O `treinar_v4b` confere a paridade: a última camada pelo caminho novo (`output_hidden_states`) é igual ao h da v4 (`comum.Base*.h`).
    - **Mesma posição da v4:** índice de bloco j no CALM e 4j+3 na Pythia. As 3 camadas saem de **um único forward** por lote, e as 3 × 4 sondas são treinadas juntas, com parâmetros disjuntos. Um só AdamW sem clip e com wd 0 é elemento a elemento, o que equivale a otimizadores separados.
  - **Linha de base (conditional probing).**
    - Entrada: a média dos embeddings de ENTRADA do próprio modelo nos últimos 4 tokens (`emb4`) e nos últimos 8 (`emb8`) até o fim do bloco j, ou seja, os tokens max(0, 4j+4−W)..4j+3. No CALM a matriz é `transformer.embed_tokens`; na Pythia, `gpt_neox.embed_in`. Não passa pelo transformer e não leva norma.
    - Saída: a MESMA sonda e a mesma E de saída da v4 (CALM: `embed_tokens`; Pythia: `embed_out`), com a mesma receita.
    - O que mede: o que é recuperável só da estatística local do bloco.
  - **Receita idêntica à v4 nas duas famílias e nos dois modelos:**
    - logits_k = E(A_k f + b_k), init A = I e b = 0, s = 1;
    - pré-condicionamento diagonal com μ e σ **por fonte**, nas 32 primeiras sequências de treino;
    - N = 700, lote 8, lr 3e-3 → 1e-4 com cosseno e 2% de aquecimento, AdamW β (0,9; 0,999), wd 0;
    - mesmo fluxo do Pile (`$SAIDA/dec_dados`);
    - validação fp32 nas mesmas 64 sequências de `val_{base}`, no passo 0 e a cada 10%;
    - melhor ponto de validação por (fonte, k).
  - **Avaliação.** Mesmos trechos e bytes da v3/v4: inédito 2026 'bpb' e WikiText-103 teste, com as mesmas funções de `avaliar_v3`/`avaliar_v4`. Mede bits_k por camada e por modelo, com IC por documento.
  - **Melhor camada por modelo e por k.** Entre {25, 50, 75, 100%}, é a de menor bits de **validação no Pile**, nunca a do teste. O "oráculo" escolhido no teste é gravado só como descrição.
- **CRITÉRIO (registrado antes).**
  - O veredito A/B da v4 é **refeito com a melhor camada de cada modelo**: Δ_k = bits_k(CALM, melhor_k) − bits_k(Pythia, melhor_k), no inédito 2026, com IC 95% por bootstrap pareado por documento (5000 reamostras).
  - **Os limiares são os mesmos:** A se Δ_k ≤ +0,3 em k = 1..4; B se Δ_k ≥ +1,0 em ≥ 2 posições; intermediário nos outros casos. Leva "(fronteira)" se algum IC cruzar o limiar que decide.
  - **Os rótulos são os mesmos:** `fragil` (o veredito muda no WikiText ou no inédito sem `wikipedia_2026`), o veredito auxiliar normalizado por bytes por token da Pythia, e a guarda de convergência (queda > 0,10 bit nos últimos 30%) aplicada às camadas escolhidas, com `ressalva_limite_superior` e `ressalva_pythia_subtreino`.
  - **Controle positivo:** é o da v4 (pythia_c24 k = 1 ≤ Pythia-410m + 0,05). Se reprovar, o resultado é INVALIDO.
  - **Os dois vereditos são relatados lado a lado:** o da v4 (última camada) e o da v4b (melhor camada). Se divergirem, a v4b prevalece como comparação justa, porque cada modelo é lido onde ele é mais legível. A divergência fica registrada (`muda_em_relacao_a_v4`).
  - **Usable information.** Para cada modelo, camada e k, reporta-se o ganho sobre a linha de base, bits_k(emb4) − bits_k(h), e o mesmo com emb8, com IC. Também se reporta a diferença de ganhos CALM − Pythia na melhor camada. Essa diferença desconta em parte o confundidor de tokenizer, porque cada ganho é medido dentro do próprio tokenizer. Esse número **qualifica** o veredito e não muda a célula.
- **Ressalvas.**
  1. Escolher a melhor de 4 camadas na validação é uma seleção. Como a validação (Pile, 64 sequências, ~32 mil blocos) é separada do teste, o viés de seleção no teste é pequeno, e a regra vale igual nos dois modelos.
  2. A norma final aplicada a camadas intermediárias é a escolha do logit lens. A Tuned Lens acrescenta um tradutor afim por camada, e a sonda A_k já é esse tradutor afim, então a classe de funções é a da Tuned Lens.
  3. A linha de base não usa a ordem dos tokens (é uma média). É uma linha de base "óbvia" e barata de propósito, e não um LM de n-gramas.
  4. As outras ressalvas do Adendo 5 continuam valendo: tokenizer, ponto de partida e sonda linear como limite inferior.
- **Previsão do implementador** (subjetiva, intervalo de 80%, inédito 2026; parte da previsão da v4 no Adendo 5).
  - **Melhor camada na validação.**
    - Pythia: k = 1 → c24 (última); k = 2 → c18; k = 3..4 → c18 ou c12.
    - CALM: c16 (última) em todas as posições; c12 a ≤ 0,2 bit.
  - **Bits.**
    - Pythia com a melhor camada: k = 1 ≈ 3,90; k = 2 ≈ 6,8 [6,2; 7,6]; k = 3 ≈ 7,6 [6,9; 8,4]; k = 4 ≈ 8,0 [7,3; 8,8]. É um ganho de ~0,3–0,6 bit em k ≥ 2 sobre a última camada.
    - CALM com a melhor camada: igual à v4 (k = 1 ≈ 5,0; 6,7; 7,4; 7,9).
  - **Δ com a melhor camada:** Δ_1 ≈ +1,1 [+0,5; +1,9]; Δ_2 ≈ −0,1 [−0,8; +0,6]; Δ_3 ≈ −0,2 [−0,9; +0,5]; Δ_4 ≈ −0,1 [−0,8; +0,6]. A vantagem do CALM em k ≥ 2 vista na última camada encolhe para ~0.
  - **Veredito previsto: intermediário** (p ≈ 0,55; B 0,25; A 0,20). B fica um pouco mais provável que na v4, porque a correção só ajuda a Pythia.
  - **Linha de base emb4:** k = 1 ≈ 8,0 [7,2; 9,0] bits na Pythia e 8,5 [7,5; 9,5] no CALM; k = 2..4 ≈ 9,5–10,5 nos dois.
  - **Ganho na melhor camada:**
    - Pythia: k = 1 ≈ +4,1; k = 2..4 ≈ +2,5 a +2,0.
    - CALM: k = 1 ≈ +3,5; k = 2..4 ≈ +3,0 a +2,4.
    - Diferença de ganhos CALM − Pythia: ≈ −0,6 em k = 1 e ≈ 0 a +0,4 em k ≥ 2.
    - emb8 fica ≤ 0,3 bit melhor que emb4.
  - **Leitura prevista:** o h do CALM é mais pobre no próximo token imediato e equivalente no resto do bloco, depois de dar à Pythia a camada certa.
- **Itens** (sufixo `_v4b`; nada das saídas nem dos checkpoints v2/v3/v4 é tocado; a v4b só LÊ os JSONs/.pt da v4):
  - `dec_camadas_pythia_v4b` (+ `_r2` de retomada) → `dec_camadas_pythia_v4b.{json,pt}`
  - `dec_camadas_calm_v4b` (+ `_r2`) → `dec_camadas_calm_v4b.{json,pt}`
  - `dec_base_emb_v4b` (+ `_r2`; as duas bases em sequência no mesmo item) → `dec_base_emb_{calm,pythia}_v4b.{json,pt}`
  - `dec_aval_v4b` → `dec_aval_v4b.json`; lê também `dec_aval_v4.json` e `dec_sonda_{calm,pythia}_v4.json`, e deve rodar DEPOIS de `dec_aval_v4`.
  - Retomada em `$SAIDA/dec_ckpt_v4b/`. Timebox interno de 23 min por item; rodar a MESMA linha retoma até o mesmo N. `$SAIDA/dec_dados/` precisa existir até o fim da v4b.

## Adendo 7 — v5: as sondas da v4 treinadas até convergir (registrado em 08/12 01:03, ANTES de rodar)
- **Motivo.** v4 e v4b deram "intermediário" (Δ_2..4 ≈ +0,5–0,6 bit no inédito 2026), mas a guarda de convergência falhou: queda > 0,10 bit nos últimos 30% no CALM (todas as posições) e na Pythia (k = 2..4). A v4b mostrou que a melhor camada na validação é a última nos dois modelos (c16 e c24), então só a última camada é retreinada.
- **Mudança única.** A receita, os dados, o lote, o lr e o cosseno são idênticos aos da v4, com **N = 3500 passos (5×)** em vez de 700. O fluxo do Pile tem 80 mil sequências, e 3500 × 8 = 28 mil, sem repetir dados. Checkpoints novos em `$SAIDA/dec_ckpt_v5/`, saídas `dec_sonda_{calm,pythia}_v5.{json,pt}`, avaliação com `avaliar_v4.py` (mesmo código, mesmos trechos) em `dec_aval_v5.json`.
- **Critério.** São os limiares do Adendo 5 (A se Δ_k ≤ +0,3 em k = 1..4; B se Δ_k ≥ +1,0 em ≥ 2 posições; intermediário nos outros casos; fronteira, frágil, controle positivo e auxiliar idênticos).
  - Se a guarda de convergência (queda ≤ 0,10 bit nos últimos 30%) passar nos dois braços em k = 2..4, **a v5 substitui a v4 como veredito final** do experimento decisivo.
  - Se não passar, o veredito leva a ressalva "sonda linear ainda não convergida em 5×" e a pergunta passa a ser respondida pela tendência: a variação de Δ_k entre v4 (700) e v5 (3500), com IC.
- **Previsão do orquestrador** (subjetiva): os dois braços melhoram ~0,2–0,6 bit em k ≥ 2; Δ_2..4 fica entre +0,2 e +0,7; veredito intermediário (p ≈ 0,6), A (0,3), B (0,1).
- **Itens:** `dec_sonda_pythia_v5` (+ `_r2`..`_r7`), `dec_sonda_calm_v5` (+ `_r2`..`_r7`), `dec_aval_v5`. Cada item tem timebox de 24 min; rodar a mesma linha retoma até N; com o treino completo, a linha sai na hora.

## Adendo 8 — v6: âncora treinável (registrado em 08/12 ~05:30, implementador v6, ANTES de qualquer execução na GPU)
- **Motivo (confundidor da âncora).**
  - Na v4/v5 a sonda é logits_k = E·(A_k h + b_k), com E FIXA.
    - Na Pythia, E = `embed_out`, o unembedding real, otimizado para saída. Em k = 1 a sonda começa exatamente na Pythia completa.
    - No CALM, E = `embed_tokens`, os embeddings de ENTRADA, que nunca foram treinados como saída. A tabela tem até uma linha nula (token especial).
  - Com E fixa, A_k só mexe linearmente no espaço de E. Pesos por token (frequência, norma, bias de unigrama) não se ajustam.
  - Logo, o Δ_1 ≈ +2,6 da v5 pode ser, em boa parte, desvantagem da âncora, e não falta de informação em h.
  - **Tendência v4 → v5** (`analise_tendencia_v4_v5.md`, N0): Δ_1 continua ≥ +1,6 em qualquer extrapolação da lei de potência, e k = 2..4 fica na faixa −0,2 a +0,36 com c não identificável. O que decide o veredito é o k = 1.
  - Não se volta ao "do zero": na v2, aprender o vocabulário do zero reprovou o controle positivo por ~2 bits.
- **Mudança única.** E passa a ser TREINÁVEL nos dois braços (`sonda_v6.py`, `treinar_v6.py`).
  - E é um `nn.Parameter` fp32 por braço, compartilhado pelas 4 posições como na v4/v5, inicializado com uma **cópia** da âncora atual.
  - A cópia é obrigatória porque a âncora do CALM é a tabela de entrada do próprio backbone. A âncora original continua congelada e entra no hash de "backbone inalterado".
  - **Todo o resto é idêntico à v5:**
    - init A = I, b = 0, s = 1, e o mesmo pré-condicionamento;
    - N = 3500, lote 8;
    - lr 3e-3 → 1e-4 para A/b, com cosseno e 2% de aquecimento, AdamW wd 0, sem clip;
    - os mesmos dados `$SAIDA/dec_dados`;
    - validação fp32 nas mesmas 64 seqs a cada 10%;
    - retomada por checkpoint, timebox de 24 min e mesma avaliação (trechos, bytes, bootstrap).
  - Na Pythia, no passo 0, a identidade continua exata: k = 1 é a Pythia completa (teste na CPU: max |Δ| = 7,6e-6 nats, abaixo da tolerância 1e-3).
- **lr de E = 3e-4 de pico (10× menor que o de A/b)**, com a mesma forma de cronograma (lr_E(s) = lr(s)·0,1, mínimo 1e-5).
  - **Escala:** as entradas de E valem ~0,03 (norma de linha ~1). Com o Adam, o passo por entrada ≈ lr, então 3e-3 mexeria ~10% por passo, o que é demais.
  - **Diagnóstico N0** (`_saida_teste/v6/diag_lrE_calm.{log,json}`). Montagem: CALM, só k = 1, h em RAM de 64 seqs × 512 do Pile, 40 passos de 512 blocos, lr de A 3e-3. Bits de validação no passo 40, por lr_E:
    - 0 (= v5): 10,00;
    - 3e-5: 9,90;
    - **3e-4: 9,83**;
    - 1e-3: 10,57 (piora: diverge na validação e sobreajusta o treino repetido).
  - Fica 3e-4: é o melhor do diagnóstico, e o 1e-3 já degrada.
  - A deriva relativa de E (Frobenius) foi de 12% em 40 passos.
  - **Risco registrado:** em 3500 passos E pode derivar muito e se especializar no Pile. A escolha do melhor ponto de validação por k limita o dano.
- **Consequências registradas.**
  1. Com E livre, a classe de funções vira a sonda linear softmax completa: logits = M h + bias, com posto ≤ 1024. Ela é a **mesma classe nos dois braços**, ao contrário da v4/v5, e A fica redundante, mas é mantida para a init e a otimização.
  2. O problema deixa de ser convexo (E·A bilinear) e as 4 sondas ficam acopladas pela E compartilhada.
     - "Melhor ponto por k" passa a guardar (A_k, b_k) **e a E daquele passo**. O passo 0 é a âncora e não é copiado.
     - O `.pt` traz `E_por_passo` e `melhor.E_passo_por_k`. A avaliação (`avaliar_v6.py` → `sonda_v6.carregar_pequeno`) usa a E de cada k.
     - Teste na CPU (`_saida_teste/v6/cpu/teste_carga_v6.json`): a sonda recarregada reproduz os bits de validação gravados com dif. 0,0 nos dois braços. A E carregada confere bit a bit com a do passo escolhido. Trocar pela âncora muda os bits.
  3. **Parâmetros treináveis.** CALM: 131,3 M de E + 4,2 M. Pythia: 51,5 M + 4,2 M. A assimetria vem só do tamanho do vocabulário, ou seja, do confundidor de tokenizer, que já estava registrado.
  4. **Memória (GB10).** CALM, a mais: E fp32 0,53 GB + gradiente 0,53 + Adam 1,05 + cópia bf16 e gradiente 0,53 ≈ 2,6 GB, sobre o pico de 14,6 GB da v5. Pythia: ≈ 1 GB a mais, sobre 9,4. Cabe com folga.
     - Checkpoint de retomada: CALM ~2,2–3,7 GB, Pythia ~0,9–1,7 GB, apagados no fim.
     - `.pt` final: CALM ~0,56–1,1 GB, Pythia ~0,24–0,45 GB.
  5. **Custo.** Os logits passam de 3 para 4 matmuls por passo (gradiente de E), mais o Adam de E. Estimativa: CALM ~1,4 s/passo (v5: 1,15) e Pythia ~1,6 (v5: 1,43).
- **Critério.** São os limiares do Adendo 5, sem mudança: A se Δ_k ≤ +0,3 em k = 1..4; B se Δ_k ≥ +1,0 em ≥ 2 posições; intermediário nos outros casos. Fronteira, frágil, auxiliar normalizado, guarda de convergência e as duas ressalvas também são as mesmas. O controle positivo (pythia k = 1 ≤ Pythia-410m + 0,05) continua valendo: se reprovar → INVÁLIDO.
- **Regra de leitura (v6 × v5).** O `dec_aval_v6` grava `comparacao_v5`: ganho = bits(v5) − bits(v6) por braço e k, Δ_k(v6) − Δ_k(v5), e a diferença de ganhos CALM − Pythia com IC 95% por bootstrap pareado por documento.
  - **k = 1 é a posição central.**
    - Se Δ_1 cair ≥ 1,0 bit da v5 para a v6, a âncora explicava boa parte do Δ_1 da v4/v5. Nesse caso a v6 passa a ser a medida justa para k = 1, porque usa a mesma classe de funções nos dois braços.
    - Se Δ_1 cair < 0,3 bit, a âncora não explica o Δ_1, e ele reflete h.
    - Entre 0,3 e 1,0, a âncora explica parte.
  - k = 2..4: se Δ mudar < 0,2 bit, as conclusões da v5 para o resto do bloco ficam de pé.
  - **Pergunta registrada:** o ganho do CALM com E treinável em k = 1 excede o da Pythia? Campo `decisao.comparacao_v5.ganho_calm_k1_excede_pythia`, com IC (`ic95_dif_k1`, `..._ic_exclui_0`).
  - Os vereditos da v5 e da v6 são relatados lado a lado. Se divergirem, a v6 prevalece, pela mesma classe de funções nos dois braços. A divergência e o estado da guarda de convergência ficam registrados; a guarda deve continuar falhando, porque E acrescenta 50–130 M parâmetros.
- **Previsão do implementador** (subjetiva, intervalo de 80%, inédito 2026).
  - **Ganho com E treinável.** Pythia: k = 1 ≈ 0,00 [−0,02; +0,05] (o melhor ponto deve continuar no passo 0); k = 2..4 ≈ +0,3 [+0,1; +0,7]. CALM: k = 1 ≈ +0,8 [+0,3; +1,5]; k = 2..4 ≈ +0,4 [+0,1; +0,8].
  - **Δ na v6:** Δ_1 ≈ +1,8 [+1,1; +2,4]; Δ_2..4 ≈ +0,3 [−0,2; +0,7].
  - **Ganho do CALM em k = 1 maior que o da Pythia:** sim (p ≈ 0,9).
  - **Veredito: intermediário** (p ≈ 0,85; B 0,10; A 0,05).
  - **Leitura prevista:** a âncora explica uma parte (~1/3) do Δ_1, mas não todo. O h do CALM continua menos legível linearmente no 1º token do bloco.
- **Itens** (sufixo `_v6`; nada das saídas v2–v5 é tocado):
  - `dec_sonda_pythia_v6` (+ `_r2`..`_r8`) → `dec_sonda_pythia_v6.{json,pt}`
  - `dec_sonda_calm_v6` (+ `_r2`..`_r8`) → `dec_sonda_calm_v6.{json,pt}`
  - `dec_aval_v6` (`avaliar_v6.py --comparar-com "$SAIDA/dec_aval_v5.json"`) → `dec_aval_v6.json`
  - Retomada em `$SAIDA/dec_ckpt_v6/`. `$SAIDA/dec_dados/` precisa existir até o fim da v6.
  - Rodar a MESMA linha retoma; uma linha com o treino completo sai na hora.
  - **Estimativa de GPU:** Pythia ~4–5 itens, CALM ~4 itens, aval ~4 min. Total ≈ 3,5 h. Teto, com todos os `_r8`: ~6,5 h.

## Adendo 9a — julgamento cego EXPLORATÓRIO dos textos da v3 (registrado em 08/12 09:10, ANTES de julgar)
- **Motivo.** A v3 gerou texto com a leitura discreta AR sobre o h congelado (`dec_geracao_v3.json`), mas os pares J1–J3 do §2 nunca foram ao juiz porque o controle positivo de BPB reprovou. O julgamento custa zero de GPU e testa diretamente "mesmo h, cabeça que modela a conjunta exatamente → texto mais coerente que o da cabeça oficial?".
- **Rótulo.** EXPLORATÓRIO: a leitura da v3 é fraca (C = 1,84) e subtreinada; um resultado nulo NÃO absolve a cabeça oficial. Um resultado positivo forte (leitura > oficial) incrimina a cabeça.
- **Desenho.** Pares J1 (calm_leitura_T1 × calm_oficial_T1), J2 (calm_leitura_T1 × pythia_leitura_T1), J3 (pythia_leitura_T1 × pythia_T1), 64 prompts cada, posição A/B por hash; 12 controles idênticos (esperado: empate) e 8 controles pythia_T1 × calm_oficial_T1 (esperado: Pythia). Dois juízes cegos (subagentes Claude de modelos diferentes). Métrica: preferência entre não-empates, IC de Wilson e bootstrap por prompt; concordância entre juízes.
- **Leitura registrada.** J1 ≥ 0,70 nos dois juízes (IC acima de 0,5) → "a cabeça oficial perde coerência que uma leitura discreta fraca recupera do mesmo h". J1 entre 0,35 e 0,65 → nulo. J1 ≤ 0,30 → a cabeça oficial é melhor que a leitura fraca (o h + leitura fraca não basta). J3 mede quanto a leitura estraga a Pythia.
- **Previsão do orquestrador (Fable, subjetiva).** J1 = 0,60 [0,40; 0,80]; J2 = 0,50 [0,35; 0,65]; J3: pythia_T1 vence ≥ 0,90.

## Adendo 9 — v7: leitura com decoder PRÉ-TREINADO (registrado em 08/12 ~09:40, implementador v7, ANTES de qualquer treino na GPU)

- **Motivo.** A lacuna de BPB no inédito 2026 continua sem dono: CALM-M + leitura AR (v3) 1,459 contra 0,828 da Pythia-410m completa.
  - Na v2/v3 a leitura (transformer 6×512 treinado DO ZERO) precisou aprender a língua em ~1000 passos e reprovou o controle positivo (C = 1,84); ela mede o aprendizado da leitura, não h.
  - Na v4–v6 as sondas lineares deram paridade em k = 2..4 e o CALM 2,3 bits pior em k = 1, mas as duas sondas leem mal (8–10 bits/token em k ≥ 2) e não veem os tokens anteriores do bloco.
  - A v7 tira "a leitura precisa aprender a língua" da conta: a leitura passa a ser um LM pré-treinado **no mesmo tokenizer do CALM**, que só precisa aprender a *usar* h. Pergunta: com uma leitura que já sabe a língua, quanto da distância entre "não ver contexto nenhum" (piso) e "ver o contexto todo" (teto) o h do CALM-M entrega?
- **Decoder.** Llama-3.2-1B (`unsloth/Llama-3.2-1B`, espelho aberto, revisão `9535bd9b1d1dea6acafbdc4813b728796aeb28da`; é o mesmo pontuador nativo do r5_G, já no cache HF da Spark). 16 camadas, d = 2048, 1,236 B parâmetros, embeddings de entrada e saída atados.
  - **Conferência do vocabulário (N0, `_saida_teste/v7/conferir_llama.{py,json}`):** as mesmas 280 147 fusões BPE e o mesmo pré-tokenizador do tokenizer do CALM; os 128 000 tokens de texto e o BOS 128000 têm os MESMOS ids. Só diferem tokens especiais reservados com id ≥ 128004 (o Llama-3.2 renomeou alguns; o CALM tem um `[PAD]` 128256 a mais), que nunca aparecem no texto tokenizado. O código usa SEMPRE o tokenizer do CALM (o `tokenizer.json` do espelho nem carrega no tokenizers 0.19) e confere, a cada lote, que todo id é ≤ 128000.
  - O transformers 4.43.0 exige `rope_scaling["type"]`; aplica-se a mesma correção do r5_G (`type = rope_type = "llama3"`).
- **Leitura (única parte treinável).**
  - Decoder **congelado**, com **LoRA r = 16, α = 32, sem dropout, em `q_proj` e `v_proj` das 16 camadas** (1,70 M parâmetros; implementação própria de ~20 linhas, porque não há `peft` na Spark). É a configuração mínima clássica do LoRA (Hu et al., 2021): mexe só em para onde a atenção olha e no que ela copia, o bastante para o decoder aprender a ler 4 vetores que não são embeddings de token e a começar sem BOS. Os MLPs (onde está o conhecimento da língua) e os embeddings ficam intocados. B começa em zero: no passo 0 o decoder é exatamente o Llama.
  - **Prefixo:** `LayerNorm(h)` (fp32) → `Linear(d_h → 4×2048)` → P = 4 vetores. Init: pesos N(0, σ_E²/d_h), bias 0, com σ_E = 0,0219 = RMS das entradas da tabela de embeddings do Llama; assim os prefixos nascem na escala de um embedding de token (norma ≈ 0,99). 8,4 M parâmetros (CALM, d_h = 1024).
  - **Sequência por bloco:** `[p1, p2, p3, p4, e(x1), e(x2), e(x3)]`, 7 posições (RoPE 0..6, sem BOS), e() = embeddings de entrada do próprio Llama (congelados). Cada bloco é uma sequência independente: atenção causal só DENTRO do bloco; a leitura não vê nenhum token anterior ao bloco, só h. As saídas (depois da norma final) nas posições p4, x1, x2, x3 passam pelo unembedding do Llama (congelado, 128 256 × 2048) e preveem x1..x4. Entropia cruzada, teacher forcing; autocast bf16, perda em fp32.
- **Braços (mesma receita, mesmo código, mesmos dados `$SAIDA/dec_dados/treino_calm.npy` / `val_calm.npy`, mesma ordem de sequências, semente 0).**
  - **`calm`:** h = `estados_ocultos` do CALM-M congelado (o mesmo h da v2–v6; h_j vê os blocos 0..j e prevê o bloco j+1).
  - **`semh` (piso):** h trocado por um vetor constante aprendido de dimensão 1024 que passa pela MESMA LayerNorm + projeção (mesma contagem de parâmetros, como no piso da v2). É um LM de 4 tokens que só vê o próprio bloco.
  - **`llama` (referência no mesmo tokenizer; prioridade 2, último da fila):** h = último estado oculto (depois da norma final, d = 2048) de uma cópia SEPARADA do Llama-3.2-1B, congelada e sem LoRA, na posição 4j+3 (último token do bloco j), vendo todo o contexto da sequência. É um vetor único de um LM comum que "sabe", passando pela mesma leitura. Diz quanto do caminho piso → teto cabe em um vetor.
  - **Teto (sem treino):** Llama-3.2-1B normal, contexto completo do segmento, pontuando os MESMOS tokens. Réguas reaproveitadas de `dec_aval_v3.json`: Pythia-410m (0,828), Pythia-160m (0,944) e CALM + leitura v3 (1,459), com conferência de documento e bytes por segmento.
- **Treino (`treinar_v7.py`).**
  - AdamW β (0,9; 0,999), wd 0, clip 1,0. Aquecimento linear de 100 passos e depois **lr constante**: com parada por platô não existe N para ancorar um cosseno, e um cronograma que decai fabrica platô (Adendo 2, item 4).
  - **lr:** escolhida por um diagnóstico curto com o Llama real (braço calm, h em RAM, mesmos poucos passos por candidato), entre **C1** = 2e-4 para tudo, **C2** = 2e-4 no LoRA e 1e-3 na projeção (receita de projetor do LLaVA) e **C3** = 5e-4 no LoRA e 1e-3 na projeção. Ganha a de menor bits de validação no fim; empate (< 0,05 bit) → a menor lr. A MESMA lr vale nos três braços. Se o diagnóstico não puder rodar, fica C2. O resultado entra no complemento deste adendo antes de a fila ser escrita.
  - **Lote: 2 sequências × 511 blocos = 1022 blocos (4088 tokens-alvo) por passo — DESVIO do pedido (8 sequências), registrado antes.** Motivo: cada bloco custa 7 posições de um decoder de 1,2 B com retropropagação até o prefixo (~2 × 1,95 GFLOP por posição). Pelos passos medidos na GB10 (v3: ~75 TFLOP em 5,4 s ≈ 10–14 TFLOP/s efetivos), um passo de 8 sequências levaria ~7–13 s: em 75 min caberiam ~350–650 passos, menos que as 4 validações de 250 passos que o critério de platô exige. Com 2 sequências a estimativa é **~2,4 s/passo [1,7; 3,3]**, ou seja, ~1400–2600 passos em 75 min. O total de blocos vistos é o mesmo; só muda a granularidade. `--lote` continua na linha de comando.
  - **Validação:** bits/token por posição k em fp32, nas 64 primeiras sequências de `val_calm.npy`, no passo 0 e a cada 250 passos (~35 s cada).
  - **PARADA POR PLATÔ (critério registrado).** Depois de cada validação no passo s ≥ 1000: se `média_k bits(s − 750) − média_k bits(s) < 0,03 bit/token` (melhora acumulada nas 3 últimas validações), o treino entra no resfriamento. `parada = "plato"`.
  - **Tetos.** `--passos-max 2000` (inclui o resfriamento; o platô é forçado em 1750) → `parada = "teto_passos"`. Guarda de orçamento: ao passar de 70 min acumulados de GPU (treino + validação, somando as retomadas) na fase constante, entra no resfriamento → `parada = "teto_tempo"`. Os mesmos tetos valem nos três braços.
  - **Resfriamento (acréscimo do implementador):** 250 passos finais com a lr caindo linearmente até 10%, e uma validação final. Motivo: com lr constante, o ponto final carrega o ruído da lr; o resfriamento é barato (~10 min) e igual nos três braços. Ele NÃO entra no critério de platô, que é avaliado só na fase constante.
  - **Ponto usado na avaliação:** o de menor média de bits de validação entre todas as validações (um só para as 4 posições, porque aqui o modelo é conjunto). O .pt guarda o melhor e o final (~40 MB cada, só os pesos treináveis).
  - **Retomada:** checkpoint em `$SAIDA/dec_ckpt_v7/` a cada 8 min; timebox interno de 24 min por item (salva e sai com `"incompleto"`); rodar a MESMA linha retoma. Uma linha com o braço completo sai na hora.
  - O JSON grava `parada` (platô ou teto), a curva, as validações, s/passo e memória de pico por execução, e os hashes do CALM e do Llama congelados antes e depois.
- **Avaliação (`avaliar_v7.py`).** Mesmos 141 documentos do inédito 2026 (bpb) e WikiText-103 teste, mesmos trechos e bytes da v3 (funções importadas de `avaliar_v3.py`). Todos os modelos da v7 pontuam exatamente os mesmos tokens (mesmo tokenizer). BPB = Σ bits / Σ bytes, IC 95% por bootstrap por documento (5000), bits por posição k.
  - **Métrica principal: F_calm = (BPB_semh − BPB_calm) / (BPB_semh − BPB_teto)**, a fração do caminho piso → teto que o h do CALM-M entrega, com IC pareado por documento (as mesmas reamostras nos três termos). **F_llama**: o mesmo com o braço `llama`. Também F por posição k (descritivo) e o F das réguas Pythia-410m/160m e da leitura v3, no mesmo piso e teto.
  - **Sanidade (INVÁLIDO se falhar):** o braço calm com h EMBARALHADO entre as posições do segmento tem de cair para o piso ou pior: F_embaralhado ≤ 0,10. Senão a leitura não está usando h, e F_calm não mede h. Segunda sanidade: BPB_teto < BPB_calm < BPB_semh com IC pareado excluindo 0.
  - Secundário: BrierLM da leitura v7 no protocolo do `calm_t6` (funções da v3) contra o oficial 5,70, só na avaliação final e sem derrubar o item se falhar.
- **REGRA DE LEITURA (registrada antes; valor pontual no inédito 2026).**
  - **F_calm ≥ 0,80 → (A) h rico:** com uma leitura que sabe a língua, h entrega quase tudo o que o contexto dá; a lacuna de 1,46 × 0,83 era da leitura (e, na geração, da cabeça).
  - **F_calm ≤ 0,50 → (B) h pobre:** nem um decoder pré-treinado de 1,2 B tira de h metade do que o contexto dá.
  - **0,50 < F_calm < 0,80 → intermediário.**
  - "(fronteira)" se o IC 95% cruzar o limiar que decide. "frágil" se a classe mudar no WikiText-103 ou no inédito sem `wikipedia_2026`.
  - **Com F_llama:** F_calm ≥ F_llama − 0,05 → o h do CALM entrega tanto quanto o vetor único de um LM comum de 1,2 B; o que faltar para o teto é limite do FORMATO (um vetor para 4 tokens), não do CALM: reforça A e rebaixa um B a "B do formato". F_calm ≤ F_llama − 0,20 → reforça B. Entre os dois → não qualifica. Isso qualifica a classe; não a muda.
  - **Parada por teto:** se o braço calm parar por teto com a validação ainda caindo ≥ 0,03 bit nas 3 últimas validações, uma classe B ou intermediária leva "F = limite inferior (leitura ainda melhorando)". Se o piso parar por teto e o calm por platô, F fica superestimado e leva a ressalva simétrica.
  - Tradução dos limiares, com o piso e o teto previstos abaixo (1,54 e 0,71): F = 0,80 ↔ BPB_calm ≈ 0,88 (perto da Pythia-410m, 0,83); F = 0,50 ↔ BPB_calm ≈ 1,13. A Pythia-160m (0,94) ficaria em F ≈ 0,72.
- **Geração (`gerar_v7.py`).** Mesmos 64 prompts, sementes e formato do `gerar_v3` (96 tokens, truncagem em 400 bytes): braços `calm_leitura7_T1` e `calm_leitura7_p09` (backbone do CALM com KV cache + leitura v7 amostrando x1..x4; o bloco volta pelo caminho oficial). Saída `dec_geracao_v7.json` com `cego` e `_chave`; `calm_oficial_T1` e `pythia_T1` são reaproveitados de `dec_geracao_v3.json` pelo orquestrador (mesmo `prompt_id`).
- **Previsão do implementador (subjetiva, intervalo de 80%, inédito 2026).**
  - Teto (Llama-3.2-1B completo): BPB 0,71 [0,69; 0,73] (3 documentos medidos na CPU: 0,72; 0,69; 0,59, ~14% abaixo da Pythia-410m nos mesmos).
  - Piso `semh`: bits/token por k ≈ [10,6; 7,6; 6,6; 6,1] → BPB 1,54 [1,42; 1,66].
  - **CALM + leitura v7: bits/token ≈ [5,9; 5,7; 5,7; 5,7] → BPB 1,15 [1,02; 1,30]** (v3: 1,459).
  - **F_calm = 0,47 [0,30; 0,63]. Classe prevista: B (p ≈ 0,55); intermediário (0,42); A (0,03).**
  - Braço `llama`: bits ≈ [3,9; 5,0; 5,3; 5,5] → BPB 0,98 [0,86; 1,12]; F_llama = 0,67 [0,50; 0,82]; F_calm − F_llama = −0,20 [−0,40; 0,00].
  - h embaralhado: BPB 1,9 [1,6; 2,4] (pior que o piso). Parada: piso por platô (p ≈ 0,7); calm por teto (p ≈ 0,6).
  - Geração: `calm_leitura7_T1` melhor que `calm_oficial_T1` para o juiz em ≥ 0,75 dos não-empates, e ainda abaixo de `pythia_T1`.
- **Ressalvas (não mudam a regra).**
  1. **O LoRA dá capacidade ao decoder.** São 1,7 M + 8,4 M parâmetros treináveis; a leitura pode aprender mais que "ler h" (ex.: o estilo do Pile). Por isso tudo é relativo ao piso, que tem o MESMO LoRA e a mesma receita.
  2. **O piso com LoRA aprende um LM de 4 tokens** (unigrama em k = 1 e contexto curto em k = 2..4). Ele é um piso forte: parte do que h poderia dar (ex.: frequência de tokens) já está nele. F mede o que h acrescenta ALÉM disso.
  3. **O Llama-1B (1,24 B) é ~3× maior que o CALM-M (~370 M) e foi treinado em mais dados.** O teto não é "o que o CALM-M deveria atingir". As réguas de tamanho parecido são a Pythia-410m e a 160m, em outro tokenizer, mas em BPB.
  4. **F ≤ 0,50 não separa "h pobre" de "um vetor de 1024 não comporta 4 tokens".** Quem separa é o braço `llama` (um vetor de 2048 de um LM bom) e a comparação com a Pythia.
  5. **O braço `llama` não é simétrico:** d_h = 2048 (projeção com 16,8 M em vez de 8,4 M) e o estado final do Llama é especializado no próximo token (viés já conhecido do Adendo 2, item 8, e da v4b). Ele é referência, não controle com limiar.
  6. **Decoder = teto.** O decoder da leitura é o mesmo modelo do teto; k = 1 do braço `llama` poderia, em tese, reproduzir o teto. Isso favorece o braço `llama`, não o `calm`.
  7. **Dados de treino da leitura:** só ~4000 sequências do Pile (8 M tokens-alvo), contra 66 M na v3. É o que cabe em ~75 min; a parada por platô e o rótulo `parada` dizem se bastou.
  8. Só o CALM-M. F é sobre o próximo bloco em teacher forcing, não sobre coerência longa (para isso, a geração e o juiz).
- **Orçamento estimado (Spark, GB10; a confirmar no primeiro item, que grava s/passo e memória).** ~2,4 s/passo [1,7; 3,3] nos braços calm e semh, ~2,9 s no llama (+1 forward do Llama em 2 × 2048 tokens); memória de pico ~15–20 GB (decoder bf16 2,5 GB + ativações de 7154 posições com gradiente ~11 GB + logits) e ~+3 GB no braço llama. Por braço: ≤ 70 min de fase constante + ~10 min de resfriamento + cargas → 4–5 itens de 24 min. Avaliação ~10 min (final com BrierLM: ~20 min); geração ~5 min. Total ≈ 3,3 h sem o braço llama e ≈ 5 h com ele.
- **Itens** (sufixo `7`/`_v7`; nada das saídas v2–v6 é tocado; `$SAIDA/dec_dados/` precisa continuar existindo): `dec_leit7_calm` (+ `_r2`..`_r5`) → `dec_geracao_v7` → `dec_leit7_semh` (+ `_r2`..`_r5`) → `dec_aval_v7` (resultado principal: F_calm) → `dec_leit7_llama` (+ `_r2`..`_r6`) → `dec_aval_v7_llama` (tudo de novo, mais F_llama e BrierLM). A geração vem logo depois do braço calm porque só depende dele e libera o julgamento cego em paralelo com o resto da fila.

### Adendo 9 — complemento (08/12 ~10:00, implementador v7, ANTES de escrever a fila; nenhum limiar ou regra de leitura mudou)

- **Diagnóstico da lr (Llama-3.2-1B real em bf16 na RTX 3050, braço calm; `_saida_teste/v7/diag_lr_v7.py`, `diag_lr_v7{,_200}.{json,log}`).** h do CALM-M em RAM (96 sequências × 1024 tokens reais do Pile, 24 480 blocos), passos de 64 blocos, aquecimento de 10 passos e lr constante, mesmos lotes e semente; validação em 512 blocos de `val_calm`. Bits/token de validação (média das 4 posições; passo 0 = 13,28):
  - 100 passos: C1 (2e-4; 2e-4) **7,42**; C2 (2e-4; 1e-3) 8,15, com trajetória irregular (parada em ~10,8 até o passo 75); C3 (5e-4; 1e-3) **7,24**.
  - 200 passos (só C1 e C3; os 100 primeiros passos são idênticos aos de cima): C1 **6,93**, descendo de forma monótona; C3 **6,95**, achatado entre os passos 125 e 175 (7,00; 7,02; 7,02).
  - **Escolha pela regra registrada:** no ponto mais longo os dois empatam (diferença 0,03 < 0,05 bit) → vence a menor lr: **C1 = 2e-4 no LoRA e na projeção**, nos três braços. A vantagem do C3 aos 100 passos (0,19 bit) sumiu aos 200, e uma lr alta em 2000 passos constantes tem mais ruído no fim. Ressalva: o diagnóstico cobre só ~12 passos reais de dados (12,8 mil blocos, com lotes 16× menores); ele mostra estabilidade e velocidade inicial, não o ponto de platô.
  - Piso `semh` com as lr de C2 no mesmo diagnóstico (100 passos): 11,69 bits/token contra 7,2–8,2 do braço calm. Com ~6 passos reais de dados a leitura já usa h; o piso demora mais porque precisa adaptar o decoder a um prefixo sem informação.
  - Caminho de código da Spark exercitado (cuda, bf16, autocast, AdamW fused). Na 3050: 0,28–0,29 s por 448 posições (~1550 posições/s); pico de 3,65 GB, dos quais 2,47 GB são o decoder.
- **Esclarecimentos de implementação.**
  1. **Precisão.** Na GPU o decoder roda em bf16, que é o dtype nativo do checkpoint do Llama-3.2-1B; a LayerNorm de h roda em fp32. Na validação e na avaliação, a projeção final (saída × Eᵀ) e a CE são fp32; no treino a projeção final é bf16 e a CE fp32. O teto usa o mesmo tratamento (decoder bf16, projeção final e CE em fp32).
  2. **BOS no braço `llama`.** As janelas de `treino_calm.npy` são cortes do fluxo de documentos e quase nunca começam com BOS (nas 8000 primeiras, nem todas começam). Para a fonte `llama`, um BOS é posto na frente da janela e a posição dele é descartada, de modo que o Llama sempre veja um contexto iniciado por BOS, como nos segmentos da avaliação. O h do CALM fica como na v2–v6.
  3. **Ids dos dados.** Conferido nas 8000 primeiras sequências de treino (o treino usa no máximo 4000) e em toda a validação: id máximo = 128000. O treino e a avaliação abortam se aparecer um id > 128000.
  4. **Orçamento.** Memória de pico estimada na Spark revista para **~26 GB [20; 35]** (2,2 MB por posição com gradiente × 7154 posições ≈ 16 GB, logits de 4088 × 128 256 ≈ 6 GB, decoder 2,5 GB, CALM 1,5 GB); +3 GB no braço `llama`. A velocidade da 3050 sugere a metade de baixo da faixa registrada de s/passo ([1,7; 3,3]); a estimativa central fica em ~2,2 s/passo → ~73 min por braço (2000 passos) mais ~5 min de validações. O teto de 70 min de GPU na fase constante garante ≤ ~85 min mesmo se o passo for mais lento.
  5. **BrierLM** vai na PRIMEIRA avaliação (`dec_aval_v7`), depois de o JSON principal já estar gravado, para existir mesmo se o braço `llama` não rodar; a avaliação final não o repete.
- **Testes antes da fila (nenhum mede o resultado).** `_saida_teste/v7/`: `teste_unit_v7.{py,json}` (Llama real na CPU: teto = logits do HF com Δ 0,0; h_j alinhado com o 1º token do bloco j+1; no passo 0 a leitura é exatamente o Llama; trocar x3 não altera as saídas de x1..x3; blocos independentes; gradiente só nos treináveis); `cpu/` (treino com timebox + retomada + "já completo", as três paradas — teto de passos, platô, teto de tempo —, avaliação parcial e final com BrierLM, geração; decoder minúsculo aleatório); `gpu/` (o mesmo na 3050, decoder minúsculo em bf16 + CALM-M real); `real/` (ponta a ponta na CPU com o Llama real e sequências de 64 tokens).
- **Uso da 3050** (livre nas três vezes, 12 MiB em uso; fila3050 parada desde 07/12 13:35): diagnóstico 134 s + 147 s; teste de encanamento 65 s + 14 s.

### Adendo 9 — complemento 2 (08/12 ~10:12, revisão do orquestrador [Fable] a pedido do Gustavo, ANTES de enfileirar; nenhum treino da v7 rodou)

Revisei linha a linha `leitura_v7.py`, `treinar_v7.py`, `avaliar_v7.py`, `gerar_v7.py` e a base reaproveitada da v3 (`comum.py`, `avaliar_v3.py`, `gerar_v3.py`). Conferido: alinhamento h_j → bloco j+1 nos três braços; mesmo trecho e mesmos bytes para todos os modelos; teto e leitura com o mesmo tratamento numérico (decoder bf16, projeção final e CE em fp32); LoRA nasce nulo; só os treináveis recebem gradiente; retomada e as três paradas. **Os limiares e a regra de leitura (A ≥ 0,80; B ≤ 0,50) NÃO mudam.** Três correções:

1. **Sanidade que decide a validade: h de OUTRO documento** (`calm_v7_outro_doc`), no lugar do h embaralhado dentro do segmento.
   - Motivo: o h embaralhado entre posições do MESMO documento ainda carrega o assunto do documento, que é informação legítima de contexto. A regra "F_embaralhado ≤ 0,10, senão INVÁLIDO" podia invalidar um resultado bom por um motivo que não é defeito.
   - Nova regra: a leitura recebe o h do documento anterior da lista (outro documento; índices reciclados se o comprimento diferir). **Válido se F_outro_doc ≤ 0,10** e BPB_teto < BPB_calm < BPB_piso com IC pareado excluindo 0.
   - O embaralhado dentro do segmento continua sendo medido, como descritivo: F_calm − F_embaralhado é a parte de F específica da posição; F_embaralhado é a parte "assunto do documento".
2. **Réguas extras de tamanho** (opcionais; uma falha só registra o erro): Pythia-70m e Pythia-1b completas, pontuadas na própria avaliação com a função da v3 (teste na CPU: a Pythia-160m pontuada por esse caminho reproduz exatamente o BPB importado do `dec_aval_v3.json`). Com 70m / 160m / 410m / 1b no mesmo eixo de F, o resultado pode ser lido como "o h do CALM-M sustenta um LM equivalente a uma Pythia de tamanho X". Leitura auxiliar (não muda a classe): o CALM-M tem ~371 M de parâmetros; a referência de tamanho justo é a Pythia-410m.
3. **Geração:** a amostragem da leitura fica restrita aos ids que existem nos dados (0..128000). Os especiais reservados do Llama (≥ 128001) nunca foram vistos nem pelo CALM nem pela leitura; a massa é desprezível, mas um sorteio deles voltaria ao backbone como entrada fora da distribuição. Não afeta a avaliação (BPB, F).

- **O que F mede e o que não mede (para a leitura do resultado).** F_calm é um limite INFERIOR da informação utilizável de h sobre o próximo bloco (uma leitura melhor só pode subir F). F alto + geração da leitura v7 coerente no juiz → o gargalo é a cabeça/objetivo. F baixo com F_llama alto → o h do CALM é pobre. F baixo com F_llama também baixo → limite do formato "um vetor para 4 tokens" com esta leitura.
- **Previsão do orquestrador (Fable; subjetiva, 80%; inédito 2026).** bits/token do CALM + leitura v7 ≈ [5,8; 5,3; 5,2; 5,2] → BPB 1,08 [0,95; 1,25]; **F_calm = 0,55 [0,38; 0,70]**; classe: intermediário (0,50), B (0,40), A (0,10). F_outro_doc < 0 (pior que o piso). F_embaralhado entre 0 e 0,25. Juiz: `calm_leitura7_T1` vence `calm_oficial_T1` em ≥ 0,85 dos não-empates e perde para `pythia_T1` em ≥ 0,80.
- Cópias anteriores à revisão: `_saida_teste/v7/{avaliar_v7.py,leitura_v7.py}.antes_revisao_fable`.

### Adendo 9 — complemento 3 (08/12 11:12, orquestrador [Fable]; registrado ANTES de existir qualquer avaliação da v7; os limiares não mudam)

- **Fato novo (só curvas de validação no Pile, braço calm, ainda em treino):** passo 250 → 6,14; 500 → 5,70; 750 → 5,49; 1000 → 5,36; 1250 → 5,32 bits/token. O passo custa 1,37 s na GB10 (estimado: 2,2 s), então os tetos registrados (2000 passos / 70 min) ficaram apertados sem necessidade, e o braço deve parar por `teto_passos` ainda melhorando um pouco. Além disso, em k = 1 a leitura v7 está em 5,45 bits no Pile, PIOR que a sonda linear da v6 no mesmo conjunto de validação (4,99, com 7× mais dados): a leitura v7 ainda não extrai de h tudo o que uma leitura mais simples já extrai no 1º token.
- **(a) Corrida longa `v7L` (mesma receita, mesmo código, só os tetos mudam):** `treinar_v7.py --braco calm` com `--passos-max 6000 --teto-gpu-min 170` (mesmo critério de platô, mesmos dados e ordem; começa do zero para manter uma única fase de lr constante), saídas `dec_leit7L_calm.{json,pt}`, checkpoints em `dec_ckpt_v7L`; avaliação `dec_aval_v7L.json` com o MESMO piso (`dec_leit7_semh.pt`) e geração `dec_geracao_v7L.json`. Se o piso também parar por teto ainda caindo ≥ 0,03 bit, roda-se `dec_leit7L_semh` com os mesmos tetos e a avaliação longa usa o piso longo.
  - **Regra:** o veredito registrado continua sendo o do `dec_aval_v7` (com a ressalva "F = limite inferior" se couber). O da `v7L` é relatado ao lado; **se as classes divergirem, prevalece a `v7L`**, por ser a mesma medida mais convergida (mesma lógica da ressalva de limite inferior).
- **(b) Limite combinado (descritivo, N0, sem GPU):** como p(x1 | h) de uma leitura × p(x2..x4 | h, x1) de outra é uma distribuição conjunta válida, o melhor limite superior da NLL do bloco usa, em cada segmento, os bits de k = 1 da sonda linear da v6 (`dec_aval_v6.json`, `calm_sonda`) e os de k = 2..4 da leitura v7 (mesmos tokens, mesmo tokenizer). Relata-se BPB_combinado e F_combinado ao lado de F_calm. É descritivo: não muda a classe.
- **Previsão (Fable):** a `v7L` melhora a validação em 0,10–0,25 bit/token sobre a v7 e sobe F_calm em 0,03–0,08; F_combinado fica 0,02–0,06 acima de F_calm se a leitura v7 continuar pior que a sonda linear em k = 1 no inédito.

### Adendo 9 — complemento 4 (08/12 11:55, orquestrador [Fable]; julgamento cego da geração da v7, registrado ANTES de julgar)
- Pares (64 prompts cada, posição A/B por hash): **K1** `calm_leitura7_T1` × `calm_oficial_T1`; **K2** `calm_leitura7_T1` × `pythia_T1`; **K3** `calm_leitura7_T1` × `calm_leitura_T1` (leitura v3, do zero). Controles: 12 pares idênticos (esperado: empate) e 8 `pythia_T1` × `calm_oficial_T1` (esperado: Pythia). Dois juízes cegos de modelos diferentes; preferência entre não-empates com IC de Wilson, média dos 2 juízes com bootstrap por prompt, notas 1–5 por lado.
- **Leitura registrada.** K1 ≥ 0,70 nos dois juízes → confirma que a cabeça oficial desperdiça o h. K2: a nota média de `calm_leitura7_T1` contra a de `pythia_T1` diz quanto do caminho até um LM comum a troca da cabeça recupera (a leitura v7 tirou ~5,1 bits/token no Pile; a Pythia ~3,3–3,9). K3 > 0,5 → leitura melhor (BPB) gera texto melhor.
- **Previsão (Fable):** K1 ≥ 0,85; K2 ≤ 0,20 (Pythia vence), com nota da leitura v7 em ~1,8–2,3 contra ~3,1 da Pythia; K3 = 0,70 [0,55; 0,85].
- A leitura usada é a de 2000 passos (`dec_leit7_calm.pt`, parada por teto); a geração da corrida longa (`dec_geracao_v7L.json`) será julgada do mesmo modo quando existir.

### Adendo 9 — complemento 5 (08/12 16:25, orquestrador [Fable]; registrado ANTES de rodar; limiares inalterados)

- **Resultados já medidos (inédito 2026).** Braço `llama` com 2000 passos (parada por teto, ainda melhorando 0,19 bit): **F_llama = 0,745 [0,739; 0,751]**, BPB 0,976, bits/k [4,32; 5,01; 5,12; 5,10]. Mesma verba do braço calm da v7 (F_calm = 0,605): F_calm − F_llama = −0,140 [−0,145; −0,136] → pela regra do Adendo 9, **"não qualifica"** (fica entre −0,05 e −0,20). Corrida longa do calm (`v7L`, platô): F_calm = 0,627 [0,621; 0,633].
- **Lacuna.** A `v7L` (que prevalece pelo complemento 3) convergiu, mas a referência `llama` não: comparar 0,627 (platô) com 0,745 (teto) favorece o CALM de forma indevida.
- **Corrida longa da referência (`dec_leit7L_llama`):** mesma receita e mesmos tetos da `v7L` (`--passos-max 6000 --teto-gpu-min 170`, parada por platô), saídas `dec_leit7L_llama.{json,pt}`, checkpoints em `dec_ckpt_v7L`; avaliação `dec_aval_v7L_llama.json` com `dec_leit7L_calm.pt`, o mesmo piso e `dec_leit7L_llama.pt`.
- **Leitura registrada.** A comparação que vale é F_calm(v7L) − F_llama(longa), com a mesma regra (≥ −0,05 → o h do CALM entrega tanto quanto um vetor de LM comum; ≤ −0,20 → reforça B; entre → não qualifica). Relata-se também a razão F_calm / F_llama ("fração do que um vetor único de um LM de 1,2 B entrega pela mesma leitura").
- **Previsão (Fable):** F_llama(longa) = 0,78 [0,76; 0,81]; diferença −0,15 [−0,19; −0,12] → "não qualifica"; razão 0,80 [0,77; 0,83].

### Adendo 9 — complemento 6 (08/12 ~17:00, orquestrador [Fable], pedido pelo Gustavo; registrado ANTES de rodar; limiares inalterados)

- **Pergunta.** O diagnóstico da v7/v7L vale só para o CALM-M? A mesma leitura (mesmo decoder, mesma receita da `v7L`, mesmo piso, mesmo teto, mesmos textos) é treinada sobre o h do **CALM-L** (d_h 1536) e do **CALM-XL** (d_h 2560). O tokenizer é idêntico nos três (md5 do `tokenizer.json` conferido).
- **Código.** `leitura_v7.carregar_fonte` aceita os braços `calm_l` e `calm_xl` (BaseCALM com o checkpoint L/XL); `treinar_v7 --braco calm_l|calm_xl`; `avaliar_v7`/`gerar_v7 --modelo-calm l|xl` (abortam se a leitura não for do braço correspondente). Nada muda para os braços existentes (teste na CPU com o CALM-L real: treino, avaliação, geração; e regressão do braço calm).
- **Itens.** `dec_leit7L_calm_xl` (+ retomadas) → `dec_aval_v7L_xl` → `dec_geracao_v7L_xl`; depois o mesmo para `_l`. Tetos da `v7L` (6000 passos / 170 min, parada por platô).
- **Leitura registrada.** F_L e F_XL contra F_M = 0,627 (`v7L`), nas mesmas réguas. "A escala conserta o h" se F_XL ≥ F_llama(longa) − 0,05; "a escala ajuda pouco" se F_XL − F_M < 0,05. Julgamento cego da geração: leitura sobre o h do XL × leitura sobre o h do M (`v7L`) e × `pythia_T1`.
- **Ressalva.** A projeção cresce com d_h (8,4 M → 12,6 M → 21 M parâmetros); como no braço `llama`, isso favorece levemente os modelos maiores.
- **Previsão (Fable).** F_L = 0,66 [0,63; 0,70]; F_XL = 0,70 [0,66; 0,75]; nenhum chega à Pythia-160m (0,775). Juiz: XL vence M em 0,65 [0,50; 0,80] e perde para a Pythia em ≥ 0,80.
