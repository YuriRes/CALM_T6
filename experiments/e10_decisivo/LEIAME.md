# decisivo — código e linhas de fila (implementador principal, 07/12/2026)

Plano: `PLANO.md` (com o Adendo 1, registrado antes do código). Arquivos:
- `leitura.py` — leitura discreta AR (6 camadas, d=512, 4 prefixos, embeddings atados; `sem_h` = piso).
- `comum.py` — backbones congelados (CALM-M via `calm_t6`, Pythia-410m), h por bloco, KV cache, inédito, bytes, bootstrap.
- `dados.py` (dec_dados), `smoke.py` (dec_smoke, portão), `treinar.py` (dec_treino_*/dec_semh_*), `avaliar.py` (dec_aval/dec_aval_semh), `gerar.py` (dec_geracao).
- `g3_comum.py` — cópia da rodada 2 (amostragem oficial da cabeça + decoder).
Inédito: `dados_ineditos/textos.jsonl` (+ `manifesto.json`, `prompts.json`), preparado pelo outro agente.

Teste rápido (Linux, CPU, `--rapido`): todas as etapas rodaram em `_saida_teste/` (dados 4 s, smoke 3 min, treino/retomada, avaliação 4 min, geração 45 s).

## Linhas da fila da Spark (nesta ordem; `$SAIDA` = saidas/calm-fila)
Ver a resposta do implementador (mesmo texto). Os itens `_2` são no-op se o `_1` completou; se o `_1` parou por timebox ou caiu, retomam do checkpoint em `$SAIDA/dec_ckpt/`.
Se o portão do smoke fechar, os treinos saem com código 3; o orquestrador pode rodar com `--forcar` só por decisão registrada.
Depois do `dec_aval` (e do `dec_aval_semh`), `$SAIDA/dec_ckpt/` e `$SAIDA/dec_dados/` (~1,4 GB) podem ser apagados.

## Revisor de justiça (Adendo 2 do PLANO)
- avaliar.py: + sensibilidade por fonte do inédito e "sem_wikipedia_2026" (resumo: R_sem_wikipedia_2026, C_sem_wikipedia_2026).
- analise_curvas.py (CPU, Linux): trajetória R_val(t) a partir de dec_treino_{calm,pythia}.json; critério de estabilidade do Adendo 2 item 4.
- Linha nova (portão de C antes do braço CALM): dec_aval_pythia (ver resposta do revisor).

## Revisão de código (revisor, 07/12/2026)
Correções pequenas aplicadas (originais em `_saida_teste/*.antes_revisor`; teste em `_saida_teste/teste_revisor.py`):
1. `avaliar.py`: BPB agora sobre EXATAMENTE o mesmo trecho em todos os modelos: prefixo comum de ~64 bytes (contexto,
   não pontuado) + trecho tokenizado à parte (começa em espaço); enchimento até múltiplo de 4 depois dos tokens reais
   (NLL real inalterada, testado = 0); bytes = len(trecho) idêntico entre modelos, conferido com o decode
   (`guarda_mesmo_trecho`); segmentos que passariam de 2048 tokens são cortados no mesmo ponto (no inédito/WikiText
   reais: 0 cortes, máx. 1644 tokens). Antes, cada modelo pulava seus próprios 3 primeiros tokens e cortava o fim no
   múltiplo de 4 do próprio tokenizer (trechos diferentes em ~12–20 bytes por segmento).
2. `leitura.py`: leitura final salva em fp32 (antes bf16, o que mudaria a NLL avaliada em relação à validação do treino);
   `carregar_pequeno` aceita os dois formatos. $SAIDA cresce ~0,5 GB (CALM 350 MB, Pythia 190 MB; +0,5 GB com os pisos).
3. `smoke.py`: portão de paridade exige fp32 exato; em bf16 o limite passou de 1% para 5% (o 1% nunca foi medido: na
   CPU o autocast é desligado). O JSON registra `passa_bf16_1pct_plano` para o orquestrador.

## v3 — âncora no vocabulário (Adendo 4 do PLANO, 07/12/2026)
Arquivos novos (os v2 continuam intactos e são os que os itens `_v2` usam):
- `leitura_v3.py`: `LeituraAncorada(Leitura)`, que usa a E congelada do backbone (Pythia: embed_in/embed_out; CALM: embed_tokens) com W_up/W_down treináveis. `criar(base, ...)`, `salvar_pequeno` (sem E) e `carregar_pequeno(caminho, dev, base)`.
- `treinar_v3.py`, `avaliar_v3.py`, `gerar_v3.py`: cópias dos v2 que trocam só a leitura, os checkpoints (`dec_{base}_v3.pt`) e os rótulos.
- Linhas de fila: `fila_dec_v3.txt`, na ordem. Teste e diagnósticos: `_saida_teste/v3/`, com unitário, treino com retomada, aval só da Pythia, aval completa e geração na CPU, mais o diagnóstico de posto 512.
- `analise_curvas.py` serve para a v3 sem mudança: `--calm dec_treino_calm_v3.json --pythia dec_treino_pythia_v3.json`.

## v4 — sondas lineares por posição (Adendo 5 do PLANO, 07/12/2026)
Arquivos novos (v2/v3 intactos; `avaliar_v4.py` só IMPORTA funções de trecho de `avaliar_v3.py`):
- `sonda_v4.py` — `Sonda`: logits_k = s·E(A_k h + b_k), k=1..4, E congelada do backbone (Pythia `embed_out`, CALM `embed_tokens`), s = 1, init A=I, b=0; treino com pré-condicionamento diagonal (A = W·diag(1/σ), b = c − Aμ), .pt com A, b efetivos (final + melhor ponto de validação por k).
- `treinar_v4.py` — `dec_sonda_{pythia,calm}_v4`: N=700, lote 8, lr 3e-3 → 1e-4 (cosseno), wd 0; validação fp32 em 64 seqs a cada 10%; checa a identidade Pythia no passo 0; timebox 24 min com retomada (rodar a MESMA linha de novo).
- `avaliar_v4.py` — `dec_aval_v4`: bits por k (CALM sonda, Pythia sonda, Pythia sonda passo 0, Pythia-410m), bits por byte por k, BPB do bloco, Δ_k com IC por documento, controle positivo (k=1 ≤ Pythia + 0,05) e veredito A/B/intermediário do Adendo 5 (campo `decisao`).
- Linhas de fila: `fila_dec_v4.txt` (ordem: pythia → calm → aval). Saídas `$SAIDA/dec_sonda_{pythia,calm}_v4.{json,pt}`, `$SAIDA/dec_aval_v4.json`; retomada em `$SAIDA/dec_ckpt_v4/`.
- Teste rápido (CPU, `--rapido`, `_saida_teste/v4/cpu/`): treino Pythia com timebox + retomada, CALM, avaliação; identidade Pythia exata (Δ = 0,0 no treino e no pipeline de avaliação); 0 divergências de trecho. Diagnósticos N0: `_saida_teste/v4/diag_init.json`, `diag_lr*.log`.
- Revisor v4: `avaliar_v4.py` agora grava em `decisao` os campos `fragil`, `auxiliar_diverge`, `guarda_convergencia` (dos dois braços), `ressalva_limite_superior` e `ressalva_pythia_subtreino` (nota do revisor no fim do Adendo 5). Os originais estão em `_saida_teste/v4/revisor/*.antes_revisor`; o teste está em `_saida_teste/v4/revisor/` (teste_revisor.py: identidade max |Δ| = 0,0; trechos.py: 141 + 257 segmentos com bytes idênticos aos de dec_aval_v3.json).

## v4b — melhor camada de cada modelo + linha de base de embeddings (Adendo 6 do PLANO, 07/12/2026)
Arquivos novos (v2/v3/v4 intactos; a v4b só IMPORTA `sonda_v4`, `treinar_v4`, `avaliar_v3`, `avaliar_v4` e LÊ as saídas da v4):
- `sonda_v4b.py`: fontes de estado para a MESMA `sonda_v4.Sonda`.
  - Camadas c4/c8/c12 do CALM-M (16 camadas) e c6/c12/c18 da Pythia-410m (24), com a norma final do próprio modelo antes da sonda, num único forward (`output_hidden_states`).
  - Linha de base `emb4`/`emb8`: a média dos embeddings de entrada dos últimos 4/8 tokens, sem transformer.
  - `.pt` com o melhor ponto de validação por (fonte, k).
- `treinar_v4b.py --modo camadas|emb --base calm|pythia|calm,pythia`: receita da v4 (N 700, lote 8, lr 3e-3 → 1e-4, pré-condicionamento por fonte, validação nas 64 seqs).
  - Confere a paridade da última camada com o h da v4 (max |Δ| = 0,0 na CPU, nos dois modelos).
  - Timebox de 23 min com retomada (rodar a MESMA linha; base completa é pulada). Checkpoints em `$SAIDA/dec_ckpt_v4b/`.
- `avaliar_v4b.py --dir "$SAIDA"`: mesmos trechos e bytes da v3/v4.
  - Importa `calm_sonda`/`pythia_sonda`/`pythia410m` de `dec_aval_v4.json` como `calm_c16`/`pythia_c24`/`pythia410m`, com conferência de doc e bytes por segmento. Sem o JSON, pontua o `.pt` da v4 (fallback testado: idêntico, Δ = 0,0).
  - Escolhe a melhor camada por (modelo, k) na VALIDAÇÃO do Pile (JSONs v4b + `dec_sonda_*_v4.json`).
  - Calcula o veredito A/B do Adendo 5 com essa camada, o ganho sobre a linha de base (emb4/emb8) por camada, a diferença de ganhos, o oráculo descritivo e a sensibilidade (WikiText, sem `wikipedia_2026`).
- Linhas de fila: `fila_dec_v4b.txt`, na ordem: pythia → pythia_r2 → calm → calm_r2 → calm_r3 → base_emb → base_emb_r2 → aval. O `dec_aval_v4b` vai DEPOIS do `dec_aval_v4`. Os `_r2`/`_r3` são no-op se o item anterior completou (o `calm_r3` foi acrescentado pelo revisor v4b: a sonda do CALM sobre 3 camadas, com vocabulário de 128k, pode passar de 2 × 23 min). Revisão v4b: `_saida_teste/v4b/revisor/` (teste_revisor.py: camadas = saída do bloco N + norma final conferidas por hook, Δ = 0; fontes causais, sem vazamento; emb_media = média manual).
- Teste rápido (CPU, `--rapido`): `_saida_teste/v4b/cpu/` (`rodar_teste.sh`, logs `*_cam*.log`, `emb_*.log`, `aval_*.log`). Cobriu treino com timebox e retomada no meio da base (Pythia), base pulada por timebox (emb) e avaliação com a v4 importada e com o fallback.

## v6 — âncora treinável (Adendo 8 do PLANO, 08/12/2026)
Arquivos novos (v2–v5 intactos; `sonda_v6` só IMPORTA `matriz_vocab` de `sonda_v4`; `avaliar_v6` importa as funções de trecho de `avaliar_v3`):
- `sonda_v6.py`: `SondaV6`, que é a sonda v4 com E = `nn.Parameter` fp32. A init é uma cópia da âncora (Pythia `embed_out`, CALM `embed_tokens`). `.pt` com `E_por_passo` e `melhor.E_passo_por_k`. O `carregar_pequeno` monta `E_por_k`, ou seja, a E do melhor ponto de cada k (passo 0 = âncora).
- `treinar_v6.py`: cópia de `treinar_v4.py` com um grupo do AdamW para E (`--lr-E`, pico 3e-4, mesma forma de cronograma). Também guarda as E referidas pelo melhor por k (`E_snap`, vai no ckpt), registra `deriva_E` a cada validação e faz o hash da âncora original.
- `avaliar_v6.py`: cópia de `avaliar_v4.py` mais `--comparar-com dec_aval_v5.json`, que grava ganhos v5→v6 por braço e k, Δ v6 − v5 e a diferença de ganhos com IC pareado por documento (`decisao.comparacao_v5`).
- Fila: `fila_dec_v6.txt` (pythia ×8 → calm ×8 → aval). Retomada em `$SAIDA/dec_ckpt_v6/`.
- Tendência v4→v5 (N0): `analise_tendencia_v4_v5.{py,json,md}`.
- Testes na CPU (`_saida_teste/v6/`):
  - `cpu/rodar_teste.sh`: Pythia com timebox e retomada, CALM, avaliação com comparação.
  - `cpu/teste_carga_v6.json`: a E treinada é usada e reproduz a validação com dif. 0,0.
  - `diag_lrE_calm.{log,json}`: escolha do lr de E.

## v7 — leitura com decoder pré-treinado (Adendo 9 do PLANO e complemento, 08/12/2026)
Arquivos novos (v2–v6 intactos; a v7 só IMPORTA `comum`, `leitura.amostrar_logits`, as funções de trecho e de BrierLM de `avaliar_v3` e `ids_prompt`/`metricas`/`gerar_blocos` de `gerar_v3`):
- `leitura_v7.py`: `LeituraV7` = Llama-3.2-1B congelado (`unsloth/Llama-3.2-1B`, revisão `9535bd9b…`, do cache HF; mesma correção de `rope_scaling` do r5_G) + LoRA próprio r 16, α 32 em `q_proj`/`v_proj` + `LayerNorm(h)` → `Linear(d_h → 4×2048)`. Sequência por bloco `[p1..p4, e(x1), e(x2), e(x3)]`, saídas pelo unembedding do Llama. `FonteLlama` (braço `llama` e teto), `carregar_fonte`, `salvar_pequeno`/`carregar_pequeno` (.pt de ~40–80 MB só com os pesos treináveis, `melhor` e `final`). `--rapido` = decoder minúsculo ALEATÓRIO (só testa o código).
- `treinar_v7.py --braco calm|semh|llama`: lote 2 seqs × 511 blocos, AdamW lr 2e-4 (LoRA e projeção), aquecimento de 100 passos, lr constante; validação (64 seqs) a cada 250 passos; **parada por platô** (melhora < 0,03 bit/token nas 3 últimas validações), teto de 2000 passos ou de 70 min de GPU; depois 250 passos de resfriamento. O JSON grava `parada` (`plato`, `teto_passos`, `teto_tempo`), `segundos_por_passo`, `execucoes[].memoria_pico_gb`. Timebox de 24 min com retomada (rodar a MESMA linha); checkpoints em `$SAIDA/dec_ckpt_v7/`.
- `avaliar_v7.py`: mesmos trechos e bytes da v3. Modelos `calm_v7`, `calm_v7_embaralhado` (sanidade), `semh_v7` (piso), `llama_completo` (teto), `llama_v7` (se `--leitura-llama`), mais as réguas de `--anterior dec_aval_v3.json`. Campos principais: `resumo` (BPB, bits por k, F), `decisao` (F_calm, IC, classe, fronteira, frágil, sanidades, comparação com F_llama, parada dos treinos, `veredito`), `por_conjunto[..].F`, `F_por_k`, `diferencas`. `--brier` calcula o BrierLM da leitura DEPOIS de gravar o JSON principal e não derruba o item se falhar.
- `gerar_v7.py`: braços `calm_leitura7_T1` e `calm_leitura7_p09`, mesmos 64 prompts, sementes e truncagem do `gerar_v3`; `cego` com códigos `V1`/`V2` e `_chave`. `calm_oficial_T1` e `pythia_T1` vêm de `dec_geracao_v3.json` (mesmo `prompt_id`).
- Fila: `fila_dec_v7.txt` (19 linhas), na ordem: `dec_leit7_calm` (+ `_r2`..`_r5`) → `dec_geracao_v7` → `dec_leit7_semh` (+ `_r2`..`_r5`) → `dec_aval_v7` (**resultado principal: F_calm**, com BrierLM) → `dec_leit7_llama` (+ `_r2`..`_r6`) → `dec_aval_v7_llama` (tudo de novo + F_llama). Os `_rN` são no-op (segundos) se o braço já completou. Se o tempo apertar, as 7 últimas linhas (braço `llama`) podem ficar de fora sem afetar o resultado principal.
- Saídas: `$SAIDA/dec_leit7_{calm,semh,llama}.{json,pt}`, `dec_geracao_v7.json`, `dec_aval_v7.json`, `dec_aval_v7_llama.json`. `$SAIDA/dec_dados/` e `$SAIDA/dec_aval_v3.json` precisam existir.
- Olhar no primeiro item: no log, `s/passo` (estimado 2,2 [1,4; 3,3]) e, no JSON, `execucoes[0].memoria_pico_gb` (estimado ~26 GB). Se o passo passar de ~3,5 s, o braço para por `teto_tempo` antes dos 2000 passos (previsto e registrado).
- Testes (`_saida_teste/v7/`): `conferir_llama` (vocabulário e teto em 3 docs), `teste_unit_v7` (Llama real, CPU), `diag_lr_v7*` (lr, 3050), `cpu/` e `gpu/` (encanamento completo com decoder minúsculo: retomada, três paradas, avaliação, BrierLM, geração), `real/` (ponta a ponta com o Llama real na CPU, sequências curtas).
