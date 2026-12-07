# r5_G-pontuador-nativo — vazamento reverso medido no tokenizer nativo do CALM (Llama-3), sem retokenização

*Rodada 5 · ramo G · nível N1 · máquina Spark (GB10) · registrado em 07/12/2026 ANTES da fila. Escolhas do implementador marcadas "(impl.)".*

## Pergunta
O −20,4 nats/bloco da R4 usa a Pythia-1b, que retokeniza o texto do CALM (tokenizer Llama-3, 128k) no tokenizer GPT-NeoX. Blocos com
espaço inicial, bytes parciais ou junções raras podem virar sequências raras no NeoX e inflar a NLL do CALM. Um LM AR com o tokenizer do
CALM pontua os ids diretamente.

## LM nativo (impl.)
`unsloth/Llama-3.2-1B`, revisão `9535bd9b1d1dea6acafbdc4813b728796aeb28da` (espelho aberto, não exige token; o `meta-llama/Llama-3.2-1B`
dá 401 sem token e a Spark não tem `hf_token`). Conferido no Linux em 07/12: `vocab` e `merges` do `tokenizer.json` **idênticos** aos do
CALM-M (128000 tokens; merges iguais após normalizar o formato), mesmo pré-tokenizador. Uso o **tokenizer do CALM** e só os pesos do
espelho, então os ids são exatamente os do CALM (o tokenizer.json do espelho tem merges no formato novo, que o tokenizers 0.19 da Spark
pode não ler). Pesos em fp32 na Spark.

## Desenho
- **Posições**: as 500 de `posicoes_c.json` da R4 (sha256 `5cd94ef8…`, conferido contra o JSON do CALM); principal = estrato aberto
  (298 com Pythia válida na R4), secundárias intermediário/topo.
- **Amostras do CALM**: as SALVAS da R4 (`r4_C-vazamento-reverso_calm.json`, 64 por posição, XL e M, ids Llama).
- **Amostras da Pythia-410m**: a R4 não salvou as amostras por posição; regero com o mesmo código (`amostrador_lm`, T = 1, ctx ≤ 512,
  64 continuações de 8 tokens, semente 4243, retokenizadas em 4 ids Llama). São outras amostras do mesmo processo (GPU diferente);
  as inválidas são contadas. Ou seja, o texto da Pythia é retokenizado para Llama-3 (direção simétrica), como pedido.
- **Bloco verdadeiro**: âncora nas duas escalas.
- **Pontuadores** (mesmos blocos nos dois):
  1. Pythia-1b fp16, idêntico à R4 (`pontuar_blocos`: contexto = texto do prefixo tokenizado pela Pythia com BOS, últimos 256; bloco
     tokenizado à parte).
  2. Nativo: log p = Σ_k log p_Llama(id_k | ids do prefixo do CALM, id_<k), contexto = BOS 128000 + os ids Llama do documento até o bloco (os ids do CALM
     não começam com BOS; o Llama-3 espera BOS; ≤ 1021 tokens), cache KV do prefixo replicado por lote; validação contra o forward completo em 8 blocos (max |Δ log p| gravado,
     tolerância 1e-2 nats).
  Blocos com id especial (≥ 128000) ou texto vazio saem dos dois pontuadores (contados).
- **Métrica principal**: por posição, mediana do log p sobre as amostras válidas (≥ 8); gap = mediana_XL − mediana_Pythia; média das
  diferenças nas posições abertas, IC95% por bootstrap por documento (B = 5000, semente 0) — sob o nativo e, como réplica, sob a Pythia-1b.
  Reporto também por token Llama (÷4) e a mediana das diferenças.
- **"IC excluindo 0 em ≥ 95% das posições"** (impl.): por posição, bootstrap das amostras (1000 réplicas, reamostrando XL e Pythia
  separadamente) da diferença das medianas; fração das abertas com IC95% inteiro < 0.

## Previsões (transcritas do seletor)
- Gap XL − Pythia sob o nativo ≤ −15 nats/bloco (≥ 75% do −20,4), IC excluindo 0, com IC por posição excluindo 0 em ≥ 95% das abertas.
- **Falsifica** ("artefato de retokenização") se |gap| < 10 nats.

## Controles e guardas
- Mesmas posições e as amostras do CALM salvas da R4; os dois pontuadores veem exatamente os mesmos blocos.
- **Sanidade de escala**: o nativo dá ao bloco verdadeiro log p dentro de ±3 nats do da Pythia-1b (mediana por posição das diferenças;
  reporto também a fração das posições dentro de ±3).
- **Bytes parciais**: fração de blocos cujo texto decodificado contém U+FFFD, por gerador. **Canonicidade**: fração de blocos cujos 4 ids
  são a tokenização canônica do próprio texto (tl(texto) == ids), por gerador.
- sha256 das posições igual ao do JSON do CALM; réplica sob a Pythia-1b deve reproduzir a R4 (−20,4 [−21,0; −19,7]) dentro de ±2 nats.
- Antes de qualquer conta, `snapshot_download` dos três checkpoints no **nó de computação** (o item aborta com mensagem clara se não
  baixar; nunca Python no login).

## Critério de promoção (instrumento)
Gap nativo ≤ −15 com IC < 0 → a frase dos slides ganha um segundo pontuador. |gap| < 10 → o slide ganha ressalva obrigatória
("depende da retokenização"). Entre os dois: registrar o tamanho e citar os dois números.

## Subproduto
O JSON grava o log p por amostra (Pythia-1b e nativo) da Pythia-410m e do XL por posição — habilita o placebo A × B do
r5_C-perfil-vazamento-N0 (`analisar.py --nativo`).

## Custo
Spark: downloads (~2 GB Pythia-1b + 2,5 GB Llama), Pythia-410m 500 × 64 amostras (~1,5 min), Pythia-1b (~1 min), nativo (~1–2 min). ~6 min.
