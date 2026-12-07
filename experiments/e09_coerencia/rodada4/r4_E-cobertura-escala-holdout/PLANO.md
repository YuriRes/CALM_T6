# r4_E-cobertura-escala-holdout — confirmação pré-registrada em posições novas: cobertura M < L < XL ≪ Pythia + lift geométrico no L

*Rodada 4 · ramo E · nível N1 (Spark: CALM M/L/XL; 3050: Pythia-410m e GPT-2-medium) + análise N0 · registrado em 07/12/2026
ANTES da fila. Junta r4_E-cobertura-escala-holdout com o r4_E-piso-escala-L (lacuna 2 da R3). Escolhas do implementador
marcadas "(impl.)".*

## Pergunta
O "tudo ou nada" (cobertura do bloco verdadeiro do CALM ≈ metade da Pythia com massa média parecida), achado em análise
exploratória das 1959 posições da R3 (r4_G), se confirma em posições NOVAS? E como cobertura e lift geométrico com controle
escalam de M para L para XL (o L nunca foi medido)?

## Hipótese
A cobertura com n igualado cresce com a escala, mas fica bem abaixo da de um LM discreto de 410M; a massa média não.
O lift geométrico com controle embaralhado cresce M < L < XL nas posições de marginal baixa.

## Previsões (registradas antes; transcritas do seletor)
1. Cobertura Pythia/XL ≥ 1,5 com IC por documento excluindo 1.
2. p_true médio Pythia/XL com IC contendo 1.
3. Cobertura M < L < XL, com XL/M ≥ 1,4.
4. Lift geométrico com controle M < L < XL nos estratos de Πc_k baixo, IC da razão excluindo 1.
5. Déficit de cobertura POR TOKEN maior em k = 1 do que em k = 4 (impl., definição abaixo).

## Posições (holdout)
`posicoes_wikitext(tokenizer, por_doc=10, semente=1)` modificado (impl.): por documento, permutação fixa
`default_rng(1 + d)` dos blocos 1..nb−1, **excluindo** as posições da R3 (`posicoes_wikitext(por_doc=32, semente=0)`),
primeiras 10 restantes → **610 posições** (61 docs × 10; o documento curto que na R3 só tinha 7 posições não sobra nenhuma;
o seletor pediu 600), todas disjuntas das 1959.
O arquivo `posicoes_holdout.json` (doc, j, bloco verdadeiro) foi gerado na CPU do Linux; seu sha256 está no próprio arquivo e
abaixo: `sha256 = 17e77e795a9f7440e512a44515d43e75fbf3080c30bd48820fbf7800793692ac`. Os dois scripts (Spark e 3050) regeneram as posições a partir do tokenizer e **abortam** se o hash não bater.

## Braços e medidas
- **Spark** (`rodar.py`): CALM M, L, XL em fp32, N = 2000 amostras da cabeça por posição, ruído uniforme do gerador cuda semeado
  em `doc` (idêntico entre M, L e XL: noise_size 64 nos três), argmax do decoder do AE. Por posição: acc_bloco (p_true),
  acc_tok por posição k, colisão conjunta c4, marginais c_k, c4 do braço "produto de marginais" (colunas embaralhadas,
  gerador semeado em 500000 + doc), nº de blocos distintos.
  Timebox 10 min (impl.: `--timebox-min 10`): cada modelo recebe (10 min − cargas)/3 para as posições; se estourar, corta
  POSIÇÕES (documentos em ordem fixa), nunca modelos; a análise usa a interseção.
- **3050** (`lm_ref.py`): Pythia-410m (contexto ≤ 512 tokens) e GPT-2-medium (≤ 256, como o GPT-2 da R3), 128 continuações
  T = 1 de 8 tokens, retokenizadas em 4 tokens Llama (amostrador_lm.py da R3, inalterado); n_validas, p̂(bloco), c4, c_k,
  c4 embaralhado e p̂ por token k.

## Métricas (fixadas antes)
- **Cobertura com n igualado** (igual ao r4_G): n = n_validas da Pythia; cov_Pythia = 1[≥1 acerto]; cov_CALM =
  1 − C(2000−K, n)/C(2000, n). Razões Pythia/XL, Pythia/L, Pythia/M, XL/L, L/M, XL/M (razão de médias).
  Repetida com n_validas ≥ 0,875·n (= 56/64 da R3; 112 com n = 128) (guarda registrada).
- **p_true médio**: razão de somas Pythia/XL (e GPT-2-medium/XL).
- **Lift geométrico com controle** (métrica pré-registrada da lacuna 2): por posição, G = (c4 + a)/(Πc_k + a) e
  G_emb = (c4_emb + a)/(Πc_k + a), com a = 1/(N(N−1)) (pseudo-contagem de um par; impl.). Lift com controle
  = exp(média por posição de log G − log G_emb) no estrato. Razões XL/M, L/M, XL/L desse lift.
  **Estratos de Πc_k** (do próprio modelo): baixo Πc_k ≤ 1e-6; médio 1e-6 < Πc_k ≤ 1e-4; alto > 1e-4 (impl.; o limiar 1e-4 é o
  usado na validação da R3). "Πc_k baixo" na previsão 4 = estratos baixo e médio juntos (Πc_k ≤ 1e-4), e cada um à parte.
  Atenção: o estrato é do PRÓPRIO modelo (cada modelo tem seu Πc_k); como sensibilidade, estrato fixado pelo Πc_k do M para os três.
- **Déficit de cobertura por token** (previsão 5, impl.): cov_tok_k(X) = P(≥1 acerto do token k em n amostras), via
  hipergeométrica com K_k = round(2000·acc_tok_k) para o CALM e empírica para a Pythia; déficit_k = cov_tok_k(Pythia) / cov_tok_k(XL).
  Previsão: déficit_1 > déficit_4 (diferença de log com IC excluindo 0).
- IC95%: bootstrap por documento (61 docs, 5000 réplicas, semente 0, percentil). Monotonicidade M < L < XL exige
  IC de L/M e de XL/L excluindo 1.

## Controles
Mesmas 610 posições, contexto e bloco verdadeiro para os 5 modelos; ruído do CALM semeado igual em M, L e XL, fp32 (regra da R3);
GPT-2-medium como segunda referência AR.

## Guardas
- Hash do arquivo de posições conferido nas duas máquinas (o JSON grava o hash usado).
- Análise com n_validas ≥ 0,875·n (112 de 128, equivalente aos 56 de 64 da R3) repetida; fração válida da Pythia ≥ 90%.
- Métrica e estratos fixados aqui antes de rodar.
- Timebox 10 min de Spark (corta posições, não modelos).

## Critério de promoção
Vira resultado confirmatório dos slides se Pythia/XL ≥ 1,5 com IC excluindo 1 e passar na validação adversarial.
Falsifica o achado se < 1,3 ou com IC contendo 1. "Dependência cresce com a escala" sustentada em 2 métricas se M < L < XL
(lift geométrico com controle) tiver IC excluindo 1 (L/M e XL/L).

## Custo
Spark: cargas M ~25 s, L ~40 s, XL ~60 s + 3 × ~1,5–2,5 min (R3: 1959 posições com métricas pesadas em ~8–11 min; aqui
610 posições e só decodificação) ≈ 7–9 min, timebox 10. 3050: R3 levou ~6,5 min por LM para 1959 × 64; aqui 610 × 128 ≈ 0,63×,
GPT-2-medium ~2–3× mais lento que o GPT-2 → ~10–14 min (acima dos ~5 min do seletor; dentro do timeout de 40 min).
Análise: CPU, < 1 min (`analisar.py`, depois de `bin/trazer.sh`).

## Correções do revisor (07/12, antes da fila; nenhum desfecho visto)
- rodar.py: o doc 28 não tem posições holdout (todas as suas 7 foram usadas na R3); o laço chamaria torch.cat([]) e
  derrubaria o item na Spark. Agora itens sem posições são pulados (hash e 610 posições inalterados).
- Timebox: o orçamento por modelo passa a ser dinâmico (o que sobrar de M vai para L e XL; total de 10 min inalterado),
  para reduzir o risco de o XL ser cortado. Orçamento de cada modelo gravado em meta.por_modelo.orcamento_s.
- Teste rápido refeito na CPU (M, 2 docs): 120 s, OK.
