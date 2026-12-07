# r5_B-quase-acerto-hamming — as amostras erram 1 token (decoder) ou o bloco inteiro (salada)?

*Rodada 5 · ramo B · nível N0 (CPU do Linux, 0 GPU) · registrado em 07/12/2026 ANTES de rodar.
Escolhas do implementador marcadas "(impl.)".*

## Pergunta
Se o vazamento vem de uma nuvem da cabeça que cruza a margem do decoder por posição (raio 9,2 > 7,7, r4_B-saida-ae),
as amostras devem cair com frequência a distância de Hamming 1 do bloco verdadeiro, acima do que o produto das
marginais por posição prevê, com o token errado concentrado na posição de menor margem (k=4). Se for salada global,
H ≥ 3 domina e H = 1 fica no nível da independência.

## Dados (sem GPU)
- Amostras: `_spark/calm-fila/r4_C-vazamento-reverso_calm.json` — 64 blocos decodificados (argmax do decoder) da cabeça
  oficial do CALM-M e do CALM-XL, fp32, nas mesmas 500 posições (estratos pelo c4 do XL: 300 abertas, 100
  intermediárias, 100 topo), mesmo ruído para M e XL.
- Blocos verdadeiros: regenerados com `posicoes_c.carregar_conferido` (cópia), que confere bloco a bloco e o sha256;
  o sha256 tem de ser igual ao `config.sha256_posicoes` do JSON da Spark (senão aborta).

## Métricas
Por posição, sobre as amostras válidas: a_k = fração com token k correto; H = nº de posições erradas.
- P_obs(H=1) = fração de amostras com H=1; P_ind(H=1) = Σ_k (1−a_k) ∏_{j≠k} a_j (mesmas amostras).
- **E1 = Σ_pos P_obs(H=1) / Σ_pos P_ind(H=1)** por estrato e modelo (impl.: razão de somas; a razão por posição é
  instável quando P_ind≈0). IC95% por bootstrap por documento (5.000 réplicas, semente 0).
- Também: P(H=h) para h=0..4 observado e sob independência (convolução das Bernoulli com p=a_k); fração de casos H=1
  com o erro em k=1..4, contra a fração esperada sob independência; diferença pareada E1_XL − E1_M (bootstrap por doc).
- **Nulo por permutação por coluna** (impl.: 50 permutações, `default_rng(1)`): embaralha cada coluna k das amostras de
  forma independente dentro da posição; E1_perm ≈ 1 por construção (confere o estimador).

## Previsões (registradas)
- **"Dispersão + decoder"**: E1 ≥ 1,5 com IC excluindo 1 nos estratos topo e intermediário, e erro em k=4 em ≥ 40% dos
  casos H=1.
- **"Salada"**: E1 em [0,8; 1,2] e P(H≥3) ≥ 0,8 no estrato aberto.
- Senão: "intermediário".
- Nota (registrada antes): no estrato aberto a_k é pequeno e P_ind(H=1) fica perto de 0, então E1 lá tem pouco poder;
  a previsão de salada se apoia sobretudo em P(H≥3).

## Controles e guardas
- sha256 das posições conferido (Linux × Spark).
- acc_tok recalculado nas 64 amostras comparado com o acc_tok com N=2000 já salvo na MESMA posição: r3_E-escala-cabeca-XL
  (XL) e r3_C-calibracao-orcamento-M (M). (Correção do registro: o r4_E-cobertura usa 610 posições novas, sem posição em
  comum com estas 500; por isso a conferência é contra o r3, de onde as 500 foram sorteadas.) Critério: correlação de
  Pearson ≥ 0,9 e |média da diferença| ≤ 0,01 (ruído binomial de 64 amostras); bloco verdadeiro igual ao `bloco_verdadeiro`
  do r3 em 100% das posições.
- Descartes (impl.): amostras com id ≥ 128000 saem (fração reportada); posições cujo bloco verdadeiro tem id especial ou
  palavra completa fora do léxico (/usr/share/dict/american-english ∪ vocabulário do WikiText-103 teste, mesma regra
  `palavras_completas` do r4_C) saem e a fração descartada é reportada; também reporto E1 sem esse descarte.
- Pareamento M × XL nas mesmas posições.

## Critério de promoção
Diagnóstico. Escolhe a previsão registrada do r5_B-cabeca-vs-decoder antes que ele rode. Promove como evidência de
mecanismo se E1 ≥ 1,5 com IC > 1 em 2 estratos e nos 2 modelos.

## Custo
CPU, < 1 min. 0 GPU.
