# r4_A-fronteira-palavra — desempenho e cobertura por fronteira de palavra, artefato do WikiText e dígito

*Rodada 4 · ramo A (reabertura só em N0, lacuna 7 da R3) · nível N0 (CPU do Linux, JSONs da R3) · registrado em 07/12/2026
ANTES de calcular os desfechos por estrato. Junta r4_A-fronteira-palavra e r4_A-fronteira-cobertura. Escolhas do
implementador marcadas "(impl.)".*

## Pergunta
A grade fixa de 4 tokens corta palavras. O "tudo ou nada" (cobertura do CALM ≪ Pythia com massa média parecida) se
concentra nos blocos que começam no meio de palavra, ou nos artefatos do WikiText (' @-@ ', '<unk>', dígitos)?
Terminar no meio de palavra prejudica o bloco seguinte?

## Dados
Os mesmos do r4_G (1959 posições, 62 docs): M (`r3_C-calibracao-orcamento-M.json`), XL (`r3_E-escala-cabeca-XL.json`),
Pythia-410m e GPT-2 (`r3_E-escala-cabeca-XL_lm.json`). Os ids de cada documento são reconstruídos com o tokenizer Llama do
CALM (posicoes_wikitext, por_doc 32, semente 0) e **conferidos** contra o `bloco_verdadeiro` salvo (guarda: 1959/1959).

## Estratos (só pelo texto verdadeiro, antes dos desfechos)
Seja t(i) a string do token Llama i (byte-level, 'Ġ' = espaço, 'Ċ' = nova linha).
- **meio_inicio** (bloco começa no meio de palavra): t(4j) não começa com 'Ġ'/'Ċ', o 1º caractere de t(4j) é alfanumérico
  e o último caractere de t(4j−1) é alfanumérico. Complemento = **fronteira_inicio**.
- **meio_fim** (bloco termina no meio de palavra): o mesmo critério aplicado ao par (t(4j+3), t(4j+4)); posições sem
  token 4j+4 ficam fora.
- **artefato**: o texto do bloco contém '@' (' @-@ ', ' @,@ ', ' @.@ ') ou '<unk>' — reportado à parte.
- **digito_inicio**: 1º caractere não-espaço do bloco é dígito; **digito_fim**: último caractere do bloco é dígito — à parte.

## Desfechos
p_true (acc_bloco do CALM, p_hat dos LMs) para M, XL, Pythia, GPT-2 (impl.: o JSON da R3 não guarda a NLL dos 4 tokens
do GPT-2; o p_hat do GPT-2 nas mesmas posições faz o papel da referência AR no estrato). Cobertura com n igualado à Pythia
(mesma definição do r4_G: cov_Pythia = 1[≥1 acerto em n_validas]; cov_CALM = 1 − C(2000−K, n)/C(2000, n)).

## Previsões (transcritas do seletor)
P1. Começar no meio de palavra AUMENTA a acc_bloco: razão meio/fronteira ≥ 1,5 (impl.: no XL principal, M reportado).
P2. Terminar no meio de palavra reduz a acc do bloco seguinte em ≥ 20% relativo, IC por documento excluindo 0.
    **Nota registrada (impl.)**: em teacher forcing, "o bloco j termina no meio" ⇔ "o bloco j+1 começa no meio"; o contraste
    literal de P2 é o MESMO contraste de P1 com sinal oposto, então P1 e P2 são mutuamente exclusivas aqui. Reporto:
    P2-literal = razão acc(meio_inicio)/acc(fronteira_inicio) ≤ 0,8; e P2-próprio (impl.) = acc do PRÓPRIO bloco que termina
    no meio contra o que termina na fronteira (razão ≤ 0,8, IC < 1). O efeito em geração livre (erro propagado) não é
    mensurável sem GPU.
P3. Razão de razões [cobertura Pythia/XL | meio_inicio] / [cobertura Pythia/XL | fronteira_inicio] ≥ 1,5, IC excluindo 1.
P4. XL/M (cobertura e p_true) no estrato meio_inicio ≥ 0,9 (não piora com a escala).

## Métrica principal
Razão de razões P3, e o contraste de P2, com bootstrap por documento (62 docs, 5000 réplicas, semente 0, percentil).
As razões são razões de somas no estrato; o bootstrap reamostra documentos inteiros (o pareamento por documento vem
de cada réplica usar os mesmos documentos para os dois estratos).

## Controles e guardas
- Mesmas posições e modelos. GPT-2 no mesmo estrato. Artefato e dígito reportados à parte.
- A validade da retokenização da Pythia é menor no meio de palavra (77% na R3): análise com n igualado a n_validas e
  repetida com n_validas ≥ 56. Fração válida por estrato reportada.
- ids reconstruídos conferidos contra os salvos.

## Critério de promoção
Positivo (P3 com IC excluindo 1 e P4 ≥ 0,9) → propõe para a R5 um N1 de prompt e corte alinhados à palavra.
Negativo → o ramo A sai da carteira com evidência.

## Custo
CPU, < 2 min.
