# A-fase-grade: a fase da grade de 4 tokens muda a verossimilhança do humano e o viés de ' the'?

*Rodada 2 do laço. Ramo A (entrada/dados), nível N1, só CALM-M. Registrado em 06/12/2026, antes de executar.*

## Pergunta
A posição da continuação em relação à grade de blocos de 4 tokens importa? Na rodada 1, o viés
P(' the' | pos4) = 0,285 (contra 0,07–0,11 nas outras posições) sugere que a cabeça aprendeu uma estatística
dependente da posição na grade.

## Hipótese
**Nula (a esperada)**: a fase não importa.

## Previsão (numérica)
- **Nula**: |Δ PLL_RB(fase k − fase 0)| < 0,05 nat/tok, com IC95% contendo 0, para k = 1, 2 e 3.
- **Alternativa "fase importa"**: em alguma fase,
  - |Δ| ≥ 0,1 nat/tok com IC excluindo 0, ou
  - P(' the' na pos4) muda ≥ 0,1 entre fases.

## Métrica principal
Diferença pareada de PLL Rao-Blackwell por token, fase k − fase 0, com IC95% por bootstrap sobre documentos.
É medida nos MESMOS 64 tokens humanos, doc[128..191], que formam a interseção pontuada em todas as fases.

## Desenho e controle
- **Documentos**: 20 do WikiText-103 teste (0, 3, …, 57: os da rodada 1).
- **Fase k**: seq_k = [BOS] + doc[1+k : 192+k], 192 tokens. O contexto perde k tokens no início e o BOS
  fica. O token doc[j] cai no bloco (j − k)//4, posição (j − k) % 4.
- **Pontuação**: blocos 31..47, que cobrem doc[124+k .. 191+k]. Só entram na métrica os tokens doc[128..191].
- **Ruído**: mesmo N=2000 e mesmo tensor de ruído por índice de bloco em todas as fases (números aleatórios
  comuns).
- **Estimador**: RB, a mesma implementação do G-busca-x-modelo-v2 (`rb_comum.py`).
- **Secundárias, por posição no bloco e por fase**:
  - probabilidade média (RB) de ' the';
  - frequência de argmax de ' the' nas amostras;
  - frequência de ' the' no texto humano (o lado dos dados);
  - PLL por posição no bloco.

## Guardas
- humano(S) − humano(S') na fase 0, com IC contendo 0.
- Mesmo número de tokens pontuados em todas as fases (64).
- Fração de tokens com p̂_RB < 1/(2N) ≤ 10%.

## Critério de promoção
Promove (vira convenção de fase e hipótese de N2 em L/XL) se alguma fase tiver |Δ| ≥ 0,1 nat/tok com IC
excluindo 0 e as guardas passarem. Uma mudança ≥ 0,1 em P(' the' | pos4) é registrada como "fase importa"
para o viés, mas sozinha não promove.

## Custo
20 docs × 5 pontuações (4 fases + S') × 17 blocos × N=2000, a ~1,2 s cada: ~2 min, mais 30 s de carga.
**Total ≈ 3 min.**

## Dependências
Usa o estimador RB do G-busca-x-modelo-v2, copiado em `rb_comum.py`. É um item de fila separado e pode rodar
logo depois do G-v2 M.


## Nota do revisor (rodada 2, antes da fila)
- O "RB" estima E_z[softmax(decoder(z))[t]] (suavizado), não a probabilidade sob a geração por argmax. A métrica é
  pareada entre fases com o mesmo ruído, então isso não enviesa Δ, mas o valor absoluto não é a PLL do gerador.
- Viés de  the: em teacher forcing os valores ficam em ~0,08–0,10, então o critério "muda ≥ 0,1" quase não tem como
  disparar. Relatar também P_RB( the | pos) − freq( the | pos no humano) por fase (os dois já vão no JSON).
- Guarda do piso (≤ 10%) deve falhar pela mesma razão do G-v2. Sem ela, "promove" fica falso mesmo com efeito; a
  leitura (nula / fase importa) continua válida.
