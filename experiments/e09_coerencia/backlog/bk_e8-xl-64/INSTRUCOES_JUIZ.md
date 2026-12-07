# Instruções ao juiz (lote bk_e8-xl-64)

Para cada item: um trecho inicial (prompt) e duas continuações, A e B. Escolha a continuação mais COERENTE como continuação do prompt (sentido, consistência de fatos e de tema, gramática).

- Responda `A`, `B` ou `empate`. Se as duas forem incoerentes (nenhuma faz sentido), responda `empate`: NÃO desempate por "repete menos", comprimento, números ou pontuação.
- Dê a coerência de CADA texto, de 1 a 5 (1 = sem sentido, 3 = frases com sentido local mas sem fio, 5 = fluente e coerente como texto humano): `coerencia_A` e `coerencia_B`.
- Marque `loop: true` se algum dos textos repetir trechos literalmente.
- Formato por item: {"id": ..., "escolha": "A"|"B"|"empate", "coerencia_A": 1-5, "coerencia_B": 1-5, "loop": bool, "motivo": "<= 12 palavras"}
- Julgue cada item de forma independente. Não há informação sobre a origem dos textos.
