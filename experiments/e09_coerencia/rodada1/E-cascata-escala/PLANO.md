# E-cascata-escala — a cabeça se espalha mais no contexto que ela mesma gerou, e menos no XL?

*Rodada 1 do laço · ramo E (backbone/escala) · nível N1 · registrado em 06/12/2026, antes de qualquer execução.*

## Pergunta
Ao longo da geração, a distribuição da cabeça fica mais espalhada quando o contexto é o texto gerado pelo
próprio modelo do que quando é texto humano (exposure bias / cascata)? E esse efeito diminui no XL?

## Hipótese
Em TF o backbone vê texto humano; na geração vê os próprios blocos. Se a cascata for o mecanismo, a taxa de
colisão Σ_b p(b)² (estimada pelos pares iguais entre N amostras) cai ao longo da geração no contexto gerado
e fica estável no contexto humano, e a queda é menor no XL.

## Previsão (numérica, registrada antes)
No M, colisão no passo 16 do contexto gerado ≤ 50% da do contexto humano no mesmo passo (no passo 1 são
iguais por construção); no XL a razão é ≥ 70%. Falsifica a cascata se a razão ficar ≥ 90% no M.

## Métrica principal
Razão de colisão (contexto gerado / contexto humano) por passo 1–16: média por prompt de
log(colisão gerado) − log(colisão humano), com IC95% bootstrap sobre os prompts; inclinação dessa diferença
contra o passo, por modelo.

## Métricas de guarda
* passo 1: os dois contextos são idênticos (só o prompt) e o ruído é o mesmo, então a diferença é 0 por
  construção — serve de verificação do pareamento, não de teste;
* repetir excluindo as gerações com loop (repetição de 4-gramas ≥ 0,25 na continuação; a G-metrica-coerencia
  ainda não fixou um critério, este é provisório e fica no JSON);
* fração do bloco mais votado e blocos distintos por passo.

## Controle pareado
Mesmos 10 prompts (documentos 0, 3, 6, … do WikiText-103 teste, primeiros 128 tokens com BOS — os 10
primeiros do G-busca-x-modelo); contexto humano = prompt + blocos humanos 1..t−1; contexto gerado = prompt +
blocos 1..t−1 da continuação oficial T = 1/2, N = 2000 (generate() oficial com `calm_t6.temperatura`,
autocast bf16, sementes 0 e 1; o E8 não guarda tokens, então a geração é refeita); medição com N = 1000
amostras da cabeça e o MESMO ruído por passo nos dois contextos; mesma medida no M e no XL (cada modelo no
contexto que ele mesmo gerou). Estimador da colisão sem viés: Σ_b c_b(c_b − 1) / (N(N − 1)), com piso
1/(N(N − 1)) antes do log.

## Critério de promoção
Promove para N2 (L incluído, ~50 prompts) se a diferença pareada log(colisão gerado) − log(colisão humano)
no passo 16 do M tiver IC95% que exclui 0, com sinal negativo. Guarda: a queda não se explica só por loops
(o mesmo resultado excluindo as gerações com loop).

## Custo estimado
~9 min de GPU na Spark no pior caso: carga M ~30 s + XL ~60 s; por modelo, geração 20 × 16 × 2000 = 0,64 M
decodificações e medição 20 × 16 × 2 × 1000 = 0,64 M decodificações (~1 min por modelo no ritmo do E8).
Estimativa realista: 4–5 min.
