# E-kvcache-vs-forward — o caminho com cache (generate) diverge do forward completo do BrierLM?

*Rodada 1 do laço · ramo E (backbone) · nível N1 · registrado em 06/12/2026, antes de qualquer execução.*

## Pergunta
O estado oculto que o generate() oficial passa para a cabeça (KV cache, sdpa, consulta de 1 posição, autocast
bf16 no E8) é o mesmo que o forward completo em teacher forcing (o caminho do BrierLM) daria para a mesma
sequência?

## Hipótese
Se cache_position/RoPE ou a máscara diferirem entre os caminhos (transformers 4.43 sobre torch 2.14 na Spark),
o estado oculto na geração não é o que o modelo "quer dizer", o que explicaria TF bom e geração ruim sem
defeito do amostrador.

## Previsão (numérica, registrada antes)
Nula esperada: max |h_cache − h_full| / |h_full| < 1e-2 em todos os 16 passos, e o bloco mais votado (top-1)
igual em ≥ 99% dos casos com ruído fixo. Bug se o erro passar de 5e-2 ou crescer com o passo; nesse caso, a
geração sem cache sobe a fração do bloco mais votado em ≥ 1,5×.

## Métrica principal
Erro relativo do estado oculto por passo (cache vs forward completo) e concordância dos blocos decodificados
com o mesmo ruído (fração de amostras com bloco idêntico; igualdade do bloco mais votado).

## Métricas de guarda
* erro relativo bf16 vs fp32 no mesmo caminho (escala de referência do arredondamento);
* fração do bloco mais votado nos dois caminhos.

## Controle pareado
Mesma sequência pelos dois caminhos: 5 prompts do E8 (3 WikiText + 2 livres, iguais ao E1c/E8), 4
continuações cada, 64 tokens gerados pelo generate() OFICIAL com T = 1/2, N = 2000 (regra
`calm_t6.temperatura`, semente 0, autocast bf16, como no E8). O h do caminho com cache é capturado dentro do
próprio generate() (o h que a cabeça recebeu). O h do forward completo vem de `calm_t6.brier.estados_ocultos`
sobre prompt + 64 tokens. Segundo eixo: fp32 puro (generate oficial refeito em fp32 forçando os mesmos
blocos, e forward completo em fp32). Mesmo vetor de ruído da cabeça (N = 2000 por passo) para os dois caminhos.

## Critério de promoção
Se o erro relativo passar de 5e-2: é bug. O script então refaz, sem cache, a geração com 5 prompts × 2
sementes (1 continuação) e mede a fração do bloco mais votado (sem cache − com cache); promove para N2 se
o IC95% dessa diferença pareada excluir 0. Guarda (no N2): o BrierLM do M pelo caminho corrigido continua
em 5,699 ± 0,055. Se a nula se confirmar, o item é encerrado e o slide afirma que geração e BrierLM usam o
mesmo modelo numérico.

## Custo estimado
~3 min de GPU na Spark: geração 20 × 16 × 2000 = 0,64 M decodificações; comparação 20 × 16 × 2000 × 4
(2 caminhos × 2 precisões) = 2,6 M decodificações; carga ~30 s.
