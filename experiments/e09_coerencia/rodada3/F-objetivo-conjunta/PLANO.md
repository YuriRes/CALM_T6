# r3_F-objetivo-conjunta: que objetivo enxerga a conjunta?

*Rodada 3 · ramo F · nível N0 (CPU do Linux, 0 min de GPU) · registrado em 07/12/2026 ~01:50, ANTES de qualquer execução.*
*Junta a lacuna 7 da R2, r3_F-sensibilidade-escores e R3-EMP-04.*

## Pergunta
O energy score com β = 1 perde sensibilidade à dependência entre coordenadas em dimensão alta (Pinson e Tastu 2013;
Scheuerer e Hamill 2015). Um escore sensível à dependência corrige a conjunta da cabeça no CALM de brinquedo da R2?
Candidatos: escore de variograma (VS, p = 0,5), ES com β pequeno, cabeça autorregressiva no bloco, ou CE contra a
verossimilhança marginal (logsumexp sobre as amostras).

## Parte 0 (N0 sobre JSONs existentes do CALM-M real)
Fontes: `_spark/calm-fila/r1_F-dispersao-vs-margem.json` (983 posições; ES ruidoso e acc por escala a) e
`_spark/calm-fila/r2_H-sonda-cabeca.json` (160 documentos × 6 braços).
* (0a) Spearman(−ES_ruidoso, acc_tok) entre posições, com a = 1 (cabeça oficial sem mudança). IC por bootstrap de documentos.
* (0b) Concordância de sinal entre cabeças: para cada documento e cada par de cabeças geradoras (oficial, 4, 8, 16 blocos),
  sinal(ΔES) contra sinal(Δacc_bloco_amostra), contando "ES melhor ⇔ acc melhor"; empates em acc excluídos. Secundário: o mesmo
  com acc_tok_amostra e com os 10 valores de escala a do r1 tratados como "cabeças" por posição.
* **Previsão:** Spearman ≥ 0,4; concordância de sinal ≤ 55%.

## Parte 1 (separação de escores; sem treino)
No brinquedo da R2 (gerador, AE congelado com kl 0,02, d = 16): por contexto, previsão F = conjunta verdadeira no latente
(y = μ + σε de blocos verdadeiros) contra G = produto das marginais **com as mesmas marginais exatas**. Duas versões de G:
(i) coordenadas do latente permutadas entre amostras (marginais exatas em z; o teste clássico de Pinson e Tastu);
(ii) blocos com tokens das marginais verdadeiras por posição (colunas permutadas), codificados (marginais exatas em token).
Observação y ~ verdadeira. Para cada escore S (orientado negativamente): Δ = S(G, y) − S(F, y) por sorteio (m amostras de
previsão novas e y novo); separação padronizada = média(Δ)/dp(Δ) sobre 400 sorteios, média dos 64 contextos.
m ∈ {8 (treino), 100}. Escores: ES β ∈ {1; 0,5; 0,25}, VS p ∈ {0,5; 1}.
* **Previsão:** com d = 16, separação do ES β = 1 < 0,5 e a do VS (p = 0,5) ≥ 5× a do ES β = 1 (versão (i), m = 8).

## Parte 2 (treino da cabeça no brinquedo, braços)
Controle: receita oficial do `rodada2/F-brinquedo-ES-vs-CE/rodar_n0.py` (mesmo gerador, AE treinado uma vez com semente 0 e
congelado, kl 0,02, 4000 passos; cabeça MLPGenerator em escala, ruído 32, 2000 passos, lote 128, AdamW 1e-3, cosseno; ES com
8 amostras, 100 alvos y = μ + σε, β = 1; sementes {0, 1, 2}; mesmo fluxo de dados por semente). Uma mudança por braço:
1. `es_b0.5`: ES com β = 0,5 (distâncias elevadas a β nos dois termos);
2. `es_b0.25`: ES com β = 0,25;
3. `es_vs`: ES β = 1 + γ·VS (p = 0,5; pesos 1; esperança sobre os mesmos 100 alvos; E_X pelas 8 amostras). Regra fixada antes:
   γ = |perda ES| / VS na inicialização, média dos 10 primeiros lotes da semente (antes de qualquer passo), registrado no JSON;
4. `ar`: cabeça autorregressiva no bloco: o latente de 16 dim. vira 4 pedaços de 4 dim.; a mesma arquitetura recebe h, os
   pedaços anteriores (zerados os futuros) e o índice do pedaço, e gera o pedaço atual. Treino: por exemplo, um sorteio
   y = μ + σε; pedaço g com 8 amostras condicionadas em y_<g (teacher forcing) e ES β = 1 contra y_g; perda = soma dos 4
   ES condicionais (escore próprio para a conjunta pela regra da cadeia). Amostragem sequencial;
5. `es_lse`: ES β = 1 + λ·CE_lse/K, λ = 1, CE_lse = −log((1/8) Σ_i p_dec(x | z_i)) (logsumexp sobre as 8 amostras;
   verossimilhança marginal do bloco sob cabeça+decoder; não a CE ingênua da R2, que é média de log).

Avaliação (por contexto, 2000 amostras → argmax do decoder; mesma da R2 mais novas medidas):
* **Métrica principal:** fração de amostras decodificadas que são exatamente um molde ("moldes"); diferença pareada
  braço − ES puro, média de 3 sementes × 64 contextos, IC95% por bootstrap de contextos (os mesmos contextos em todas as
  sementes) e, secundário, de unidades semente×contexto.
* Guardas e secundárias: ES de validação (64 amostras contra 64 alvos μ + σε; piora ≤ 10% contra o ES puro); TV conjunta
  (1 − Σ_x min(q̂(x), p(x)), p exata do gerador; piso = mesmo cálculo com 2000 blocos do gerador); NLL do gerador
  (−log p(x | c) exata, média nas amostras); número de blocos distintos (≥ 80% do controle: sem colapso como o λ = 1 da R2);
  TV marginal; acc_tok. Razão de MI só como diagnóstico (invalidada para comparar braços na R2).
* **Previsão:** algum braço dá fração de moldes ≥ +0,2 sobre o ES puro.
* **Cai se** nenhum escore separar ≥ 3× o ES β = 1 (parte 1) e nenhum braço ganhar ≥ 0,1 de moldes (parte 2).

## Critério de promoção
Condição do N3-a (proposta ao Gustavo, não implementar): braço com ≥ +0,2 de moldes e IC excluindo 0, guarda de ES ≤ 10%,
TV conjunta menor que o controle, blocos distintos ≥ 80% do controle e validação adversarial.

## Controle pareado
Mesmas sementes, mesmo AE congelado (arquivo único `_ae/ae.pt`, compartilhado com r3_F-receita-posto-brinquedo), mesmo
gerador, mesmos contextos e mesma referência. O controle ES puro é o mesmo para os dois itens do grupo G3.

## Ressalvas registradas antes
* Brinquedo: d = 16, V = 64, K = 4; muito longe do CALM (d = 128, 128k tokens). A parte 1 também roda com d = 16 apenas.
* Para caber na CPU (≈0,2 s/passo por thread), jobs paralelos com 1–2 threads cada; o AE é treinado uma vez e salvo.
  Diferenças numéricas de threads entre AE da R2 e este são possíveis; o controle é refeito aqui (pareamento interno).
* O braço AR tem 4× mais linhas por passo (custo), mas os mesmos passos e lote; usa 1 sorteio de y por exemplo.
* γ e λ fixados por regra antes de ver resultado; não haverá varredura deles nesta rodada.

## Custo
0 min de GPU. CPU: ~3 h·núcleo (controle + 5 braços × 3 sementes, AR 4×), em paralelo ~30–60 min de relógio.
Saídas: `resultado_n0.json` (agregado), `_bracos/<braco>_s<semente>.json`, `parte0.json`, `parte1.json`.

## Adendo 1 (07/12 ~02:05, antes das partes 1 e 2; a parte 0 já rodou)
* Parte 0: o script (`parte0.py`) também calcula, como secundárias NÃO registradas acima (definidas no código antes de rodar):
  Spearman com acc_bloco, Spearman médio dentro de documento, Spearman com ES contra μ, Spearman entre documentos da oficial
  no H-sonda e a concordância com acc_*_media (decodificar a média). O veredito usa só as duas métricas registradas.
* Parte 1: acrescentado um subconjunto d = 4 (4 primeiras coordenadas do latente, versão (i)) como contraste de dimensão.
  Não entra no veredito.
* A CPU está disputada por outros agentes (carga ~20 em 12 núcleos); os jobs rodam com 1–3 threads cada, ≤ 7 processos.

## Adendo 2 (07/12 ~02:35): parte 2 vai para a RTX 3050 (fila), sem mudança de desenho
* A CPU do Linux ficou saturada por outros agentes (carga 40–60 em 12 núcleos): os jobs da parte 2 na CPU ficaram > 15 min
  sem chegar ao passo 500 (> 2 s/passo, ~8 h no total) e foram interrompidos por mim; nenhum resultado de braço foi visto.
* Mesmo código (`brinquedo_r3.py --dispositivo cuda`), mesmo AE (treinado na CPU, `_ae/ae.pt`, carregado na GPU), mesmas
  sementes e braços. O controle ES puro roda no mesmo dispositivo e diretório dos braços (pareamento no mesmo dispositivo).
  Medido na 3050: ~25 ms/passo, ~65 s por job de 2000 passos.
* Visto antes de enfileirar: só o controle ES semente 0 na GPU (teste de tempo), frac. de moldes 0,203 (R2 na CPU: 0,217).
* Partes 0 e 1 (CPU) concluídas: `parte0.json` e `parte1.json`.

## Adendo do revisor (R3, G3, 07/12 ~02:40), antes da parte 2
* `agregar.py`: guardas anti-colapso informativas também no item receita (ver o PLANO dele). A lógica do item objetivo não mudou.
* Leitura da parte 0b: o agregado oficial × retreinadas inverte a ordem para acc_*_amostra (3/3 pares), mas CONCORDA com
  acc_tok_media (oficial −1,6 a −1,8 p.p.; concordância por documento 0,72–0,76). O ES (como perda) ordena as cabeças pela
  decodificabilidade da MÉDIA, não das amostras. O relatório deve trazer essa leitura em vez de "o ES não ordena cabeças".
  Confundidor: oficial treinada no Pile, retreinadas no WikiText (avaliação em WikiText).
