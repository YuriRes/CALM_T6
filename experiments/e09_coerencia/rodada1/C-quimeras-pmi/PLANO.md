# C-quimeras-pmi — a cabeça gera "quimeras" (blocos com tokens de modos diferentes)?

*Rodada 1 do laço · ramo C (cabeça geradora) · nível N1 · registrado em 06/12/2026, antes de qualquer execução.*

## Pergunta
Nas amostras da cabeça, a dependência entre as 4 posições do bloco é menor que a do texto real? Isto é, a
distribuição conjunta do bloco fica perto do produto das marginais ("quimeras")?

## Hipótese
Um MLP contínuo alimentado por ruído uniforme conexo deixa "pontes" entre modos. No espaço dos blocos, as
pontes decodificam para combinações de tokens de modos diferentes. Nas amostras da cabeça, a informação
mútua total entre as 4 posições seria bem menor que no texto real.

## Previsão (numérica, registrada antes)
Com N = 2000 amostras em ~310 posições em teacher forcing:
* a informação mútua total (correlação total, TC = Σ_k H(X_k) − H(X_1..4), com correção de Miller-Madow em
  cada entropia) fica ≤ 50% acima da do controle permutado E abaixo de 70% da referência de texto real;
* a PMI do bloco verdadeiro, log p̂(y) − Σ_k log p̂_k(y_k), fica < 1 nat no CALM, contra ≥ 3 nats na referência.
Falsifica se a dependência do CALM for ≥ 70% da referência.

## Métrica principal
TC empírica entre posições do bloco: CALM vs permutado vs referência (razão pareada por posição
TC_CALM / TC_ref, com IC95% bootstrap por documento).

## Referência (texto real) — calculada no Linux, CPU (`referencia_4gramas.py`, antes da GPU)
WikiText-103 de treino (raw, Salesforce/wikitext), documentos separados pelos títulos " = X = ", cada um com
BOS, tokenizador Llama 3 do CALM, blocos alinhados de 4 tokens (como o CALM vê o texto).
* **TC_ref por posição (pareada):** para cada posição de avaliação, a classe de contexto é o último token
  antes do bloco; sorteiam-se 2000 blocos do treino que seguem esse mesmo token (mesmo N do CALM, para o viés
  do estimador ser o mesmo) e calcula-se a TC com Miller-Madow (média de 5 sorteios). Só entram posições
  cujo token anterior aparece ≥ 2000 vezes (cobertura reportada).
* **TC_ref global:** 2000 blocos quaisquer do treino (50 sorteios), mesmo estimador.
* **PMI_ref do bloco verdadeiro:** contagens do treino inteiro, log c(y)/n − Σ_k log c_k(y_k)/n
  (unigrama por posição do bloco); só para blocos vistos no treino (fração reportada).

Limitação registrada antes: condicionar só no token anterior é muito mais fraco que o contexto completo que
o CALM vê; a distribuição real condicionada ao contexto completo é mais concentrada. A referência mede "quanta
dependência entre posições o texto real tem em amostras de 2000 blocos", não a verdade condicional exata.

## Métricas de guarda
* TC_CALM acima do permutado com IC95% que exclui 0 (o estimador mede dependência);
* o resultado se mantém com N = 2000 e N = 500 (primeiras 500 amostras; viés do estimador);
* entropias marginais e conjunta (para separar "pouca dependência" de "distribuição concentrada");
* fração de posições em que o bloco verdadeiro aparece entre as amostras.

## Controle pareado
As mesmas amostras com cada posição do bloco permutada entre amostras (independência exata, mesmas
marginais); mesmas posições (as 5 primeiras de cada documento no sorteio compartilhado com
F-dispersao-vs-margem: 62 documentos × 5 = 310 posições) e mesmas sementes; 2 sementes de ruído da cabeça.
CALM-M, pesos e cálculo em fp32 (inclusive a decodificação).

## Critério de promoção
Promove para N1 de correção (rejeitar amostras-ponte, ligado a B-reprojecao-ciclo) e para N2 em L/XL se a
razão pareada TC_CALM / TC_ref tiver IC95% bootstrap inteiramente abaixo de 0,7. Guardas: TC_CALM >
permutado com IC que exclui 0, e a conclusão igual em N = 2000 e N = 500.

## Custo estimado
~6 min de GPU na Spark: 310 posições × 2000 amostras × 2 sementes ≈ 1,24 M decodificações (~1 min) +
forward dos 62 documentos + carga ~30 s. A referência roda no Linux em CPU (sem custo de GPU).

## Adendo 1 (06/12/2026, depois do teste da referência em CPU e ANTES de qualquer execução na GPU)
O teste da referência com 300 documentos de treino mostrou que a TC bruta com N = 2000 satura: quase todos os
2000 blocos reais são distintos, então H(conjunta) ≈ log 2000 e a TC fica em ~17 nats (global) e ~14 nats
(classe pelo token anterior) só por subamostragem. Comparar a TC bruta do CALM (distribuição condicional muito
mais concentrada) com essa referência mediria o viés do estimador, não dependência. Por isso a comparação
principal passa a ser o **excesso de TC sobre o controle permutado nas mesmas amostras**
(TC − TC_permutado, ambos com Miller-Madow e o mesmo N = 2000), calculado igual para o CALM e para a referência.
O critério de promoção fica: razão pareada excesso_CALM / excesso_ref com IC95% inteiramente abaixo de 0,7.
A TC bruta e as entropias continuam registradas no JSON. Nenhum número do CALM foi visto antes deste adendo.

## Adendo 2 (mesmo dia, ainda antes da GPU)
No teste com 300 documentos, o excesso de TC da referência também quase some (global 0,010 ± 0,004 nats;
classe pelo token anterior 0,16 nats): com N = 2000, o texto real tem suporte tão grande que tanto as amostras
reais quanto as permutadas são quase todas distintas, e o estimador não enxerga a dependência real. Logo a
razão excesso_CALM / excesso_ref **não é informativa** com este desenho (o denominador é viés, não dependência)
e o critério de promoção por razão fica suspenso nesta rodada. O que o N1 ainda responde, só com o CALM:
(i) excesso de TC do CALM sobre o permutado (há dependência entre posições nas amostras?), normalizado pela
soma das entropias marginais; (ii) PMI do bloco verdadeiro sob as amostras do CALM vs PMI_ref de contagens
(a PMI_ref é incondicional e por isso tende a ser alta); (iii) estabilidade N = 2000 vs N = 500. Uma
referência condicional correta exige um LM por token com o mesmo tokenizador (proposta para a rodada 2).

## Adendo 3 (mesmo dia, ainda antes da GPU; após o teste --rapido, que tem N = 200 e não é resultado)
No teste rápido (N = 200, 4 posições) as amostras do CALM também ficaram quase todas distintas (~198 de 200),
então a TC de 4 posições satura no CALM do mesmo jeito. Acrescentada uma medida bem menos esparsa, calculada
igual no CALM e na referência: **soma das informações mútuas por pares de posições** (6 pares, Miller-Madow),
e o seu excesso sobre o controle permutado. A PMI do bloco verdadeiro passa a ser calculada só quando o bloco
verdadeiro aparece entre as amostras (com o piso, ela mediria só o piso); a fração de posições é reportada.
A medida principal do N1 passa a ser o excesso de MI por pares (CALM vs referência, razão pareada); a TC fica
como secundária.
