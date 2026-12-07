# r4_G-deriva-geracao — plano (registrado antes de rodar, 07/12/2026, rodada 4)

**Pergunta.** O déficit do CALM é local (já no 1º bloco) ou se acumula ao longo da geração (exposure bias)? Junta
r4_G-deriva-ao-longo-da-geracao e r4_D-deriva-exposicao. A resposta decide se D (reancoragem) tem razão para reabrir.

**Ramo:** G (informa D). **Nível:** N0 (GPT-2 small na CPU) + N1 (Pythia-410m na 3050, ~3 min).

## Textos (já gerados; nada novo é gerado)
- **Principal (G-T1)**: 32 prompts do r2_G-busca-x-modelo-v2_xl (128 tokens do CALM). Lados: CALM-XL T=1 (T1_s0, T1_s1;
  64 tokens = 16 blocos), Pythia-410m T=1 puro (s0, s1; `ids_calm_64` = 64 tokens do CALM após retokenização) e humano
  (64 tokens do CALM). Gerações inválidas ficam fora.
- **Secundário, horizonte longo**: o PLANO da carteira cita "blocos 30–40 no E8", mas o E8 tem só 64 tokens (16 blocos),
  5 prompts e nenhuma referência humana/Pythia. **Desvio registrado**: o horizonte longo usa os prompts16 do r2_G-ancora-pythia
  (160 tokens = 40 blocos): CALM-XL e CALM-M oficial T=1/2 N=2000, Pythia top-p 0,9 (retokenizada para 160 tokens do CALM) e
  humano (160 tokens do CALM). Lacuna = CALM-XL − Pythia p09 (não é T=1 dos dois lados: só para a forma da curva).
  O E8 T=1 (M/L/XL, 16 blocos) entra só descritivamente (curva de NLL por bloco, sem lacuna).

## Pontuação
Texto = decode(ids do prompt + ids da continuação) do CALM; o pontuador tokeniza com offsets, NLL por token do pontuador;
cada token do pontuador vai para o bloco do CALM que contém o seu 1º caractere (offsets de bloco = comprimento do decode dos
prefixos). NLL do bloco = média nat/token do pontuador. Pontuadores: GPT-2 small (CPU, não é gerador de nenhum lado) e
Pythia-410m (3050; é o gerador de um dos lados — nível enviesado a favor da Pythia, a forma da curva é o que conta).
Janela com 4-grama repetido: bloco em que algum token fecha um 4-grama de ids do CALM já visto na continuação → excluído na
análise principal (NaN naquele lado); rep4 por bloco reportado.

## Métricas
lacuna(b) por prompt = média das sementes de NLL_CALM(b) − média das sementes de NLL_Pythia(b).
- Razão = lacuna média dos blocos 1–2 / lacuna média dos blocos finais (13–16 no G-T1; 31–40 no longo), bootstrap por prompt.
- Inclinação = MQO da lacuna média por prompt no índice do bloco (nat/token/bloco), bootstrap por prompt.
- Controle humano: NLL_humano(b) − NLL_Pythia(b) (mesma forma, deve ser estável).

## Previsões (registradas)
- Local: razão ≥ 0,60–0,70 e inclinação com IC contendo 0 (≤ +0,02 nat/token/bloco).
- Acumulação: razão < 0,30 e inclinação > 0 com IC excluindo 0.

## Critério de promoção
Acumulação (lacuna final / inicial > 2 com IC excluindo 1) nos DOIS pontuadores → reabre D para GPU na R5 com reancoragem.
Local → D congelado de vez e slide "não é acúmulo de erro". Guardas: rep4 por janela reportado; mesmo comprimento dos dois
lados (64 tokens do CALM); o resultado precisa concordar entre os 2 pontuadores.

**Custo.** GPT-2 na CPU ~3 min; Pythia-410m na 3050 ~3 min (≤ 2 GB de VRAM).
