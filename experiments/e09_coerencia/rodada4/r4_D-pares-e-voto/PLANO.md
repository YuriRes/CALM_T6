# r4_D-pares-e-voto — plano (registrado antes de rodar, 07/12/2026, rodada 4)

**Pergunta.** (a) Separando o efeito da repetição (só pares com |Δrep4| ≤ 0,05), a pen_0.5 ainda vence o oficial? E o XL ainda
vence o M_G? (lacuna 9) (b) `temperature_sampling` conta votos por tupla de ids: blocos com o mesmo texto e tokenização
diferente dividem votos. Juntar por texto canônico muda a fração do bloco mais votado ou o fallback?

**Ramo:** D (congelado para GPU). **Nível:** N0 (juízes no lote do r4_G-juiz2-normalizado + CPU do Linux). 0 GPU.

## (a) Pares com repetição igual
- Fontes: pen_0.5 × oficial = `r2_D-penalidade-latente.json` (mesma execução; 16 prompts × 2 sementes); XL × M_G =
  `r2_G-ancora-pythia.json` (calm_xl × calm_m). Limpeza e corte = regra R2/R3 (`detok` + pós-passo; 96 palavras; lados iguais
  se o menor tiver ≥ 40 palavras). rep4 = fração de 4-gramas de palavras repetidos no texto MOSTRADO (`confund.rep4`).
- Para ter n, formam-se as 4 combinações de semente por prompt (s_braço, s_ref) ∈ {0,1}² (as sementes não pareiam trajetórias
  no CALM, então pares cruzados são tão válidos quanto os de mesma semente). Ficam só os pares com |Δrep4| ≤ 0,05.
  Os pares XL × M_G de mesma semente já estão no lote cru (XL-MG da R3) e não são duplicados; a análise usa os dois.
- N0 agora: as mesmas contas nos julgamentos existentes (R2: 2 juízes, pen0.5 de mesma semente; R3: juiz 1, XL-MG).
- Métrica: vitórias/(vitórias+derrotas) (empates fora, taxa relatada), Wilson por juiz e bootstrap por prompt (juízes empilhados).
  n de pares declarado; n < 15 → "baixo poder".
- Previsão: pen_0.5 < 0,60 → D fecha de vez. XL > M_G mantido (> 0,5).

## (b) Votação por texto canônico
- CALM-M fp32 na CPU do Linux; 100 posições do WikiText-103 teste (amostrador `posicoes_wikitext` da R3, por_doc = 2, as
  100 primeiras na ordem dos documentos; contexto = teacher forcing até a posição, ≤ 1024 tokens).
- N = 2000 amostras da cabeça oficial por posição (`calm_t6.temperatura.sortear_blocos`, semente fixa 0), decodificadas por argmax.
- Chave "tupla" = tupla de 4 ids (regra oficial). Chave "canônica" = os BYTES do texto do bloco (tokenizador ByteLevel:
  concatenação dos bytes de cada token). Mesma chave canônica ⇔ mesmo texto. Conferência: re-tokenização canônica
  (`encode(decode(bloco))`) mostrada em exemplos de fusão.
- Métricas: por posição f_t = maior contagem/N (tupla), f_c = idem (canônica), razão r = f_c/f_t; mediana e média de r com
  bootstrap por posição. Fallback (T = 1/2) com N = 200: 10 subconjuntos disjuntos de 200 das mesmas 2000 amostras por posição;
  fallback = nenhuma chave com contagem ≥ 2; diferença canônica − tupla em p.p. com bootstrap por posição. Também: fração de
  posições com alguma fusão e nº médio de tuplas fundidas.
- Pareamento exato: as mesmas 2000 amostras contadas das duas formas.
- Previsão (nula): mediana de r ≤ 1,05 (≤ 5% relativo) e fallback muda ≤ 1 p.p.

## Critério de promoção
(b) mediana de r ≥ 1,15 ou fallback −5 p.p. → conserto de 1 linha e N1 de geração na R5 (reabre D). Se não, D segue congelado.
(a) pen_0.5 ≥ 0,60 com IC excluindo 0,5 → reabre a discussão do N2 da pen_0.5 só na R5.
Guardas: n de pares declarado; re-tokenização canônica conferida em exemplos.

**Custo.** 0 GPU; CPU ~10–20 min (CALM-M, 100 posições × 2000 amostras); julgamento no lote do G4.
