# Resumo da noite 06→07/12 — laço autônomo do CALM

Rodadas fechadas: R2 (01:10), R3 (04:10), R4 (06:50). R5 em preparação (cabeça × decoder). Relatórios em `_laco/rodadaN/RELATORIO.md`.

## O que ficou estabelecido (com validação adversarial)
1. Não é busca/amostragem: com amostragem exata a T=1, Pythia-410m vence CALM-XL 59-0-1 (2 juízes cegos). Nenhum amostrador testado (centróide, medoide, KDE, filtros, penalidade latente, N=20000) melhora a coerência.
2. Não é bug nem engenharia: paridade Spark×3050 99,994%; AE embutido = avulso; KV-cache = forward; bf16 sem efeito agregado; prompt/BOS/fase da grade/fronteira de palavra nulos.
3. Não é capacidade da cabeça nem "subtreino": cabeça 4× não muda o ES; o ganho de continuar treinando a cabeça era adaptação de domínio ao WikiText (no Pile dá 6% do ganho).
4. O que É: as amostras do CALM são "salada de palavras válidas" — ~4,7 nats/token piores que as da Pythia (298/298 posições), desde o 1º bloco (não acumula); mesma massa no bloco verdadeiro mas metade da cobertura; dependência entre tokens do bloco fraca (cresce com a escala, devagar); o energy score é 10–20× menos sensível à conjunta que às marginais.
5. Teto: até um oráculo Pythia prevê pouco da média de z (R² 0,16) → trocar backbone (N4) não recomendado.

## Candidato em teste na R5
Nuvem de amostras da cabeça (raio ~9,2) passa da fronteira de decisão do decoder (~7,7) + decoder argmax independente por posição + ES quase cego à conjunta.

## Para os slides (09/12)
Pode dizer: déficit na distribuição do modelo, não na busca; cabeça calibrada no agregado; ES cego à conjunta; escala ajuda devagar; amostras = salada de palavras válidas.
Não dizer: "limite do modelo", "é a cabeça", "inflação", "subtreino".

## Pendências / decisões
- N3: as duas rotas (continuar cabeça; cabeça AR) caíram pelos critérios registrados; nenhum N3 rodou.
- Job 4217 até ter 08/12 12:05; próximo job de 2 dias: submeter só se a R5 justificar.
- Custo: ~3 M tokens por rodada (julgamento é a parte cara: 34–42 agentes).
