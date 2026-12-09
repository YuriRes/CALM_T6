# Fichas dos experimentos

Uma ficha por experimento concluído: pergunta, desenho completo (todos os parâmetros), comando,
resultado, leitura e cuidados. O plano dos próximos está em
[plano-de-experimentos.md](plano-de-experimentos.md); o ambiente exato, em
[reprodutibilidade.md](reprodutibilidade.md); a ordem em que as coisas aconteceram, em
[diario.md](diario.md).

Cada resultado em `results/` traz no próprio JSON um bloco `meta` (commit, versões, hardware,
comando, data) e um bloco `config` (todos os parâmetros). Se esta ficha e o JSON discordarem, vale o
JSON; depois, corrija a ficha.

Os números com vírgula decimal (5,713) são os mesmos dos JSONs (5.713).

| ID | Experimento | Status |
|---|---|---|
| [E0.1](#e01-colapso-para-a-média) | MSE × MDN × energy score no problema inverso do Bishop | concluído |
| [E0.2](#e02-brier-por-monte-carlo) | Brier como regra própria e o erro do estimador de 2 amostras | concluído |
| [E0.3](#e03-temperatura-por-rejeição) | Temperatura por rejeição: exatidão, custo e a aproximação em lote | concluído |
| [E1](#e1-brierlm-do-calm-m) | BrierLM do CALM-M com barras de erro; efeito do block_size | concluído |
| [E1b](#e1b-autoencoder) | Reconstrução e robustez do autoencoder | concluído |
| [E1c](#e1c-geração-de-texto) | Geração de texto com T = 1, 1/2 e 1/3 | concluído |
| [E1d](#e1d-a-temperatura-funciona) | A temperatura funciona no checkpoint real? | concluído |
| [E2](#e2-barras-de-erro-e-comparação-pareada) | Barras de erro e comparação pareada M × L × XL | concluído |
| [E5](#e5-regras-de-amostragem) | Regras de amostragem novas, com juiz externo; diagnóstico ruído × contexto | concluído |
| [E8](#e8-n-extremo) | N extremo: com N até 20.000 a temperatura atua e o texto fica coerente? (M, L e XL) | concluído |
| [E9](#e9-investigação-de-coerência) | Investigação de coerência: por que o CALM não gera texto coerente? (5 rodadas, 68 itens) | concluído |
| [E10](#e10-experimento-decisivo) | Experimento decisivo: a cabeça não expressa o que o backbone sabe, ou o h do CALM é pobre? (v2 a v7, v7L, referência longa, CALM-L e CALM-XL, julgamentos e conferência humana) | concluído |
| [E13](#e13-o-k-do-autoencoder) | O K do autoencoder: K = 1, 2, 3, 4, 8 e 16 tokens por vetor, com latente de 128 | concluído |
| [E13b](#e13b-o-k-e-a-temperatura) | O K e a temperatura em lote, com um LM discreto no papel de modelo perfeito | concluído |

---

## E0.1: colapso para a média

| | |
|---|---|
| **Pergunta** | Prever um alvo contínuo multimodal com MSE colapsa para a média? Um gerador treinado com energy score, como a cabeça do CALM, recupera a distribuição? E com β = 2? |
| **Responde a** | FBcT e Wiky ("a energy loss é só uma gaussiana") |
| **Bishop** | §4.2 (eq. 4.37), §6.5.1 (Fig. 6.17), §6.5.2–6.5.3 (MDN), §4.1.2–4.1.3 (σ_ML), §7.3 (Adam), §16.4.4 e §17.1 (geradores implícitos) |
| **Script** | `experiments/e00_brinquedos/colapso_media.py` |
| **Comando** | `python experiments/e00_brinquedos/colapso_media.py` (padrão: `--passos 8000 --sementes 0 1 2`) |
| **Tempo** | ≈ 18 min em CPU com 4 threads (29 min com a máquina ocupada por outros jobs); não usa GPU nem checkpoints |
| **Saídas** | `results/e00_brinquedos/colapso_media.png`, `.md` e `.json` |

**Hipótese.** O MSE aprende a média condicional, que passa entre os ramos. A MDN e o gerador com
β = 1 recuperam os ramos. Com β = 2, o energy score vira ‖E[X] − y‖² e só a média importa: o
espalhamento das amostras fica livre.

**Desenho**
- **Dados:** os do livro, com os papéis trocados (problema inverso). x ~ U(0, 1) e
  t = x + 0,3·sen(2πx) + U(−0,1; 0,1). Entrada t, alvo x. São 2000 pontos de treino (semente 2024)
  e 2000 de teste (semente 2025).
- **Rede comum:** MLP com 3 camadas ocultas de 128 unidades e tanh. Todos os modelos usam a mesma
  rede; muda só a saída e a perda.
- **Modelos:**
  - (a) MSE, saída escalar;
  - (a') a mesma rede lida como gaussiana, com σ_ML = raiz do erro quadrático médio no treino;
  - (b) MDN com 3 gaussianas, perda NLL e log σ limitado a [−6; 1];
  - (c, d) gerador: [t, ε] → x, com ε ~ U(−½; ½)⁸. A perda é o energy score não viesado
    (`src/calm_t6/scoring_rules.py`), com 16 amostras por exemplo e β ∈ {0,5; 1; 1,5; 2}.
- **Treino:** Adam, lr 2·10⁻³, agenda cosseno até 0 (`CosineAnnealingLR`, T_max = passos), lote de
  256, 8000 passos. `torch.manual_seed(semente)` antes de criar cada modelo. Sementes 0, 1 e 2.
- **Avaliação:** 64 amostras por ponto de teste, com `torch.manual_seed(1000 + semente)`.
  - Energy score com β = 1: a régua comum; menor é melhor.
  - Amostras válidas: fração dentro do suporte verdadeiro de p(x|t), isto é, 0 ≤ x ≤ 1 e
    |t − g(x)| ≤ 0,1.
  - NLL: só para quem tem densidade.
- **Figura:** modelos da semente 0; 6 amostras por ponto numa grade de 500 valores de t.

**Resultado** (média ± desvio-padrão em 3 sementes)

| Modelo | Energy score β = 1 (↓) | Amostras válidas (↑) | NLL (↓) |
|---|---|---|---|
| (a) MSE | 0,153 ± 0,000 | 77,1 ± 1,1% | — |
| (a') MSE + σ_ML (gaussiana) | 0,112 ± 0,000 | 47,0 ± 0,1% | −0,213 ± 0,001 |
| (b) MDN, 3 gaussianas | **0,097 ± 0,000** | **91,5 ± 0,2%** | **−1,114 ± 0,003** |
| Gerador, β = 0,5 | 0,099 ± 0,001 | 80,9 ± 1,3% | — |
| (c) Gerador, β = 1 (CALM) | 0,099 ± 0,000 | 80,2 ± 0,5% | — |
| Gerador, β = 1,5 | 0,101 ± 0,001 | 65,7 ± 4,4% | — |
| (d) Gerador, β = 2 | 0,570 ± 0,336 | 4,9 ± 3,3% | — |

**Leitura**
- O MSE passa entre os ramos, como na Fig. 6.17 do livro.
- O gerador com β = 1 quase empata com a MDN no energy score (0,099 × 0,097). Ele faz isso sem
  nunca escrever uma densidade, que é a aposta do CALM.
- Com β = 2 a regra deixa de ser estritamente própria: as amostras se espalham pelo plano todo. O
  desvio entre sementes é enorme, porque qualquer espalhamento minimiza a perda igualmente.
- O gerador com β = 1 deixa "pontes" de amostras entre os ramos (painel c da figura). Uma função
  contínua de um ruído conexo não separa modos desconexos. Esse é o fundo correto da crítica dos
  revisores.

**Cuidados**
- A taxa de amostras válidas é leniente. Onde p(x|t) tem um ramo só (a maior parte do eixo t), até a
  média é válida, e por isso o MSE marca 77%. Ela só discrimina na região de 3 ramos.
- É um problema de uma dimensão. O CALM prevê vetores de 128 dimensões, onde misturas de gaussianas
  escalam pior. O E3 repete esta comparação no espaço latente real.

**Histórico.** A primeira versão (4000 passos, 2 camadas ocultas, 8 amostras por exemplo) deixou o
gerador subtreinado: energy score 0,121, pior que a gaussiana (0,113). A comparação só ficou justa
com 8000 passos, 3 camadas ocultas e 16 amostras, aplicados a todos os modelos.

---

## E0.2: Brier por Monte Carlo

| | |
|---|---|
| **Pergunta** | (A) Brier e entropia cruzada são próprias, isto é, ótimas no modelo verdadeiro? (B) O estimador de 2 amostras não tem viés? Qual o erro dele? (C) Brier e CE ordenam modelos do mesmo jeito? |
| **Responde a** | Wiky (barras de erro); FBcT, Wiky e issue #11 (validade do BrierLM) |
| **Bishop** | §5.2 (teoria da decisão), §14.1.1 (eqs. 14.3–14.4); Brier (1950) |
| **Script** | `experiments/e00_brinquedos/brier_monte_carlo.py` |
| **Comando** | `python experiments/e00_brinquedos/brier_monte_carlo.py` (sem argumentos) |
| **Tempo** | ≈ 10 s em CPU |
| **Saídas** | `results/e00_brinquedos/brier_monte_carlo.png` e `.json` |

**Desenho.** Um único gerador `numpy.default_rng(0)` para o script todo. A distribuição verdadeira é
p = Zipf(s = 1,1) sobre V = 2000 símbolos.
- **(A)** q = p^(1/T) normalizado, com 60 valores de T em escala log entre 0,3 e 3. Calcula o Brier
  esperado 2·Σp·q − Σq² e a CE esperada −Σp·log q.
- **(B)** Modelo descalibrado q = p^(1/1,3). São 200 mil posições, cada uma com
  Ŝ = 1[x₁ = y] + 1[x₂ = y] − 1[x₁ = x₂], y ~ p e x₁, x₂ ~ q. A faixa ±2·√(Var[Ŝ]/L) usa a
  variância exata.
- **(C)** Duas famílias de modelos imperfeitos:
  - 300 perturbados: T log-uniforme em [0,5; 2], ruído multiplicativo log-normal com σ ~ U(0; 1,5)
    e mistura com a uniforme, α ~ U(0; 0,3);
  - 80 de cauda cortada: T log-uniforme em [0,7; 1,4], e todo símbolo além dos k mais prováveis
    recebe 10⁻¹², com k ∈ {20, 50, 100, 300, 800}.

  A concordância é a correlação de Spearman entre −CE e Brier.

**Resultado**
- **(A)** As duas regras atingem o ótimo em T = 1,006, o ponto da grade mais próximo de 1.
- **(B)**
  - O estimador não tem viés e converge como 1/√L.
  - Brier exato do modelo: 0,0292; desvio-padrão por posição: 0,212.
  - Com as 71.645 posições do teste do E1, a meia-largura do IC 95% seria 5,3% do valor. Para 1%,
    seriam necessárias ≈ 2,0 milhões de posições.
- **(C)**
  - ρ = 0,66 entre os 300 modelos perturbados. Juntando os 80 de cauda cortada, ρ cai para 0,19.
  - Os de cauda cortada têm CE média de 10,2 nats (contra 5,7 dos perturbados), mas Brier médio
    melhor: 0,022 contra −0,013.

**Leitura.** O Brier é uma régua legítima, porque é próprio e não viesado. Mas ele quase não pune um
modelo que dá probabilidade ~0 a algo possível, e a CE pune isso infinitamente. O paper só mostrou a
correlação BrierLM × CE para Transformers (issue #11). Para o CALM ela não foi verificada, e nem dá
para verificar diretamente: sem densidade, não há CE.

**Cuidados.** O vocabulário é sintético. O número "5,3%" vale para este modelo de brinquedo, não para
o CALM. A incerteza real do E1 foi medida diretamente (sementes e bootstrap).

---

## E0.3: temperatura por rejeição

| | |
|---|---|
| **Pergunta** | (A) Aceitar quando n amostras coincidem dá exatamente p^n/Σp^n? (B) Quanto isso custa? (C) A aproximação em lote do código oficial tem viés? |
| **Responde a** | issues #14 e #18 (texto ruim; temperatura) |
| **Bishop** | §12.3.2 (eq. 12.35), §14.1.3 (amostragem por rejeição) |
| **Script** | `experiments/e00_brinquedos/temperatura_rejeicao.py` |
| **Comando** | `python experiments/e00_brinquedos/temperatura_rejeicao.py` (sem argumentos) |
| **Tempo** | ≈ 10 s em CPU |
| **Saídas** | `results/e00_brinquedos/temperatura_rejeicao.png` e `.json` |

**Desenho.** Um único gerador `numpy.default_rng(0)` para o script todo.
- **(A)** p = Zipf(s = 1) sobre 1000 símbolos e n = 2 (T = 1/2). O script sorteia pares até aceitar
  200 mil amostras.
- **(B)** O custo exato n / Σp^n, sem simulação, num vocabulário de 128.256 símbolos (o do Llama 3).
  Os casos são um token com Zipf s = 1,6, 1,2 ou 0,9 e um bloco de 4 tokens independentes, cada um
  com Zipf s = 1,2.
- **(C)** A regra do `temperature_sampling` oficial: entre os valores com contagem ≥ n, escolhe com
  peso C(contagem, n); se nenhum chega a n, tenta n − 1, …, 1. Usa p = Zipf(s = 1) sobre 100
  símbolos, N ∈ {10, 20, 50, 100, 200, 500, 1000, 2000} e 20 mil sorteios por ponto.

**Resultado**
- **(A)** Variação total de 0,006 até p²/Σp². Foram 70,0 sorteios por amostra aceita, contra 68,2
  previstos (2/Σp²).
- **(B)** Sorteios esperados por amostra aceita:

  | Caso | T = 1/2 | T = 1/3 | T = 1/4 |
  |---|---|---|---|
  | token, entropia baixa (s = 1,6) | 8,9 | 34 | 108 |
  | token, entropia média (s = 1,2) | 38 | 360 | 2,6 × 10³ |
  | token, entropia alta (s = 0,9) | 562 | 2,9 × 10⁴ | 1,0 × 10⁶ |
  | bloco de 4 tokens (s = 1,2 cada) | 2,6 × 10⁵ | 6,2 × 10⁸ | 7,4 × 10¹¹ |

- **(C)** Variação total até p_T, conforme N:

  | N | 10 | 20 | 50 | 100 | 200 | 500 | 1000 | 2000 |
  |---|---|---|---|---|---|---|---|---|
  | T = 1/2 | 0,145 | 0,080 | 0,039 | 0,022 | 0,016 | 0,009 | 0,011 | 0,012 |
  | T = 1/3 | 0,342 | 0,185 | 0,084 | 0,041 | 0,022 | 0,010 | 0,005 | 0,002 |

  O piso de ruído (20 mil amostras exatas) é 0,010. A fração de sorteios que caiu para n menor foi,
  com T = 1/2, de 10,9% em N = 10 e 0,05% em N = 20; com T = 1/3, de 60% em N = 10 e 8% em N = 20.
  De N = 50 em diante, foi zero.

**Leitura.** A versão exata está certa, mas fica impraticável em blocos de 4 tokens. A aproximação em
lote tem viés quando N é pequeno perto da "espalhagem" da distribuição. Neste brinquedo de 100
símbolos, N = 200 basta. No CALM real (E1d), a distribuição sobre blocos é tão espalhada que N = 200
não basta.

---

## E1: BrierLM do CALM-M

| | |
|---|---|
| **Pergunta** | O BrierLM do paper (CALM-M: 5,72) se reproduz? Qual a incerteza dele? O protocolo importa? |
| **Responde a** | Wiky (barras de erro); issue #20 (reprodução e block_size) |
| **Bishop** | §14.1.1 (Monte Carlo), §1.2.6 (seleção de modelos) |
| **Script** | `experiments/e01_piloto/avaliar_brierlm.py` |
| **Comandos** | `python experiments/e01_piloto/avaliar_brierlm.py --modelo m --sementes 1 2 3 4 5 6 7 8 9 10 --verificar` e `python experiments/e01_piloto/avaliar_brierlm.py --modelo m --sementes 1 2 3 --block-size 1024` |
| **Tempo** | ≈ 3 min e ≈ 2 min na RTX 4050 (12–15 s por semente com block_size 8192) |
| **Saídas** | `results/e01_piloto/brierlm_m_bs8192_bf16.json` e `brierlm_m_bs1024_bf16.json` |

**Protocolo** (o oficial de `train/eval_energy.sh`)
- **Dados:** os 62 documentos do WikiText-103 (teste) em `external/calm/data/wikitext_document_level-test.json`.
  O tokenizador é o Llama 3 do checkpoint, e cada documento ganha um `<|begin_of_text|>`. Os
  documentos são concatenados e cortados em blocos de `block_size` tokens; a sobra do fim é
  descartada. Com 8192, são 35 blocos e 286.720 tokens.
- **Posições pontuadas:** cada bloco vira 2048 vetores de 4 tokens. O estado oculto de cada um dos
  primeiros 2047 prevê o vetor seguinte. São 2047 posições por bloco, 71.645 no total.
- **Estimador:** 2 amostras da cabeça por posição, decodificadas por argmax.
  Brier-n = 1[x₁ acerta os n primeiros tokens] + 1[x₂ acerta] − 1[x₁ e x₂ coincidem nos n
  primeiros], com média sobre as posições. BrierLM = 100·(Brier-1·Brier-2·Brier-3·Brier-4)^¼.
- **Barras de erro:**
  - 10 sementes (1 a 10), que medem o ruído de Monte Carlo;
  - bootstrap com 5000 reamostragens dos 35 blocos, semente 0, aplicado à média dos blocos entre
    sementes, que mede a incerteza do conjunto de teste.
- **Precisão:** pesos fp32 e cálculos em autocast bf16, como o `--bf16 True` oficial. Atenção sdpa.
  A decodificação vai em pedaços de 512 vetores.
- **Verificação:** com `--verificar` (semente 0), o script compara as mesmas amostras com
  `CALM.eval_brier` oficial, nos primeiros 1024 tokens do bloco 0. A diferença máxima foi 0,0.

**Resultado** (block_size 8192)

| Semente | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| BrierLM | 5,669 | 5,704 | 5,673 | 5,704 | 5,725 | 5,827 | 5,688 | 5,623 | 5,738 | 5,779 |

- **BrierLM = 5,713 ± 0,058** (desvio-padrão entre sementes; paper: 5,72; reprodução da issue #20:
  5,717).
- Brier-1 a 4, agregados: 0,2480; 0,0822; 0,0329; 0,0159.
- IC 95% por bootstrap dos blocos: **[4,89; 6,58]**, com erro-padrão de 0,44.
- Com block_size 1024 (282 blocos, sementes 1 a 3): 3,852; 4,112; 3,956, ou seja,
  **3,973 ± 0,131**, com IC 95% [3,58; 4,38]. É 30% a menos.
- Parâmetros:

  | Componente | Parâmetros |
  |---|---|
  | backbone Transformer | 333,7M |
  | compressor de entrada (`embed_proj`) | 10,5M |
  | cabeça geradora | 27,5M |
  | **subtotal: os "371M" do paper** | 371,7M |
  | autoencoder (pesos únicos) | 75,8M |
  | total | 447,6M |

- Pico de memória na GPU: 3,51 GB (block_size 8192) e 2,68 GB (1024).

**Leitura**
- A reprodução é exata dentro do ruído.
- O ruído de Monte Carlo é pequeno (±1%), mas a incerteza do conjunto de teste é grande (±15%).
  A diferença CALM-M × Transformer-S do paper (5,72 × 6,05) cabe dentro do IC de um modelo só.
  Comparações entre modelos precisam ser **pareadas**: mesmos blocos e sementes, IC da diferença
  (E2).
- O block_size muda o número em 30%, porque o modelo passa a ter menos contexto. Só se comparam
  números do mesmo protocolo.

**Cuidados**
- O BrierLM só vale para amostragem com T = 1. Não mede regras de amostragem com temperatura (E5).
- Os Transformers de referência do paper não foram publicados. Comparações pareadas só são possíveis
  entre os CALMs (M, L e XL) ou contra modelos que nós mesmos avaliarmos.

---

## E1b: autoencoder

| | |
|---|---|
| **Pergunta** | O autoencoder reconstrói os blocos de 4 tokens (o paper diz > 99,9%)? Quanto ruído o espaço latente aguenta? |
| **Responde a** | afirmação central do paper; prepara o E3 e o E4 |
| **Bishop** | §19.1 (autoencoders), §19.1.4 (denoising), §19.2 (VAE), §19.2.2 (reparametrização) |
| **Script** | `experiments/e01_piloto/reconstrucao_ae.py` |
| **Comando** | `python experiments/e01_piloto/reconstrucao_ae.py` (sem argumentos) |
| **Tempo** | ≈ 1 min na GPU |
| **Saídas** | `results/e01_piloto/reconstrucao_ae.json` e `.png` |

**Desenho**
- **Dados:** os mesmos 35 blocos de 8192 tokens do E1, cortados em 71.680 blocos de 4 tokens.
- **Modelo:** o autoencoder publicado, em modo de avaliação, com pesos fp32 e sem autocast. O
  encoder devolve (μ, log σ) ∈ ℝ¹²⁸ × ℝ¹²⁸ por bloco. Sem máscara de tokens e sem dropout.
- **Medidas:**
  - decodificar o posterior z = μ + σ·ε, que é o alvo do CALM;
  - decodificar z = μ + s·ε, com ε ~ N(0, I), um sorteio por bloco, para s ∈ {0; 0,1; 0,2; 0,3;
    0,4; 0,5; 0,7; 1; 1,5}. O caso s = 0 é decodificar μ.
  - Estatísticas de σ e de μ. Semente 0.

**Resultado**

| s | 0 (μ) | 0,1 | 0,2 | 0,3 | 0,4 | 0,5 | 0,7 | 1,0 | 1,5 |
|---|---|---|---|---|---|---|---|---|---|
| acerto por token | 99,987% | 99,987% | 99,987% | 99,987% | 99,984% | 99,960% | 97,39% | 61,76% | 13,75% |
| bloco inteiro | 99,953% | 99,953% | 99,954% | 99,951% | 99,943% | 99,844% | 90,09% | 16,56% | 0,11% |

- **Posterior** (z = μ + σ·ε): 99,986% por token e 99,951% por bloco.
- **Escala do latente:** σ médio de 0,347 (mediana 0,349); desvio-padrão de μ por dimensão de 0,88
  em média; norma média de μ igual a 10,0.
- **Pesos:** 75,8M parâmetros únicos. A matriz de saída do decoder é o embedding do encoder (pesos
  amarrados).

**Leitura.** A afirmação do paper se confirma. O latente tolera ruído sem perda até s ≈ 0,4, e com
perda desprezível até 0,5 (99,96% por token): o VAE
com KL e dropout em z cria essa folga, de propósito. Erros pequenos do modelo de linguagem não viram
erros de texto; erros grandes (s ≥ 0,7) viram.

---

## E1c: geração de texto

| | |
|---|---|
| **Pergunta** | O CALM-M gera texto legível? A temperatura ajuda, como dizem as issues #14 e #18? |
| **Responde a** | issues #14 e #18 |
| **Bishop** | §12.3.2 (estratégias de amostragem) |
| **Script** | `experiments/e01_piloto/gerar_texto.py` |
| **Comando** | `python experiments/e01_piloto/gerar_texto.py` (padrão: `--modelo m --novos-tokens 48 --inv-temp 1 2 3 --n-wikitext 3 --semente 0`) |
| **Tempo** | ≈ 2 min na GPU |
| **Saídas** | `results/e01_piloto/geracoes_m.md` (para ler) e `geracoes_m.json` |

**Desenho**
- **Prompts:**
  - 3 começos de documentos do WikiText-103 (teste): um documento a cada `len // 3`, primeiras 60
    palavras;
  - 2 prompts livres: "Supervised learning is the machine learning task of" e "The city of Goiânia,
    in central Brazil, is known for".
- **Ajuste do prompt:** cada prompt é cortado no fim (até 3 tokens) para ter comprimento múltiplo de 4.
- **Geração:** 48 tokens novos com o `generate()` oficial. Com T = 1, é uma amostra por passo. Com
  T = 1/n, é o `temperature_sampling` com N = 200 amostras por passo. `set_seed(0)` antes de cada
  geração.

**Resultado.** O texto é ilegível nas três temperaturas. Em 4 dos 5 prompts, T = 1/2 e T = 1/3 geram
**exatamente o mesmo texto**.

**Leitura.** Com a mesma semente, T = 1/2 e T = 1/3 só divergem quando algum bloco aparece 3 ou mais
vezes entre as 200 amostras. Sem isso, T = 1/3 cai para a regra de n = 2 (e T = 1/2 para n = 1) e
faz a mesma escolha. Texto idêntico é sinal de que a temperatura quase nunca atua, e o E1d mede isso
diretamente. Na depuração, conferimos que o estado oculto da geração é igual ao da avaliação com o
contexto verdadeiro. Ou seja, o código de geração está certo; o problema é a distribuição.

**Cuidados.** É um teste de fumaça, sem métrica. A avaliação de regras de amostragem com métrica é o E5.

---

## E1d: a temperatura funciona?

| | |
|---|---|
| **Pergunta** | Com o padrão de N = 200 amostras, em que fração das posições T = 1/2 e T = 1/3 são possíveis? |
| **Responde a** | issues #14 e #18; explica o E1c |
| **Bishop** | §14.1.3 (rejeição); E0.3 |
| **Script** | `experiments/e01_piloto/diagnostico_temperatura.py` |
| **Comando** | `python experiments/e01_piloto/diagnostico_temperatura.py` (padrão: `--modelo m --posicoes 512 --n-amostras 200 1000 --semente 0`); exige GPU |
| **Tempo** | ≈ 3 min na GPU |
| **Saídas** | `results/e01_piloto/diagnostico_temperatura_m.json` |

**Desenho**
- **Posições:** 512 posições do WikiText-103 (teste), com o contexto verdadeiro. São 15 por bloco
  nos 35 blocos do E1, sem reposição, com `numpy.default_rng(0)`, cortadas nas primeiras 512.
- **Amostras:** para cada posição, N vetores da cabeça com o mesmo estado oculto (T = 1),
  decodificados por argmax em blocos de 4 tokens. Pesos fp32 e autocast bf16.
- **Medidas:**
  - blocos distintos;
  - a maior contagem de um mesmo bloco (≥ 2 permite T = 1/2; ≥ 3 permite T = 1/3);
  - se o bloco verdadeiro aparece entre as amostras;
  - o acerto do 1º token.

**Resultado**

| Medida | N = 200 | N = 1000 |
|---|---|---|
| blocos distintos (média) | 192,0 | 945,2 |
| posições com todas as amostras diferentes | **66,6%** | 34,4% |
| posições onde T = 1/2 é possível (contagem ≥ 2) | 33,4% | 65,6% |
| posições onde T = 1/3 é possível (contagem ≥ 3) | 22,3% | 44,1% |
| maior contagem (mediana) | 1 | 2 |
| bloco verdadeiro entre as amostras | 4,3% | 6,3% |
| acerto médio do 1º token | 21,7% | 21,6% |

**Leitura**
- A distribuição sobre blocos de 4 tokens é muito espalhada.
- Com o padrão oficial, a temperatura não tem efeito em 2 de cada 3 posições: a aproximação cai
  para T = 1. Isso explica o E1c e contradiz a recomendação "use T ≤ 0,5 para texto legível".
- Aumentar N ajuda, mas devagar. É o ponto de partida do E5, a temperatura aplicada por prefixo de
  tokens.

---

## E2: barras de erro e comparação pareada

| | |
|---|---|
| **Pergunta** | Qual é o IC 95% da diferença de BrierLM entre CALM-M, L e XL quando a comparação é pareada (mesmos blocos de teste)? Quanto ele é mais estreito que o IC de cada modelo isolado? |
| **Responde a** | Wiky (barras de erro); issue #20; leitura do E1 ("comparações precisam ser pareadas") |
| **Bishop** | §14.1.1 (Monte Carlo), §1.2.6 (seleção de modelos) |
| **Script** | `experiments/e01_piloto/avaliar_brierlm.py` (gera os JSONs) e `experiments/e02_barras_de_erro/comparar.py` (análise, sem modelo) |
| **Comando** | `python experiments/e01_piloto/avaliar_brierlm.py --modelo {m,l,xl} --sementes 1 2 3 4 5 6 7 8 9 10 --verificar --saida <arquivo>`; sementes extras do M em lotes de 10 (`--sementes 11 … 20`, …, até 840, sem `--verificar`); depois `python experiments/e02_barras_de_erro/comparar.py` |
| **Tempo** | Avaliador numa DGX Spark (GB10): ≈ 1 min por lote de 10 sementes no M (77 min para as 840), 68 s no L e 114 s no XL. `comparar.py`: segundos em CPU |
| **Saídas** | `results/e02_barras_de_erro/brierlm/*.json` (um por execução do avaliador), `comparacao.json` e `comparacao.png` |

**Hipótese** (do plano, escrita antes de rodar). O IC da diferença M × L sai bem mais estreito que o IC de
cada modelo, porque os mesmos blocos fáceis e difíceis afetam os dois modelos do mesmo jeito. Isso mostra como o
paper deveria ter reportado as comparações.

**Desenho**
- **Avaliação:** o protocolo do E1 sem mudança (WikiText-103 teste, block_size 8192, 35 blocos, 2 amostras por
  posição, pesos fp32 com autocast bf16), com `--verificar` nas execuções das sementes 1 a 10.
- **Comparação:** as sementes 1 a 10 nos três modelos. Para cada modelo, a média das 10 sementes em cada bloco dá
  uma matriz 35 × 4 (Brier-1..4).
- **Bootstrap pareado:** 10.000 reamostragens dos 35 blocos (semente 0), com **os mesmos índices** nos três
  modelos; em cada uma, calcula-se o BrierLM de cada modelo e as diferenças. Como controle, o mesmo cálculo com um
  sorteio independente de blocos para cada modelo (o que equivale a comparar dois ICs isolados).
- **Ruído de Monte Carlo:** no CALM-M, todas as sementes disponíveis, para medir o desvio entre sementes com
  precisão e conferir que mais sementes não estreitam o IC dos blocos.
- **Fora deste experimento:** a curva BrierLM × block_size (1024 a 8192) do plano. Só há o ponto de 1024 com
  3 sementes, que já está no E1.

**Resultado** (sementes 1 a 10; IC 95% por bootstrap de 10.000 reamostragens dos 35 blocos)

| Modelo | BrierLM | dp entre sementes | IC 95% dos blocos | paper |
|---|---|---|---|---|
| CALM-M | 5,664 | 0,055 | [4,84; 6,51] | 5,72 |
| CALM-L | 6,528 | 0,034 | [5,65; 7,43] | 6,58 |
| CALM-XL | 8,450 | 0,071 | [7,48; 9,44] | 8,53 |

| Diferença | Nossa | Paper | IC 95% pareado | IC 95% com blocos independentes | Razão das larguras | Correlação entre blocos |
|---|---|---|---|---|---|---|
| L − M | +0,864 | +0,86 | **[+0,77; +0,96]** | [−0,41; +2,07] | 12,9× | 0,995 |
| XL − M | +2,786 | +2,81 | **[+2,56; +3,03]** | [+1,46; +4,08] | 5,5× | 0,982 |
| XL − L | +1,922 | +1,95 | **[+1,75; +2,10]** | [+0,58; +3,27] | 7,8× | 0,989 |

- **CALM-M com 840 sementes:** BrierLM de uma semente 5,699 ± 0,055 (quantis 2,5% e 97,5%: 5,60 e 5,81); erro-padrão
  da média de 10 sementes 0,017. O agregado das 840 sementes é 5,699, e o IC dos blocos continua [4,87; 6,55]: mais
  sementes não estreitam a incerteza do conjunto de teste.
- `--verificar` (semente 0) bateu com o `eval_brier` oficial nos três modelos (diferença máxima 0,0).

**Leitura**
- **A hipótese se confirma, com folga.** Pareada, a diferença L − M tem IC [+0,77; +0,96]; comparando ICs isolados,
  ela nem seria distinguível de zero ([−0,41; +2,07]). Os blocos difíceis são difíceis para todos os modelos
  (correlação de 0,98 a 0,995 entre os BrierLM por bloco), e o pareamento cancela essa variação.
- **As diferenças do paper se reproduzem** dentro de 0,03 (L − M, XL − M, XL − L), e os três valores absolutos caem
  dentro do nosso IC.
- **O que muda na leitura do paper:** a vantagem do Transformer-S sobre o CALM-M (6,05 × 5,72, diferença de 0,33) é
  menor que a largura do IC de um modelo só (~1,7), mas um IC pareado da ordem dos nossos (largura ~0,2) bastaria
  para decidir. O paper não publicou os Transformers nem reportou ICs; com os checkpoints públicos, só os CALMs
  podem ser pareados.
- **Ruído de Monte Carlo:** ±0,055 por semente é pequeno perto da incerteza dos blocos (erro-padrão de 0,43 a 0,50). Dez
  sementes já bastam; o que limita as conclusões é ter só 35 blocos de teste.

**Cuidados**
- As sementes 1 a 10 do CALM-M deram 5,664 na Spark e 5,713 na RTX 4050 (E1): GPUs diferentes não reproduzem o
  mesmo sorteio bit a bit. Contra a média de 840 sementes (5,699), a da Spark fica a 2,0 erros-padrão abaixo e a da 4050 a 0,8 acima. Por isso
  as comparações deste experimento usam só execuções da mesma máquina e do mesmo commit.
- O bootstrap trata os 35 blocos como amostra do "texto de teste"; blocos vizinhos do mesmo documento não são
  independentes, então os ICs isolados podem estar um pouco otimistas. O pareamento não depende disso.
- A curva BrierLM × block_size do plano continua por fazer.

---

## E5: regras de amostragem

| | |
|---|---|
| **Pergunta** | Alguma regra de escolha do próximo bloco gera texto melhor que as oficiais (T = 1 e o lote T = 1/2)? Quanto falta para um LM discreto do mesmo tamanho? |
| **Responde a** | issues #14 e #18; E1c e E1d; complementa o E8 e o E9 |
| **Bishop** | §12.3.2 (guloso, top-p, temperatura eq. 12.35, Fig. 12.17); §14.1.1 (Monte Carlo); §14.1.3 (rejeição); §4.2 (colapso na média); §17.1 (gerador com entrada de ruído) |
| **Scripts** | `src/calm_t6/amostragem.py` (as regras); `experiments/e05_amostragem/gerar.py`, `julgar.py`, `diagnostico_ruido.py` |
| **Comando** | `python experiments/e05_amostragem/gerar.py`, depois `julgar.py` e `diagnostico_ruido.py` (padrões: `--modelo m --n-documentos 50 --novos-tokens 64 --semente 0`; diagnóstico `--contextos 64 --ruidos 64`) |
| **Tempo** | geração 43 min (CALM 26 min + Pythia ~16 min); juiz 166 s; diagnóstico 37 s (RTX 4050, com outro programa usando a GPU). Com a máquina livre, numa rodada idêntica antes do commit: 22 min, 75 s e 15 s |
| **Saídas** | `results/e05_amostragem/`: `geracoes.json`, `exemplos.md` (para ler), `metricas.json`, `metricas.md`, `qualidade_repeticao.png`, `diagnostico_ruido.json` |

**Hipótese** (escrita depois de um teste com 4 prompts, antes da rodada completa)
- A regra por prefixo aplica a temperatura muito mais vezes que o lote oficial e deve reduzir a
  perplexidade do juiz em relação a T = 1.
- O prefixo guloso deve repetir mais, como a busca gulosa num LM comum (§12.3.2).
- A média das amostras (controle) e o ruído × 0 devem degenerar ("the the the"), por colapso na
  média (§4.2).
- Nenhuma regra deve chegar perto do Pythia-410M.

**Desenho**
- **Prompts:** 64 tokens do WikiText-103 (teste), em duas janelas por documento: o início (com
  `<|begin_of_text|>`) e o meio (metade do documento, posição múltipla de 4). São os primeiros 50
  documentos com pelo menos 256 tokens, o que exclui só o documento 28 (34 tokens): 100 prompts. A
  referência humana são os 64 tokens seguintes.
- **Geração:** 64 tokens novos (16 passos de K = 4), parando no bloco com EOS. `set_seed(índice do
  prompt)` antes de cada geração, a mesma semente para todos os métodos. Pesos fp32, autocast bf16.
- **Conferência:** o laço de `amostragem.py` reproduz o `generate()` oficial token a token (T = 1 e
  lote T = 1/2, 3 prompts, 6 de 6 idênticos). O script para se não reproduzir.
- **Regras do CALM** (o bloco final é sempre decodificado por argmax):

  | Nome | Regra |
  |---|---|
  | T = 1 (oficial) | uma amostra da cabeça |
  | lote oficial, T = 1/2, N = 200 / 1000 | o `temperature_sampling` oficial: entre os blocos repetidos ≥ 2 vezes, peso C(c, 2); se não houver, cai para T = 1 |
  | **prefixo, T = 1/2** (nova) | as N = 200 amostras estimam p(x_i \| x_<i) token a token; aplica o mesmo peso C(c, 2) no 1º token, depois no 2º entre as amostras que concordam com o 1º, etc. É a temperatura por token de um LM comum (eq. 12.35) |
  | **prefixo guloso / top-p 0,9** (novas) | o mesmo esquema, escolhendo o token mais frequente, ou sorteando no núcleo de 90% das contagens |
  | **ruído × α** (nova) | multiplica o ruído uniforme da cabeça por α = 0,5 ou 0 (α = 0 deixa a cabeça determinística, como o "truque de truncamento" das GANs) |
  | **medoide** (nova) | a amostra com a menor soma de distâncias às outras 199 |
  | média (controle) | decodifica a média das 200 amostras: o que a perda quadrática daria (§4.2) |

- **Referência discreta:** Pythia-410M (EleutherAI, mesmo corpus do CALM, The Pile), revisão
  `9879c9b5`. Recebe o prompt como texto e gera 64 tokens do seu tokenizador, com softmax T = 1 e
  T = 1/2, sem top-k nem top-p.
- **Juiz:** Qwen2.5-0.5B (revisão `060db649`, Apache-2.0), fp32. Lê o prompt e a continuação (os dois
  como texto, tokenizados separadamente) e pontua só a continuação.
- **Métricas:**
  - PPL do juiz = exp(média, sobre os prompts, da NLL média por token), com IC 95% por bootstrap
    sobre os prompts (5000 reamostras, semente 0);
  - Δ NLL = diferença pareada contra T = 1 no mesmo prompt;
  - rep-4: fração de 4-gramas repetidos dentro da continuação;
  - distinct-2: bigramas distintos sobre todas as continuações do método;
  - inícios repetidos: os 3 primeiros tokens coincidem com os de outro prompt;
  - ms por token. Todas as contagens são em tokens do juiz.

**Resultado** (100 prompts; PPL do texto humano real: 14 [13; 16], rep-4 1,2%)

| Regra | PPL do juiz [IC 95%] | Δ NLL vs. T = 1 [IC 95%] | rep-4 | distinct-2 | temperatura aplicada | ms/token |
|---|---|---|---|---|---|---|
| T = 1 (oficial) | 2180 [1881; 2514] | – | 0,1% | 0,84 | – | 20 |
| lote oficial, T = 1/2, N = 200 | 821 [550; 1180] | −0,98 [−1,39; −0,60] | 3,2% | 0,78 | 19% dos passos | 24 |
| lote oficial, T = 1/2, N = 1000 | 93 [62; 135] | −3,16 [−3,55; −2,78] | 10,5% | 0,58 | 58% dos passos | 46 |
| **prefixo, T = 1/2, N = 200** | 364 [286; 454] | −1,79 [−2,06; −1,53] | 3,7% | 0,64 | 52% dos tokens | 25 |
| prefixo guloso, N = 200 | 261 [201; 335] | −2,12 [−2,38; −1,87] | 4,3% | 0,59 | – | 25 |
| prefixo top-p 0,9, N = 200 | 1971 [1721; 2250] | −0,10 [−0,28; 0,08] | 0,1% | 0,83 | – | 24 |
| ruído × 0,5 | 975 [872; 1091] | −0,80 [−0,95; −0,65] | 0,1% | 0,75 | – | 21 |
| ruído × 0 | 64 [54; 74] | −3,53 [−3,75; −3,32] | 11,9% | **0,17** | – | 20 |
| **medoide de N = 200** | 75 [57; 99] | −3,37 [−3,65; −3,09] | 14,1% | 0,47 | – | 21 |
| média de N = 200 (controle) | 7 [5; 12] | −5,69 [−6,11; −5,22] | **71,8%** | 0,06 | – | 20 |
| Pythia-410M, T = 1 | 60 [51; 71] | −3,59 [−3,81; −3,35] | 0,7% | 0,84 | – | 77* |
| Pythia-410M, T = 1/2 | 6 [5; 7] | −5,86 [−6,05; −5,63] | 9,4% | 0,61 | – | 76* |

\* O Pythia usa o `generate()` do Hugging Face, com outro laço. O tempo não é uma comparação justa
(ver E16 no plano). Os tempos são os do JSON, medidos com outro programa usando a GPU. Com a máquina livre,
numa rodada idêntica, eles foram cerca de metade (T = 1: 10 ms; lote N = 1000: 24 ms), com as mesmas proporções.

Comparações pareadas diretas (Δ NLL, IC 95%):
- prefixo T = 1/2 − lote oficial, ambos com N = 200: **−0,81 [−1,19; −0,41]**;
- medoide − lote com N = 1000: −0,21 [−0,61; 0,19], um empate com metade do custo;
- medoide − Pythia T = 1: +0,22 [−0,11; 0,53];
- prefixo guloso − prefixo T = 1/2: −0,33 [−0,65; −0,01].

**Diagnóstico ruído × contexto** (64 contextos verdadeiros × 64 ruídos fixos)

| Medida | Contexto | Ruído (igual para todo contexto) | Interação |
|---|---|---|---|
| fração da variância do latente | 19,5% | **41,4%** | 39,1% |
| variância por vetor (total 112,3) | 21,9 | 46,5 | 43,9 |

- A variância do posterior do VAE nos alvos verdadeiros, E[Σ σ²], é 16,6. O efeito comum do ruído
  (46,5) é 2,8 vezes maior: não é só o ruído inofensivo do alvo z = μ + σ·ε.
- **Concordância do 1º token:** com o mesmo contexto e ruídos diferentes, 24,4%. Com o mesmo ruído
  e contextos diferentes, 4,4%. Com contexto e ruído diferentes (linha de base), 0,9%. O mesmo ruído
  aproxima as saídas de contextos diferentes em 5 vezes.
- **Bloco inteiro:** 3,3%, 0,18% e 0,0%, respectivamente.

**Leitura**
- **A regra importa muito:** do pior para o melhor, a PPL do juiz cai 30 vezes (2180 → 64–75) sem
  mudar um peso do modelo.
- **A temperatura por prefixo funciona como previsto:** com o mesmo N = 200, ela atua em 52% dos
  tokens, contra 19% dos passos no lote oficial, e baixa a NLL em 0,81 [0,41; 1,19] nats por token.
- **Mais barato e tão bom:** o medoide e o ruído × 0 dão a melhor PPL entre as regras do CALM pelo
  custo de T = 1 (~20 ms/token nesta rodada). O medoide empata com o lote N = 1000, que custa o dobro.
- **Por que reduzir o ruído ajuda:** o diagnóstico mostra que 41% da variação da saída da cabeça
  vem de um efeito do ruído que é o mesmo para qualquer contexto. Isso explica o E1c: com a mesma
  semente, prompts diferentes começam com "consolidated to…". Remover ou "centralizar" o ruído tira
  essa parte, que não carrega informação do contexto.
- **Perplexidade baixa não é texto bom (Fig. 12.17):** o controle (média) tem PPL 7, abaixo do
  texto humano, porque repete "the the the" (rep-4 72%). O ruído × 0 tem distinct-2 de 0,17. O
  medoide repete 14% dos 4-gramas, contra 1,2% no texto humano.
- **O texto continua ilegível em todas as regras** (`exemplos.md`). O Pythia-410M com amostragem
  pura (T = 1) tem PPL parecida com a do medoide, mas sem repetição (rep-4 0,7%) e com texto
  coerente. O limite está na distribuição aprendida pelo CALM-M, não só na regra de escolha.
- **Bate com o E9, por outro caminho.** Lá, juízes cegos compararam regras aos pares (CALM-M, N = 2.000):
  - o medoide perde para o lote oficial (preferência 0,20 [0,11; 0,29]);
  - o centróide, que é a nossa "média", perde quase sempre (0,033).

  O juiz LM daqui e os juízes cegos de lá concordam no essencial: baixar a perplexidade com
  repetição não torna o texto coerente. O que o E5 acrescenta é a temperatura por prefixo, o ruído
  × α, a medida de custo e o diagnóstico ruído × contexto.

**Cuidados**
- O juiz (Qwen2.5-0.5B) tem seus próprios vieses: prefere texto frequente e repetitivo. Por isso a
  PPL nunca aparece sozinha.
- Uma semente por prompt. A incerteza do IC é a dos prompts; não medimos a variação entre sementes.
- O BrierLM não serve aqui: ele só é definido para T = 1.
- O Gustavo explorou a temperatura por token e o ruído reduzido fora do repositório, antes do E8
  (diário de 06/12), com a mesma conclusão na geração livre.
- O paper (§8, trabalhos futuros) sugere, sem testar, *"manipulating the scale of the input noise to
  the generative head"*. A ideia do ruído × α é deles; a medida é nossa. Conferido na versão HTML do
  arXiv (v1) em 08/12/2026.

---

## E8: N extremo

| | |
|---|---|
| **Pergunta** | Com N = 5.000 a 20.000 amostras por passo, a temperatura passa a atuar e o texto do CALM fica coerente? |
| **Responde a** | issues #14 e #18 ("use T ≤ 0,5 para texto legível"); E1c/E1d; abre a investigação "por que o CALM não gera texto coerente" (E8–E10) |
| **Bishop** | §12.3.2 (temperatura), §14.1.3 (amostragem por rejeição); E0.3 |
| **Script** | `experiments/e08_n_extremo/gerar.py`, `experiments/e08_n_extremo/figuras.py`; regra em `src/calm_t6/temperatura.py` |
| **Comando** | `python experiments/e08_n_extremo/gerar.py --modelo m --sementes 0 1` (regras padrão: `1:1 2:200 2:2000 2:5000 2:10000 2:20000 3:20000 4:20000`); CALM-L e CALM-XL: o mesmo, com `--modelo l --dtype-pesos fp32` e `--modelo xl --dtype-pesos fp32` (mais `--saida`) |
| **Tempo** | CALM-M: 91 min numa RTX 3050 Laptop 4 GB (pico de 2,96 GB). CALM-L: 29 min; CALM-XL: 32 min, numa DGX Spark (GB10; picos de 5,0 e 11,5 GB) |
| **Saídas** | `results/e08_n_extremo/geracao_{m,l,xl}.json` e `.md`, `n_extremo.png` |

**Hipótese** (escrita antes de rodar, 06/12/2026). A aproximação em lote converge para p(bloco)^(1/T)
quando N → ∞ (Teorema 3 do paper). Se o texto coerente estiver na distribuição do modelo, ele aparece
com N grande. Esperamos:
- o fallback (passos em que a temperatura não atua) cair para perto de 0% com N = 20.000;
- a perplexidade sob o GPT-2 cair com N;
- **mas o texto continuar sem sentido**: gramatical, sem manter o assunto, com cópia do prompt e
  rodapés da Wikipédia. Palpite: o problema está no modelo, não na amostragem;
- T = 1/3 e 1/4 aumentarem repetição e cópia (degeneração típica de temperatura baixa);
- o CALM-L com N = 20.000 sair melhor que o M, mas também não coerente.

**Desenho**
- **Prompts:** os do E1c (3 começos de documentos do WikiText-103 teste, um a cada `len // 3`, primeiras 60
  palavras, + 2 prompts livres), cortados no fim até múltiplo de 4 tokens.
- **Geração:** `generate()` oficial, 4 continuações por prompt, 64 tokens novos, `set_seed(semente)` antes de
  cada geração. A temperatura é a regra oficial do `temperature_sampling`, reescrita em
  `calm_t6.temperatura` para sortear as N amostras da cabeça **oficial** em pedaços de 1.250 (com N = 20.000 e
  4 continuações, o código oficial montaria ≈ 80 GB de logits) e para registrar o diagnóstico de cada passo.
- **Regras:** CALM-M com T = 1 e T = 1/2 com N ∈ {200, 2.000, 5.000, 10.000, 20.000}, além de T = 1/3 e 1/4 com
  N = 20.000, sementes 0 e 1. O plano original previa o CALM-L só com T = 1 e T = 1/2 com N ∈ {200, 20.000}, semente 0,
  em bf16; ele foi cancelado e depois rodado, junto com o XL, com **as mesmas regras e sementes do M** (07/12).
- **Pesos:** os três em fp32 com autocast bf16 (como o E1). O CALM-L em fp32 não cabe na GPU de 4 GB (os pesos
  ocupam ≈ 3,2 GB); por isso L e XL rodaram numa DGX Spark, com o mesmo commit e o repositório limpo.
- **Métricas:** perplexidade da continuação sob o GPT-2 (124M), condicionada ao prompt (média geométrica);
  repetição de 4-gramas; distinct-2 entre as 4 continuações; "the the" por 100 palavras; tokens por segundo;
  por passo, fallback, fração de N do bloco mais votado e blocos distintos. Referência humana: perplexidade
  GPT-2 das ~48 palavras reais que seguem cada prompt do WikiText.
- **Leitura dos textos:** gramatical? mantém o assunto do prompt? não é cópia, rodapé ou loop?

**Resultado** (CALM-M; média de 2 sementes; ppl = média geométrica sobre prompts, continuações e sementes;
"±" = desvio-padrão entre sementes). Execução de 91 min, pico de 2,96 GB, commit 23eaa40 com o repositório limpo.

| Regra | ppl GPT-2 | temperatura não atuou | blocos distintos em N (média) | distinct-2 | repetição 4-gramas | "the the"/100 pal. | tokens/s |
|---|---|---|---|---|---|---|---|
| T = 1 | 2.197 | — | — | 0,960 ± 0,006 | 0,2 ± 0,1% | 0,8 | 826 |
| T = 1/2, N = 200 (padrão) | 1.197 | 79,8% | 191 de 200 | 0,889 ± 0,016 | 4,4 ± 1,2% | 0,9 | 186 |
| T = 1/2, N = 2.000 | 127 | 26,3% | 1.799 de 2.000 | 0,704 ± 0,007 | 10,5 ± 1,1% | 1,5 | 21,9 |
| T = 1/2, N = 5.000 | 55,3 | 8,1% | 4.389 de 5.000 | 0,619 ± 0,000 | 15,5 ± 0,8% | 2,4 | 8,1 |
| T = 1/2, N = 10.000 | 37,6 | 1,1% | 9.159 de 10.000 | 0,568 ± 0,042 | 10,7 ± 3,4% | 2,7 | 3,7 |
| T = 1/2, N = 20.000 | **25,6** | **0,2%** | 17.034 de 20.000 | 0,526 ± 0,038 | 20,1 ± 6,1% | 3,3 | **1,8** |
| T = 1/3, N = 20.000 | 16,1 | 0,0% | 16.403 de 20.000 | 0,467 ± 0,011 | 23,2 ± 0,3% | 1,9 | 1,8 |
| T = 1/4, N = 20.000 | 16,2 | 0,2% | 16.888 de 20.000 | 0,443 ± 0,013 | 23,7 ± 2,0% | 2,5 | 1,8 |
| *texto humano (continuação real)* | *21,8* | | | | | | |

- Mesmo com N = 20.000, o bloco mais votado aparece só ~35 vezes (mediana; 0,18% de N): a distribuição do modelo
  sobre blocos de 4 tokens continua muito espalhada, mas há repetição suficiente para a temperatura atuar.
- Referência humana por prompt (ppl GPT-2 das ~48 palavras reais seguintes): 38,5; 21,9; 12,3.
- **Textos** (`geracao_m.md`, semente 0). Com N = 2.000 (prompt "Manila"): *"…the temple fen police station in the the
  the city of the temple, namely theÉ. Silverhe Inst…"*. Com N = 20.000, T = 1/2: *"…in the same of the middle of the
  12th century as well as the middle of the the 15th century. It has been known as the of the city of the Philippines
  from the 6th century to the 20th century…"*. Prompt "Supervised learning…", N = 20.000: *"…However, it is
  difficult to determine the first of three elements in the theory. However, it is difficult to determine the first of
  three elements in the…"*. Prompt "Robert Boulter", T = 1/3: *"…He was also located in the United States, the United
  States, the United States and the United Kingdom…"*.

**Resultado com o CALM-L e o CALM-XL** (mesmo protocolo; DGX Spark, commit 23eaa40 com o repositório limpo).
Cada célula traz M / L / XL.

| Regra | ppl GPT-2 | temperatura não atuou | distinct-2 | repetição 4-gramas |
|---|---|---|---|---|
| T = 1 | 2.197 / 2.328 / 2.180 | — | 0,960 / 0,970 / 0,974 | 0,2 / 0,0 / 0,0% |
| T = 1/2, N = 200 (padrão) | 1.197 / 1.274 / 716 | 79,8 / 83,4 / 70,5% | 0,889 / 0,919 / 0,872 | 4,4 / 2,9 / 5,7% |
| T = 1/2, N = 2.000 | 127 / 30,2 / **17,1** | 26,3 / 14,5 / 8,0% | 0,704 / 0,603 / 0,566 | 10,5 / 17,3 / 17,9% |
| T = 1/2, N = 5.000 | 55,3 / 17,1 / 15,0 | 8,1 / 3,0 / 3,9% | 0,619 / 0,554 / 0,549 | 15,5 / 16,6 / 18,1% |
| T = 1/2, N = 10.000 | 37,6 / 16,9 / 11,6 | 1,1 / 1,4 / 0,5% | 0,568 / 0,548 / 0,551 | 10,7 / 15,6 / 17,7% |
| T = 1/2, N = 20.000 | 25,6 / 16,0 / 13,1 | 0,2 / 0,2 / 0,2% | 0,526 / 0,515 / 0,544 | 20,1 / 20,0 / 14,7% |
| T = 1/3, N = 20.000 | 16,1 / 10,5 / 6,9 | 0,0 / 0,2 / 0,2% | 0,467 / 0,458 / 0,425 | 23,2 / 25,2 / 28,4% |
| T = 1/4, N = 20.000 | 16,2 / 7,2 / 6,0 | 0,2 / 0,5 / 0,0% | 0,443 / 0,383 / 0,348 | 23,7 / 34,6 / 34,3% |
| *texto humano* | *21,8* | | | |

- Com N = 20.000, o bloco mais votado aparece 35 / 68,5 / 74 vezes (mediana): a distribuição concentra um pouco
  mais com a escala, mas continua espalhada (blocos distintos ≈ 17.000 de 20.000 nos três).
- "the the" por 100 palavras com N = 20.000: 3,3 / 1,1 / 0,46 (com T = 1: 0,83 / 0,61 / 0,11).
- Tokens por segundo com N = 20.000: L 6,1 e XL 5,4 na Spark, contra 1.242 e 637 com T = 1 na mesma máquina
  (~200× e ~120× mais lento).
- **Textos do XL** (`geracao_xl.md`, N = 20.000, T = 1/2, semente 0). Prompt "Manila": *"…In the United States, the
  city is located in the United States United States. The city is located in the southern coast of the
  Philippines…"*. Prompt "Goiânia": *"…It is a town of Argentina, in the population of 100,000, and is the most
  largest town in the state of Hiara…"*.

**Leitura**
- **A salada de palavras era problema de amostragem.** Com N grande a temperatura passa a atuar em praticamente
  todos os passos e o texto fica gramatical e no assunto geral do prompt (Manila → Filipinas, Goiânia → Brasil, ator →
  filme). Isso contraria o palpite da hipótese ("o texto continua sem sentido porque o problema é do modelo") quanto à
  gramática.
- **A falta de sentido não se resolve com amostragem.** Lida no regime em que a temperatura atua, a distribuição do
  modelo produz frases genéricas, sem conteúdo, com loops e rodapés da Wikipédia. A perplexidade chega ao nível do
  texto humano (25,6 × 21,8) e passa dele com T = 1/3 (16,1) **por repetição**, não por qualidade: distinct-2 cai de
  0,96 para 0,44 e a repetição de 4-gramas sobe para ~24%.
- **O custo anula a vantagem do CALM:** 1,8 tokens/s com N = 20.000 contra 826 com T = 1 (~460× mais lento). O
  argumento central do paper é gerar com 4× menos passos.
- **"the the" aparece também com a regra oficial e N grande** (2–3 por 100 palavras; ~0 em texto humano): não é
  efeito de uma regra de amostragem específica. Hipótese para o próximo experimento: os blocos de 4 tokens não se
  encaixam na fronteira.
- **Pergunta em aberto:** texto genérico e repetitivo com temperatura baixa é comum em qualquer LM pequeno. Para
  saber se é "do CALM" ou "do tamanho", falta a mesma medida num modelo discreto de porte parecido treinado no
  Pile (Pythia-410M), que junta com o E6.
- **Escala (L e XL) ajuda a amostragem, não o conteúdo.** Com o modelo maior a temperatura passa a atuar com N
  menor (com N = 2.000, o fallback cai de 26% no M para 8% no XL, e a perplexidade de 127 para 17). Mas o texto
  continua genérico e factualmente solto (Goiânia vira "cidade da Argentina"; Manila fica "nos Estados Unidos"),
  e com T ≤ 1/3 a repetição de 4-gramas sobe para 25–35%. É o que a hipótese previa para o L ("melhor que o M,
  mas não coerente"), agora também no XL.
- **O "the the" cai com a escala** (3,3 → 0,46 por 100 palavras com N = 20.000): a hipótese da fronteira entre
  blocos, se valer, pesa menos nos modelos maiores.

**Cuidados**
- A perplexidade sob outro modelo favorece repetição (copiar o prompt dá valor baixíssimo); os textos no `.md`
  fazem parte da evidência.
- 5 prompts e 2 sementes: o objetivo é a tendência com N, não uma estimativa precisa.
- L e XL rodaram em outro hardware (GB10): os tokens por segundo só se comparam dentro da mesma máquina.

### E8, ampliação para 64 prompts

| | |
|---|---|
| **Pergunta** | O padrão do E8 (5 prompts) se mantém com 64 prompts? |
| **Script** | gerações: `experiments/e09_coerencia/backlog/bk_e8-{m,l,xl}-64/gerar.py` (cópia do `gerar.py` do E8, rodada fora do repositório com a biblioteca no commit 23eaa40); agregação: `experiments/e08_n_extremo/ampliacao_64.py` |
| **Comando** | gerações: ver `bk_spark.txt` no backlog do E9 (`--modelo l --inicio 0/32 --n-prompts 32`; `--modelo xl` em duas partes por regra); agregação: `python experiments/e08_n_extremo/ampliacao_64.py` |
| **Saídas** | `results/e08_n_extremo/ampliacao_64/` (`bk_e8-*.json` e `.md` das gerações; `resumo.json` e `resumo.md`) |

**Por que existe.** As gerações foram feitas no backlog do laço do E9 para montar pares cegos para o juiz (XL com voto
contra a Pythia; escada M < L < XL). Os pares ainda não foram julgados. Aqui entram só as métricas automáticas do E8. Não
houve hipótese registrada para esta agregação: o objetivo é conferir se o padrão do E8 se mantém numa amostra maior.

**Desenho.** O mesmo do E8 (pesos fp32 com autocast bf16, 4 continuações, 64 tokens novos, semente 0, temperatura oficial
em pedaços, ppl GPT-2), com três diferenças:
- **Prompts:** os 64 primeiros da lista `prompts_320.json` (sha256 `ca0b98ac…fa03f`), cada um com 128 tokens de um
  documento do WikiText-103 teste, sem prompts livres. A referência humana são os 64 tokens seguintes. Não são os 5
  prompts do E8; os números absolutos não se comparam um a um.
- **Regras:** T = 1, T = 1/2 com N ∈ {2.000; 20.000} e T = 1/4 com N = 20.000.
- **Partes:** cada modelo rodou em duas partes (L: 32 + 32 prompts; XL: uma parte por grupo de regras), juntadas pelo
  `ampliacao_64.py`, que refaz a ppl geométrica a partir de cada geração e confere com o resumo de cada parte.

**Resultado** (CALM-M, L e XL, 64 prompts × 4 continuações). Entre parênteses, o valor do E8 com 5 prompts, para comparar a
tendência.

| Regra | ppl GPT-2 M | ppl GPT-2 L | ppl GPT-2 XL | temperatura não atuou M / L / XL | distinct-2 M / L / XL | repetição 4-gramas M / L / XL |
|---|---|---|---|---|---|---|
| T = 1 | 1.909 (2.197) | 2.153 (2.328) | 1.990 (2.180) | — | 0,963 / 0,958 / 0,974 | 0,1 / 0,1 / 0,1% |
| T = 1/2, N = 2.000 | 63,8 (127) | 43,8 (30,2) | 23,9 (17,1) | 21,5 / 15,9 / 11,2% | 0,627 / 0,621 / 0,590 | 12,9 / 12,8 / 13,2% |
| T = 1/2, N = 20.000 | 21,0 (25,6) | 16,7 (16,0) | 13,3 (13,1) | 0,1 / 0,2 / 0,1% | 0,533 / 0,541 / 0,523 | 16,6 / 16,5 / 17,6% |
| T = 1/4, N = 20.000 | 12,9 (16,2) | 11,5 (7,2) | 9,3 (6,0) | 0,1 / 0,2 / 0,2% | 0,427 / 0,405 / 0,417 | 24,2 / 26,0 / 22,4% |
| *texto humano* | *29,3 (21,8)* | *29,3 (21,8)* | *29,3 (21,8)* | | | |

- "The the" por 100 palavras com N = 20.000: M 1,97, L 0,76, XL 0,39 (cai com a escala, como no E8).

**Leitura**
- **O padrão do E8 se mantém com 64 prompts.** Com N = 20.000 a temperatura atua em praticamente todos os passos, e a ppl
  GPT-2 cai abaixo da do texto humano (M 21,0, L 16,7, XL 13,3 contra 29,3). Com T = 1/4 ela cai ainda mais, por
  repetição (22–26% de 4-gramas repetidos; distinct-2 ~0,41). Com N = 2.000 só o XL fica abaixo do humano.
- **A escada M > L > XL aparece em todas as regras com temperatura** (ppl e fallback), como no E8.
- Com N = 20.000 os valores praticamente repetem os do E8 com 5 prompts. Com N = 2.000 e T = 1/4 eles diferem mais, mas os
  prompts e a referência humana são outros.
- A qualidade do conteúdo (coerência, fatos) não é medida aqui. É o que os pares do juiz do backlog vão medir.

**Cuidados**
- As gerações rodaram fora do repositório, por uma cópia do `gerar.py` do E8 com prompts diferentes. O commit registrado
  (23eaa40) é o da biblioteca `calm_t6`.
- Uma semente só. A ppl sob o GPT-2 favorece repetição, como no E8.

---

## E9: investigação de coerência

| | |
|---|---|
| **Pergunta** | Por que o CALM não gera texto coerente, e o que barato corrige isso? Onde está o déficit: entrada, autoencoder, cabeça, amostrador, backbone, treino ou avaliação? |
| **Responde a** | issues #14 e #18 (texto ruim); E1c, E1d e E8 (com N = 20.000 o texto fica gramatical, mas sem conteúdo); continua a investigação aberta no E8 |
| **Bishop** | §12.3.2 (amostragem), §14.1 (Monte Carlo e rejeição), §19.2 (VAE), §4.2 e §6.5 (média condicional e alvos multimodais) |
| **Script** | `experiments/e09_coerencia/` (um item por pasta; código copiado como executado, com caminhos trocados por marcadores) |
| **Comando** | um por item; ver o `PLANO.md` de cada item e as linhas de fila (`fila_*.txt`, `rN_*.txt`) |
| **Tempo** | R1: 48 min (Spark). R4: 73 min (Spark 26,5; RTX 3050 46,6). R5: 53,6 min (Spark 18,6; 3050 35,0). R2 e R3 não mediram nos relatórios; pela soma de `meta.segundos_total` dos JSONs, ≈ 99 min (Spark) e ≈ 64 min (Spark 44,8; 3050 19,2). DGX Spark (GB10) para o CALM; RTX 3050 4 GB para GPT-2, Pythia e brinquedos; CPU para o N0 |
| **Saídas** | `results/e09_coerencia/` (`r1_*` a `r5_*`, `bk_*`, `n0/`), `MANIFESTO_fora_do_git.md`; relatórios em `experiments/e09_coerencia/rodadaN/RELATORIO.md`; síntese em [investigacao-coerencia.md](investigacao-coerencia.md) |

**Hipótese.** Registrada por item antes de rodar, no `PLANO.md` de cada um.

**Desenho**
- **Laço:** 5 rodadas automáticas em 06 e 07/12/2026, com 68 itens, mais 7 itens de backlog (ampliação de amostra) enfileirados
  depois da R5. Cada rodada tem uma carteira com todos os ramos da pipeline (A entrada, B autoencoder, C cabeça, D amostrador,
  E backbone/escala, F treino, G avaliação), teto de 40% da GPU por ramo e níveis de custo N0 (CPU), N1 (≤ 10 min de GPU) e N2
  (30–60 min). N3 (treino) foi liberado, mas nenhuma rota passou no critério.
- **Por item:** pergunta, previsão numérica, métrica principal, guardas, controle pareado (mesmos prompts e sementes) e critério de
  promoção, gravados no `PLANO.md` antes de rodar. Uma mudança por vez.
- **Juízes:** subagentes Claude cegos, por escolha forçada pareada, com âncoras (humano × loop, pares idênticos, Pythia-410m).
  2 juízes a partir da R4.
- **Validação:** analistas aplicam o critério registrado; validadores adversariais (bug, métrica, recálculo) tentam derrubar cada
  conclusão; um crítico lista lacunas; o sintetizador escreve o relatório e a carteira seguinte. As correções pós-validação estão
  em `experiments/e09_coerencia/ESTADO_LACO.md` e prevalecem sobre o texto original dos relatórios.
- **Modelos:** CALM-M, L e XL (pesos fp32, autocast bf16, como no E1); referências Pythia-410m, Pythia-1b, GPT-2 e
  Llama-3.2-1B. Prompts e posições do WikiText-103.

**Resultado** (vereditos pós-validação; a tabela de todos os itens está em [investigacao-coerencia.md](investigacao-coerencia.md#todos-os-itens))
- **O déficit está na distribuição do modelo, não na busca.** Com T = 1 exato dos dois lados, a Pythia-410m vence o CALM-XL por
  59-0-1 nos 2 juízes cegos (r3_G-T1, r4_G-juiz2). Vence também o XL com a melhor busca do E8 (voto N = 20.000): 0,93, Wilson
  [0,78; 0,98], também sem loops (r5_D-busca; 5 prompts).
- **As amostras do CALM são combinações implausíveis de palavras válidas, desde o primeiro bloco.** A amostra típica do XL fica
  −20,4 [−21,0; −19,7] nats/bloco abaixo da da Pythia sob a Pythia-1b, em 298/298 posições abertas (r4_C-vazamento), e
  −19,6 [−20,3; −18,9] sob o Llama-3.2-1B nativo (r5_G-pontuador). Mesma massa no bloco verdadeiro (0,93 [0,70; 1,36]), metade da
  cobertura (2,23 [1,75; 2,94] com n = 128) (r4_E-cobertura).
- **O erro não se acumula:** a lacuna é plana ao longo da geração, fim/início 0,99 [0,74; 1,36] (r4_G-deriva).
- **A votação com N = 200 quase nunca age** (E1d, E8), e nenhum amostrador testado melhora a coerência: centróide 0,033
  [0,008; 0,063] e medoide 0,20 [0,11; 0,29] contra o oficial, KDE −0,39 [−0,67; −0,11], penalidade latente, filtros e voto
  canônico sem efeito.
- **Não é bug:** paridade Spark × 3050 de 99,994% dos blocos, KV-cache igual ao forward, autoencoder embutido igual ao avulso,
  tokens especiais em 0,13%.
- **A cabeça não melhora com capacidade nem com mais treino no mesmo objetivo.** Cabeça 4× maior: energy score 4×/1× 0,998
  [0,9975; 0,9984] (H-sonda). Continuar o treino da cabeça era adaptação de domínio: no Pile, 0,058 [0,011; 0,120] do ganho
  obtido no WikiText (r4_F-dominio).
- **Na R5, o decoder por argmax foi descartado como gargalo:** decodificar em conjunto ganha +2,42 [2,00; 2,79] nats/bloco, mas é
  prior de frequência, com PMI +0,13 [−0,14; 0,37] (controle exploratório). Centro e forma (anisotropia) da nuvem da cabeça erram
  e interagem: no mesmo traço, 12% de acerto exato contra 41% do ruído isotrópico (60/60 posições); só o centro custa −11,8
  [−14,2; −9,7] nats/bloco (r5_B-cabeca-vs-decoder).
- **Nenhuma intervenção chegou a N2.** No brinquedo, ES + λ·CE não corrige a falta de dependência (fração de moldes 0,217 → 0,021
  e 0,035), e a cabeça autorregressiva e o ES com β = 0,25 também não passaram nos critérios registrados.

**Leitura**
- O defeito está na distribuição que o modelo põe sobre os blocos: a cabeça sorteia z cujo centro e cuja forma caem mal em
  relação à geometria do decoder, e o resultado são blocos de palavras válidas que não combinam entre si nem com o contexto. Não
  é busca, temperatura, formato, bug nem acúmulo de erro.
- Nada depois da cabeça (amostrador, filtro, decodificação conjunta, recentragem) recupera o ajuste ao contexto. O que sobra
  está em h ou na forma como a cabeça transforma h em z sob o energy score, e o laço não separou as duas coisas: um oráculo
  Pythia prevê pouco da média de z (R² 0,162) e a sonda linear em h é intermediária.
- Por isso a investigação **não** autoriza dizer "é limite do modelo", "é culpa da cabeça" (como fato estabelecido) ou "falta
  treino". O que se pode dizer, e os números de cada frase, está na seção "O que dizer e o que não dizer" da síntese.
- **Confirmado no backlog (08/12):** o energy score reage muito menos à destruição da conjunta do que à distorção das marginais.
  Por ponto de acerto por token perdido, a razão de custo é 8,4 [6,5; 11,5] e 19,3 [15,0; 26,6] no M (marginais ×1,1 e ×1,2),
  9,4 e 21,9 no L, 10,6 e 22,0 no XL (922 posições; critério registrado atendido nos três; a razão XL/M fica em [0,5; 2]).
  Na R4 era exploratório (62 posições, só no M).
- **Também no backlog:** "mesma massa, metade da cobertura" se confirma em 3.000 posições novas (Pythia/XL 2,35 [2,11; 2,64];
  massa 0,88 [0,75; 1,04]), e a cobertura cresce M < L < XL (L/M 1,18 [1,10; 1,28]; XL/L 1,43 [1,32; 1,56]). A previsão de
  déficit maior no 1º token falhou: Pythia/XL vai de 1,17 (k = 1) a 1,51 (k = 4).

**Cuidados**
- **Os scripts rodaram fora do repositório.** O commit registrado nos JSONs (`23eaa40`, com `repositorio_modificado: false`) é o
  da biblioteca `calm_t6` que eles importaram, não o do script. O código em `experiments/e09_coerencia/` é a cópia congelada do
  que rodou e não roda sem ajustar caminhos.
- **Os commits foram feitos depois da execução.** Quem prova o registro prévio são os `PLANO.md`, que trazem no cabeçalho a data e
  a frase "registrado antes de rodar". A hora aparece em poucos deles, e alguns receberam depois seções marcadas (revisão, emenda,
  resultados N0); a hora de modificação dos arquivos não serve de prova.
- **A contaminação nunca foi controlada:** o WikiText-103 está no Pile, em que o CALM e a Pythia foram treinados. O XL repete o bloco
  verdadeiro em 30% das posições do topo. Os números de vazamento e cobertura valem com essa ressalva.
- **Juízes:** os itens da R3 (inclusive o 59/60 original) tiveram 1 juiz; da R4 em diante, 2 juízes, mas do mesmo modelo. A
  concordância cai para 0,718 fora dos pares triviais, e o "juiz 3" da R5 não é verificável. O r5_D-busca usa só 5 prompts.
- **Números exploratórios estão marcados como tal** (controles não registrados antes, como o PMI da decodificação conjunta; a
  sensibilidade do energy score à conjunta, exploratória na R4, foi confirmada no backlog). A escala da dependência (M < L < XL) não está estabelecida.
- Do backlog, a sensibilidade do energy score e a cobertura foram analisadas em 08/12 (`*_analise.json`; os scripts não gravam o bloco
  `meta`, e o commit e o comando estão na mensagem do commit das análises). `bk_T1-juiz-320` e `bk_vazamento-cabeca-decoder-escala`
  seguem sem análise; os `bk_e8-*-64` entram como ampliação do E8. O experimento "decisivo" virou o E10. JSONs > 5 MB, `.pt` e `.npy`/`.npz` ficaram
  fora do git (manifesto com sha256).

---

## E10: experimento decisivo

| | |
|---|---|
| **Pergunta** | (A) A cabeça não expressa o que o backbone sabe, ou (B) o próprio h é pobre? |
| **Responde a** | E9 (o que sobrou depois das 5 rodadas está "em h ou na forma como a cabeça transforma h em z"; a sonda linear da R5 ficou intermediária) |
| **Bishop** | §5.4.4 (softmax e entropia cruzada: as sondas são regressão logística multiclasse), §12.3 (modelos autorregressivos), §1.2.6 (comparação pareada) |
| **Script** | `experiments/e10_decisivo/` (código copiado como executado, com caminhos trocados por marcadores) |
| **Comando** | um por item; ver o `PLANO.md` (o adendo ou complemento de cada versão) e as linhas `fila_dec*.txt` |
| **Tempo** | DGX Spark (GB10), soma dos tempos gravados nos JSONs: v2 com dados e smoke ≈ 3,8 h; v3 ≈ 3,6 h; v4 ≈ 34 min; v4b ≈ 1,6 h; v5 ≈ 2,6 h; v6 ≈ 2,7 h; v7 com o piso ≈ 1,6 h; v7L ≈ 1,8 h; braço Llama ≈ 1,0 h; referência longa do Llama ≈ 2,0 h; CALM-L ≈ 1,9 h; CALM-XL ≈ 2,0 h; total ≈ 25 h. Julgamentos e conferência humana: sem GPU |
| **Saídas** | `results/e10_decisivo/dec_*.json` e `MANIFESTO_fora_do_git.md`; julgamentos em `experiments/e10_decisivo/julgamento_{v3,v7,v7L,v7L_l,v7L_xl}/`; conferência humana em `experiments/e10_decisivo/conferencia_humana/` e `results/e10_decisivo/conferencia_humana_{respostas,analise}.json`; relatório em `experiments/e10_decisivo/RELATORIO.md` |

**Hipótese.** Registrada no `PLANO.md` antes de qualquer código, e para cada versão num adendo ou complemento gravado antes de
rodar. Em relação à versão do PLANO que entrou com a v2–v6, entraram os complementos 3 (08/12 11:12, corrida longa v7L),
4 (11:55, julgamento da v7), 5 (16:25, corrida longa da referência) e 6 (~17:00, CALM-L e CALM-XL), todos marcados "ANTES"
de rodar ou de julgar. Uma linha
antiga foi editada no laço: o horário do complemento 2 passou de "10:40" para "~10:12" (o `ESTADO_LACO.md` registra essa revisão
às 10:15).

**Desenho**
- **Leitura sobre o backbone congelado.** Os estados h são os mesmos que a cabeça oficial recebe: no CALM-M, h_j prevê o
  bloco j + 1 (4 tokens); na Pythia-410m (fp32), o último estado oculto na posição 4j + 3. A leitura vai de h direto
  para tokens, com entropia cruzada, sem passar pelo autoencoder.
- **Controle positivo:** a Pythia-410m, com a mesma leitura e a mesma receita. Na v2 e na v3 o critério era
  C = BPB(Pythia + leitura)/BPB(Pythia completa) ≤ 1,25; da v4 à v6, a sonda k = 1 da Pythia não pode passar da
  Pythia completa no 1º token + 0,05 bit. Controle reprovado → sem veredito.
- **Treino:** fluxo do Pile (`dec_dados`), mesma ordem e mesma receita nos braços.
- **Avaliação:** conjunto inédito de 2026 (141 documentos, 742.151 bytes, publicados depois do treino dos modelos e sem
  nenhum 13-grama em comum com o WikiText-103) e o WikiText-103 teste. IC 95% por bootstrap pareado por documento (5.000).
- **Versões:**
  - v2: leitura autorregressiva (transformer 6 × 512) treinada do zero;
  - v3: a mesma leitura, ancorada no vocabulário congelado do backbone (Adendo 4);
  - v4: sondas lineares por posição, logits_k = E·(A_k h + b_k), com E fixa (o unembedding na Pythia, os embeddings de
    entrada no CALM), 700 passos (Adendo 5);
  - v4b: melhor camada de cada modelo e linha de base só com embeddings dos últimos tokens (Adendo 6);
  - v5: as sondas da v4 com 3.500 passos (Adendo 7);
  - v6: E treinável nos dois braços, a mesma classe de funções (Adendo 8);
  - 9a: julgamento cego exploratório dos textos da v3 (Adendo 9a);
  - **v7** (Adendo 9 e complementos 1 e 2): a leitura é um LM pré-treinado no mesmo tokenizer do CALM, o Llama-3.2-1B congelado,
    com LoRA (r = 16, em q e v) e h projetado em 4 vetores de prefixo; cada bloco é uma sequência independente, então a leitura
    só vê o contexto por h. **Piso:** a mesma leitura com um vetor constante no lugar de h. **Teto:** o Llama-1B completo, vendo
    o contexto. Medida: **F_calm = (BPB_piso − BPB_calm)/(BPB_piso − BPB_teto)**. Regra: A se F ≥ 0,80; B se F ≤ 0,50;
    intermediário entre os dois. Validade: com h de outro documento, F ≤ 0,10. Parada por platô, com teto de 2.000 passos;
  - **v7L** (complemento 3): a mesma leitura até o platô, com teto de 6.000 passos. Se a classe divergir da v7, prevalece a v7L;
  - **braço Llama** (Adendo 9): a mesma leitura sobre o vetor único de um LM comum (último estado do Llama-1B, que vê o contexto).
    Regra: F_calm ≥ F_llama − 0,05 → o h do CALM entrega tanto quanto esse vetor; F_calm ≤ F_llama − 0,20 → reforça B; entre os
    dois → não qualifica. Qualifica a classe, não a muda;
  - **referência longa do Llama** (complemento 5): o braço Llama com a receita e os tetos da v7L, até o platô. A comparação
    que vale passa a ser F_calm(v7L) − F_llama(longa), com a mesma regra;
  - **escala** (complemento 6): a mesma leitura da v7L sobre o h do CALM-L (d_h 1536) e do CALM-XL (d_h 2560), com o mesmo
    piso, o mesmo teto e os mesmos textos (o tokenizer é o mesmo nos três). Regra: "a escala conserta o h" se
    F_XL ≥ F_llama(longa) − 0,05; "a escala ajuda pouco" se F_XL − F_M < 0,05. Julgamento cego das gerações: X1 (leitura sobre
    o L ou o XL × leitura sobre o M) e X2 (× Pythia-410m), com os mesmos controles;
  - **conferência humana**: 24 pares do julgamento da v7L (K1, K2, K3 e controles), em 6 blocos de 4, num formulário on-line
    respondido por colegas de turma, com os textos em tradução literal para o português;
  - **julgamentos v7 e v7L** (complemento 4): pares K1 (leitura × cabeça oficial), K2 (leitura × Pythia) e K3 (leitura × leitura
    da v3), 64 prompts cada, T = 1, 2 juízes cegos, com controles. Leitura registrada: K1 ≥ 0,70 nos dois juízes confirma que a
    cabeça oficial desperdiça o h.
- **Critério das sondas (Adendo 5, mantido na v5 e na v6):** Δ_k = bits_k(CALM) − bits_k(Pythia), em bits por token, no inédito.
  **A** se Δ_k ≤ +0,3 em k = 1..4; **B** se Δ_k ≥ +1,0 em pelo menos 2 posições; **intermediário** nos outros casos; "fronteira"
  se algum IC cruza o limiar que decide; "frágil" se o veredito muda no WikiText ou sem `wikipedia_2026`. Guarda de
  convergência: queda > 0,10 bit nos últimos 30% do treino. Regra da v6: se Δ_1 cair ≥ 1,0 bit da v5 para a v6, a âncora
  explicava o gap; se cair < 0,3, não explica.

**Resultado** (inédito 2026)

*Sondas e leituras do zero (v2 a v6).* Δ_k em bits/token, CALM − Pythia, IC 95%.

| Versão | Leitor | Controle positivo | Veredito | Δ_1 | Δ_2 | Δ_3 | Δ_4 |
|---|---|---|---|---|---|---|---|
| v2 | leitura AR do zero | reprovado: C = 2,00 [1,97; 2,03] | só exploratória (R = 0,950 [0,946; 0,953]) | — | — | — | — |
| v3 | leitura AR ancorada | reprovado: C = 1,84 [1,82; 1,87] | só exploratória (R = 0,957 [0,950; 0,962]) | — | — | — | — |
| v4 | sonda linear, E fixa, 700 passos | passa (3,926 = 3,926) | intermediário | +2,99 [2,92; 3,06] | +0,58 [0,49; 0,68] | +0,50 [0,41; 0,59] | +0,59 [0,49; 0,69] |
| v4b | melhor camada (a última nos dois) | passa | intermediário (igual à v4) | +2,99 | +0,58 | +0,50 | +0,59 |
| v5 | v4 com 3.500 passos | passa | intermediário (fronteira) | +2,62 [2,56; 2,68] | +0,41 [0,32; 0,50] | +0,31 [0,23; 0,39] | +0,39 [0,31; 0,47] |
| v6 | E treinável | passa | intermediário | +2,34 [2,27; 2,40] | +0,18 [0,09; 0,27] | +0,08 [−0,01; 0,15] | +0,14 [0,06; 0,21] |

- **Por byte** (Δ em bits/byte, k = 2..4): v4 +0,03 [0,01; 0,05] / −0,01 [−0,03; 0,01] / +0,00 [−0,02; 0,02]; v6 −0,04
  [−0,06; −0,03] / −0,09 [−0,10; −0,07] / −0,08 [−0,10; −0,07]. Em k = 1, v6 +0,43 [0,42; 0,45]. O CALM usa 5,01 bytes por token;
  a Pythia, 4,77.
- **Sensibilidade:** WikiText e inédito sem `wikipedia_2026` dão intermediário em todas as versões, e o veredito auxiliar
  por bytes não diverge. No WikiText, a v5 e a v6 dão o CALM melhor em k = 2..4 (v6: −0,71 / −0,74 / −0,52 bits/token).
- **Regra da v6:** Δ_1 caiu 0,28 [0,27; 0,30] da v5 para a v6, menos que 0,3: a âncora fixa não explica o gap do 1º token.
- **Guarda de convergência:** falha da v4 à v6. Queda nos últimos 30%: v4 CALM 0,12–0,20 e Pythia (k ≥ 2) 0,25–0,35;
  v5 CALM 0,09–0,16 e Pythia 0,05–0,13; v6 CALM 0,09–0,12 e Pythia 0,05–0,12 (só k = 1 converge na v5 e na v6).
- **v4b:** a melhor camada na validação foi a última nos dois modelos. **Tendência v4 → v5** (cenários, não IC): Δ_1 fica
  ≥ +1,6 em todos; Δ_2..4 entre −0,2 e +0,36 no limite.

*Leitura com decoder pré-treinado (v7, v7L e braço Llama).*

| Versão | Medida | Parada | Veredito | BPB no inédito |
|---|---|---|---|---|
| v7 | F_calm = 0,605 [0,599; 0,610] | teto de 2.000 passos, ainda melhorando 0,15 bit | intermediário, com F = limite inferior | 1,123 [1,101; 1,144] |
| v7L | F_calm = **0,627 [0,621; 0,633]** | platô (4.250 passos com o resfriamento) | **intermediário** (prevalece) | 1,099 [1,078; 1,120] |
| braço Llama | F_llama = 0,745 [0,739; 0,751] | teto de 2.000 passos, ainda melhorando 0,19 bit | F_calm(v7) − F_llama = −0,140 [−0,145; −0,136]: não qualifica | 0,976 [0,956; 0,996] |
| referência longa do Llama | F_llama = **0,775 [0,769; 0,780]** | platô (4.250 passos) | F_calm(v7L) − F_llama = −0,148 [−0,153; −0,144]: não qualifica | 0,945 [0,925; 0,964] |
| v7L sobre o CALM-L | F_L = 0,666 [0,660; 0,672] | platô (4.250 passos) | intermediário | 1,059 [1,038; 1,079] |
| v7L sobre o CALM-XL | F_XL = 0,719 [0,714; 0,725] | platô (4.250 passos) | intermediário; F_XL − F_llama = −0,056, na fronteira da margem de −0,05 | 1,003 [0,982; 1,023] |

- **Piso e teto:** piso sem h 1,753 (parou por platô, 1.500 passos); teto Llama-1B completo 0,710. **Réguas no mesmo eixo F:**
  Pythia-70m 0,656; Pythia-160m 0,775; Pythia-410m 0,887; Pythia-1b 0,930.
- **Validade:** com h de outro documento, F = −0,48 [−0,49; −0,47] (≤ 0,10); ordem teto < CALM < piso. Não é fronteira nem frágil:
  WikiText 0,542 (v7) e 0,568 (v7L); inédito sem `wikipedia_2026` 0,607 e 0,629.
- **Escala:** F_M 0,627 < F_L 0,666 < F_XL 0,719 < F_llama 0,775, todos por platô. F_XL − F_M = +0,092 (não é "ajuda pouco").
  F_XL − F_llama = −0,056: fica a 0,006 da margem de −0,05 de "a escala conserta" e não a atinge (o IC de F_XL vai até
  0,725, o valor da margem; a diferença não tem IC pareado no JSON). Razão F_calm(v7L)/F_llama = 0,81; F_llama empata com a
  Pythia-160m (0,775). O CALM-L fica no nível da Pythia-70m (0,656); o XL, entre a 70m e a 160m.
- **Por posição k:** v7L (M) bits [5,82; 5,53; 5,38; 5,29], F [0,72; 0,62; 0,55; 0,50]; CALM-L bits [5,55; 5,28; 5,22; 5,16],
  F [0,75; 0,67; 0,60; 0,54]; CALM-XL bits [5,17; 4,99; 4,98; 4,95], F [0,80; 0,72; 0,65; 0,60]. Braço Llama: 2.000 passos
  [4,32; 5,01; 5,12; 5,10]; referência longa [4,14; 4,83; 4,98; 4,97], F [0,93; 0,75; 0,65; 0,59]. O Llama completo gasta
  3,54 bits no 1º token.
- **Validade e sensibilidade da escala:** com h de outro documento, F = −0,52 (L) e −0,57 (XL); WikiText 0,615 (L), 0,675 (XL)
  e 0,672 (Llama, longa); inédito sem `wikipedia_2026` 0,668 (L) e 0,723 (XL). Nenhum é fronteira nem frágil.
- **BrierLM** (protocolo do E1): leitura v7 1,07 [0,71; 1,40], contra 5,61 [4,80; 6,47] da cabeça oficial recalculada.

*Julgamentos cegos* (por juiz: preferência pelo primeiro lado do par, entre não-empates; na média dos 2 juízes, com IC por prompt, cada empate conta meio ponto, por isso ela pode ficar abaixo dos dois juízes).

| Julgamento | Par | Juiz 1 | Juiz 2 | Média |
|---|---|---|---|---|
| 9a (v3) | J1: leitura v3 × cabeça oficial | 0,86 (55-9) | 0,97 (33-1, 30 empates) | 0,805 [0,746; 0,859] |
| v7 | K1: leitura v7 × cabeça oficial | 0,97 (62-2) | 1,00 (50-0, 14 empates) | 0,93 [0,89; 0,97] |
| v7 | K2: leitura v7 × Pythia-410m | 0,06 (4-60) | 0,02 (1-62) | 0,04 [0,01; 0,08] |
| v7 | K3: leitura v7 × leitura v3 | 0,94 (60-4) | 0,92 (47-4) | 0,89 [0,84; 0,93] |
| v7L | K1: leitura v7L × cabeça oficial | 1,00 (64-0) | 0,98 (58-1) | 0,97 [0,95; 0,99] |
| v7L | K2: leitura v7L × Pythia-410m | 0,09 (6-58) | 0,08 (5-59) | 0,09 [0,03; 0,16] |
| v7L | K3: leitura v7L × leitura v3 | 0,92 (59-5) | 0,91 (52-5) | 0,90 [0,84; 0,95] |
| escala L | X1: leitura sobre o L × leitura sobre o M | 0,54 (32-27, 5 empates) | 0,50 (29-29, 6 empates) | 0,52 [0,41; 0,63] |
| escala L | X2: leitura sobre o L × Pythia-410m | 0,05 (3-61) | 0,06 (4-60) | 0,05 [0,01; 0,11] |
| escala XL | X1: leitura sobre o XL × leitura sobre o M | 0,66 (42-22) | 0,72 (33-13, 18 empates) | 0,66 [0,57; 0,74] |
| escala XL | X2: leitura sobre o XL × Pythia-410m | 0,20 (13-51) | 0,125 (8-56) | 0,16 [0,09; 0,25] |

- **Notas de 1 a 5** (juiz 1 / juiz 2): cabeça oficial 1,0–1,05; leitura v7 2,11 / 1,83; leitura v7L 2,41 / 1,89; Pythia-410m
  3,27 / 3,08 (v7) e 3,36 / 2,88 (v7L).
- **Notas na escala** (juiz 1 / juiz 2): leitura sobre o XL 2,02 / 1,64 contra a do M 1,83 / 1,38 (X1); Pythia 2,78 / 2,48 (X2
  do XL). Leitura sobre o L 1,64 / 1,75 contra a do M 1,42 / 1,62 (X1); Pythia 2,69 / 2,59 (X2 do L).
- **Controles:** pares idênticos com 12/12 empates em todos os julgamentos; Pythia × cabeça oficial 8/8 para a Pythia, exceto o
  juiz 2 da v7L (7/8). Concordância entre juízes no K1: 0,78 (v7) e 0,91 (v7L); na v3, 0,47; no X1, 0,53 (XL) e 0,73 (L).

*Conferência humana pela turma* (parcial: 15 respostas, 60 julgamentos, blocos 1, 3, 4, 5 e 6; o bloco 2 não teve respostas;
coletada em 08/12 à noite; recalculada por `conferencia_humana/analisar.py`).

| Par | Vitórias da leitura v7L | Derrotas | Empates | Preferência (Wilson 95%) | Juízes, nos 64 pares |
|---|---|---|---|---|---|
| K1: leitura × cabeça oficial | 16 | 1 | 4 | 0,94 [0,73; 0,99] | 1,00 e 0,98 |
| K2: leitura × Pythia-410m | 6 | 12 | 3 | 0,33 [0,16; 0,56] | 0,09 e 0,08 |
| K3: leitura v7L × leitura v3 | 8 | 1 | 0 | 0,89 [0,56; 0,98] | 0,92 e 0,91 |

- **Controles:** pares idênticos 5/5 empates; Pythia × cabeça oficial 3-0, mais 1 empate.
- **Concordância com os juízes**, pergunta a pergunta: 0,73 (44 de 60) com o juiz 1 e 0,68 (41 de 60) com o juiz 2.

**Leitura**
- **Veredito pelo critério registrado: intermediário**, nas sondas (v4 a v6) e na leitura pré-treinada (v7 e v7L, no M, no L e no
  XL: 0,50 < F < 0,80). Pelo complemento 3, prevalece a v7L do M, que convergiu por platô: F_calm = 0,627 [0,621; 0,633].
- **Não é busca, temperatura, decoder, bug nem erro acumulado** (E9).
- **A cabeça oficial desperdiça informação que está no h.** O mesmo h, com outra leitura, gera texto preferido em 86–97% dos pares
  (v3), 97–100% (v7) e 98–100% (v7L), com 2 juízes cegos e controles corretos (um erro em 8 no juiz 2 da v7L). Os humanos
  confirmam: 16 a 1 para a leitura, 0,94 [0,73; 0,99].
- **O h entrega bem menos que um LM comum do mesmo tamanho.** F_calm = 0,627 fica logo abaixo da Pythia-70m (0,656); a
  Pythia-410m tem 0,887. O texto da melhor leitura ainda perde para a Pythia em ~91% dos pares para os juízes; os humanos são
  menos severos (a leitura vence em 0,33 [0,16; 0,56]), mas também preferem a Pythia.
- **O h melhora com o tamanho, mas nem o XL alcança o vetor do Llama.** F_M 0,627 < F_L 0,666 < F_XL 0,719 < F_llama 0,775.
  O XL fica 0,056 abaixo do Llama, na fronteira da margem registrada de 0,05, sem atingi-la; pela regra, a escala ajuda (+0,092
  do M ao XL), mas não "conserta" o h. Em texto, só o XL se distingue do M (0,66 [0,57; 0,74]; o L empata, 0,52 [0,41; 0,63]),
  e todos perdem para a Pythia (a leitura vence em 0,05 no L, 0,09 no M e 0,16 no XL, na média dos juízes).
- **Parte da lacuna vem do formato "um vetor para 4 tokens" e da própria leitura.** Nem o vetor do Llama chega ao teto: pela mesma
  leitura, até o platô, ele dá F = 0,775, o nível da Pythia-160m, e no 1º token fica 0,60 bit atrás do Llama completo (4,14 contra
  3,54 bits). F_calm(v7L) − F_llama = −0,148 [−0,153; −0,144], o que não qualifica pela regra (nem "tanto quanto um LM comum",
  nem "reforça B").
- **Escala do juiz** (ordinal, ordem de grandeza): cabeça oficial ~1,0; melhor leitura ~2,0–2,2; Pythia ~3,1–3,2. Trocar a cabeça
  fecha cerca de metade da distância.
- **Nas sondas lineares (v4 a v6):** o gap em k = 1 é robusto (≥ +2,3 bits/token) e a âncora treinável não o explica; em k ≥ 2 o
  gap encolhe a cada melhoria da sonda, e por byte k = 2..4 praticamente empata (|Δ| ≤ 0,09 bit/byte).

**Cuidados**
- **F é limite inferior** do que h contém: no 1º token, a leitura não extrai tudo o que o vetor do Llama comprovadamente tem (4,14
  bits na referência longa, contra 3,54 do Llama completo). As sondas lineares (v4 a v6) também só dão um limite inferior, e a guarda de convergência
  delas falha em todas as versões.
- **A cabeça oficial acerta o bloco exato muito mais que a leitura:** cerca de 1% contra 0,02% dos blocos inteiros, ~50× (diagnóstico
  na CPU registrado no `ESTADO_LACO.md`, 08/12 13:09), e BrierLM 5,61 contra 1,07 da leitura v7. Há informação "de moda" no h
  que F não mede, e o BrierLM ordena os dois ao contrário do juiz e da log-verossimilhança.
- **A comparação com o Llama usa as corridas longas**, todas paradas por platô (M, L, XL e Llama), com o mesmo piso e o mesmo teto.
  As diferenças entre escalas (F_XL − F_llama, F_XL − F_M) saem de avaliações separadas e não têm IC pareado no JSON; o
  "−0,056" do XL está a 0,006 da margem e deve ser lido como fronteira.
- **O CALM-L e o CALM-XL só foram testados com a v7L** (sem sondas lineares nem as demais versões). A projeção de h cresce com
  d_h (8,4 M → 12,6 M → 21 M parâmetros), o que favorece levemente os modelos maiores.
- **Os juízes são modelos**, com 64 prompts e uma só configuração de geração (T = 1). O modelo de cada juiz não ficou registrado nos
  arquivos de notas.
- **A conferência humana é parcial e pequena:** 15 respostas e 60 julgamentos, sem o bloco 2. Os textos foram mostrados em
  tradução literal para o português, então o estímulo não é idêntico ao dos juízes. Os respondentes são colegas de turma, sem
  controle de quem respondeu. O formulário ficou na conta pessoal do Gustavo, e o link não vai para o repositório. O 9a usou a leitura fraca da v3 (C = 1,84), com notas no piso e concordância de 0,47.
- **O mecanismo** (o objetivo de treino da cabeça, o energy score) é a hipótese mais provável, mas não foi demonstrado por intervenção.
- **A v2 e a v3 tiveram o controle positivo reprovado** e são só exploratórias. O limite combinado previsto no complemento 3 (k = 1
  da sonda v6 com k = 2..4 da v7) não aparece nos JSONs nem no relatório.
- **O PLANO foi editado ao longo do processo**, com adendos e complementos (até o 6) marcados "ANTES de rodar"; uma linha antiga
  (o horário do complemento 2) foi corrigida depois. O que prova o registro prévio é o texto dos adendos, com data e hora; as cópias anteriores
  ficaram em `_saida_teste/` (fora do git).
- **Os commits vêm depois da execução**, e **os scripts rodaram fora do repositório**: o commit 23eaa40 dos JSONs é o da
  biblioteca `calm_t6`. Os scripts da v7 no repositório estão na versão do complemento 6, que rodou a referência longa, o L e o
  XL; a v7, a v7L e o braço Llama de 2.000 passos rodaram com a versão anterior, que fica no histórico do git (a diferença é só
  a do complemento 6).
- O WikiText está no Pile (contaminação nos dois backbones); a decisão usa o inédito 2026, cujo texto (`textos.jsonl`) é de
  terceiros e ficou fora do git (manifesto com sha256).

---

## E13: o K do autoencoder

| | |
|---|---|
| **Pergunta** | O que muda no autoencoder do CALM quando cada vetor guarda K = 1, 2, 3, 8 ou 16 tokens em vez de 4, com o mesmo latente de 128 dimensões e o mesmo orçamento de treino? |
| **Responde a** | pedido do grupo de 08/12/2026; paper §7.1–7.2 (figura do K) |
| **Bishop** | §19.1 (autoencoders), §19.1.4 (denoising), §19.2 (VAE e o termo KL); §7.3 (AdamW) |
| **Scripts** | `experiments/e13_k_autoencoder/treinar_ae.py` (um K por vez) e `avaliar_ae.py` (todos) |
| **Comando** | `python experiments/e13_k_autoencoder/treinar_ae.py --k K --passos 1000` para K = 4, 2, 8, 16, 1, 3; `treinar_ae.py --k 8 --passos 3000 --rotulo _longo`; depois `python experiments/e13_k_autoencoder/avaliar_ae.py`. Exige GPU |
| **Tempo** | treino: 15–20 min por K com 1000 passos (~17 mil tokens/s); K = 8 com 3000 passos: 100,7 min (~8 mil tokens/s, com outro programa usando a GPU). Avaliação de todos: 12 min (7 autoencoders) e 31 min (8, com a GPU dividida) |
| **Saídas** | `results/e13_k_autoencoder/`: `treino_k{K}.json` (curva de validação e config de cada treino), `avaliacao.json`, `avaliacao.md`, `reconstrucao_por_k.png`, `resumo_por_k.png`. Pesos em `checkpoints/e13/ae_k{K}/` (fora do git) |

**Hipótese** (do plano, antes de rodar). Sem ruído, a reconstrução fica alta até K = 8. A robustez
cai com K, e o número de dimensões ativas sobe.

**Desenho**
- **O que depende de K:** só duas camadas do autoencoder, `encoder.squeeze_layer` (K·512 → 512) e
  `decoder.expand_layer` (512 → K·512). Todo o resto age em um token ou em um vetor por vez.
- **Partida quente:** todas as outras camadas vêm do autoencoder oficial (K = 4). As duas camadas de
  K recomeçam do zero, com a inicialização do código oficial, **inclusive no controle K = 4**. Assim
  todo K parte do mesmo ponto.
- **Congelado:** a matriz de vocabulário (embedding = lm_head, 128 257 × 512, 66M parâmetros).
  Treináveis: 8,6M (K = 1), 9,1M (2), 9,6M (3), 10,2M (4), 12,3M (8), 16,5M (16).
- **Perda (a oficial):** K·CE + 0,001·KL, com corte do KL em 0,5 por dimensão. 15% dos tokens de
  entrada são zerados e há dropout de 15% no latente (§19.1.4, §19.2).
- **Otimização:**
  - AdamW, lr 3e-4 com aquecimento linear de 100 passos e depois constante; β = (0,9; 0,95);
    weight decay 0,1 só nos pesos com 2 ou mais dimensões; corte do gradiente em 1,0;
  - pesos fp32 e autocast bf16;
  - `torch.manual_seed(0)` e `numpy.default_rng(0)`.
- **Orçamento igual em tokens:** 1000 passos de 16 384 tokens (8 microlotes de 2048), ou 16,4M
  tokens. Cada microlote tem ⌊2048/K⌋ blocos; com K = 3, são 682 blocos (2046 tokens). K = 8 vê
  metade dos blocos de K = 4. O oficial viu ~15B tokens da Pile (§7.1), ~900× mais.
- **Dados de treino:** WikiText-103 (treino, raw, por documento), `EleutherAI/wikitext_document_level`
  na revisão fixada em `calm_t6.data.WIKITEXT_TREINO`. Tokenizador do CALM, um
  `<|begin_of_text|>` por documento, tudo concatenado (120M tokens). Blocos de K tokens em posições
  sorteadas com reposição: os 16,4M tokens são ~14% do conjunto.
- **Validação durante o treino:** a cada 250 passos, 65 536 tokens do WikiText-103 (validação), em
  posições sorteadas com `default_rng(1234)`, decodificando μ.
- **Avaliação final (`avaliar_ae.py`):** os mesmos 35 blocos de 8192 tokens do E1 (WikiText-103,
  teste) concatenados e cortados em blocos de K tokens, com a sobra final descartada. Pesos fp32 sem
  autocast, decodificação por argmax, `set_seed(0)`. Medidas:
  - acerto por token e do bloco inteiro decodificando μ e z = μ + σ·ε (o alvo que o CALM aprende a
    prever);
  - robustez: o acerto com z = μ + s·ε, para s de 0 a 1,5, como no E1b;
  - σ médio, KL por dimensão (sem corte) e dimensões ativas (variância de μ entre os blocos > 0,01);
  - a fração de blocos de K tokens que aparecem uma única vez no teste.
- **Rodada extra:** K = 8 com 3000 passos (3× o orçamento), porque a curva de validação de K = 8
  ainda subia no passo 1000.

**Resultado: treino** (validação a cada 250 passos: 65 536 tokens do WikiText-103 validação, decodificando μ)

| K | acerto/token no passo 250 | 500 | 750 | 1000 | bloco inteiro no passo 1000 | tempo |
|---|---|---|---|---|---|---|
| 1 | 99,983% | 99,991% | 99,991% | 99,989% | 99,99% | 15,0 min |
| 2 | 99,919% | 99,968% | 99,983% | 99,989% | 99,98% | 16,6 min |
| 3 | 99,852% | 99,910% | 99,925% | 99,928% | 99,83% | 16,0 min |
| 4 (controle) | 99,686% | 99,875% | 99,892% | 99,902% | 99,71% | 16,2 min |
| 8 | 92,711% | 97,560% | 98,538% | 99,034% | 93,51% | 16,9 min |
| 16 | 66,098% | 79,211% | 84,087% | 86,676% | 13,87% | 19,6 min |
| 8, 3000 passos | 92,711% | 97,560% | 98,538% | 99,034% | 93,51% | 100,7 min¹ |

Na rodada de 3000 passos, os 1000 primeiros repetem a rodada curta bit a bit (mesma semente, lr constante). Depois:
99,271% (passo 1250), 99,437% (1500), 99,577% (2000), 99,661% (2500) e **99,730%** no passo 3000, com **98,45%** dos
blocos inteiros. ¹ A ~8 mil tokens/s, metade da velocidade das outras, porque outro programa usava a GPU ao mesmo tempo.

**Resultado: avaliação** (WikiText-103 teste, 286 720 tokens cortados em blocos de K; acerto por token, salvo
indicação; z = μ + s·ε)

| autoencoder | sem ruído (μ) | bloco inteiro (z do posterior) | s = 0,5 | s = 1,0 | σ médio | KL por dimensão | blocos que aparecem 1 vez no teste |
|---|---|---|---|---|---|---|---|
| oficial (K = 4, ~900× mais tokens) | 99,987% | 99,95% | 99,96% | 61,8% | 0,347 | 1,03 | 90% |
| K = 1 | 99,988% | 99,99% | 99,99% | 88,8% | 0,534 | 0,44 | 2% |
| K = 2 | 99,984% | 99,97% | 99,98% | 79,4% | 0,456 | 0,65 | 39% |
| K = 3 | 99,970% | 99,92% | 99,93% | 82,9% | 0,361 | 0,98 | 75% |
| K = 4 (controle) | 99,963% | 99,87% | 99,80% | 78,0% | 0,295 | 1,26 | 90% |
| K = 8 | 99,095% | 93,39% | 95,41% | 54,1% | 0,087 | 2,65 | 100% |
| K = 16 | 86,240% | 13,80% | 73,19% | 30,6% | 0,041 | 3,52 | 100% |
| K = 8, 3000 passos | 99,771% | 98,29% | 97,68% | 49,7% | 0,099 | 2,48 | 100% |

Dimensões ativas (variância de μ > 0,01): 128 de 128 em todos os autoencoders.

**Leitura**
- **Até K = 4, 128 dimensões guardam os tokens quase sem erro.** K = 1 a 4 ficam entre 99,96% e 99,99% por
  token, perto do oficial (99,987%) com ~900× menos treino.
- **K = 8 começa a perder, e K = 16 não cabe.** K = 8 acerta 99,1% dos tokens, mas só 93% dos blocos inteiros.
  K = 16 acerta 86% e 14%, respectivamente. Bate com o relato da issue #20 de que o autoencoder vira a restrição com
  8 dimensões por token.
- **A robustez cai com K, e é ela que o CALM usa.** A cabeça nunca acerta o vetor exato (§2.2 do paper; E9). Com
  s = 0,5, K ≤ 4 perde no máximo 0,2 ponto, K = 8 perde 3,7 e K = 16 perde 13. Com s = 1,0, K = 1 ainda acerta 89%,
  K = 4 acerta 78%, K = 8 acerta 54% e K = 16 acerta 31%. Há uma inversão entre K = 2 e K = 3 em s = 1,0.
- **O mecanismo está no VAE (Bishop §19.2).** A perda troca KL por reconstrução. Com mais tokens no mesmo vetor, o
  encoder estreita o posterior e paga mais KL:
  - σ médio: 0,53 (K = 1) → 0,30 (K = 4) → 0,09 (K = 8) → 0,04 (K = 16);
  - KL por dimensão: 0,44 → 1,26 → 2,65 → 3,52 nats.

  O latente fica mais "afiado" e tolera menos erro, justamente a propriedade que o denoising (§19.1.4) e o ruído do
  VAE tinham dado ao CALM. Não é efeito de escala: a raiz da média de μ² cresce com K (≈ 0,59 com K = 1 e ≈ 1,28 com
  K = 16, estimada a partir do KL e de σ), e mesmo assim a robustez cai.
- **K maior aprende mais devagar.** Com K ≤ 4, o acerto passa de 99,6% já no passo 250. K = 8 estava em 92,7% e ainda
  subia no passo 1000; K = 16 foi de 66% para 87%.
- **Com 3× o treino, K = 8 chega perto de K = 4, mas não alcança.** Na avaliação, o erro por token cai de 0,9% para
  0,23% e o de bloco inteiro de 6,6% para 1,7%; com s = 0,5, o acerto sobe de 95,4% para 97,7%. O K = 4 com 1000
  passos erra 0,04% dos tokens e 0,13% dos blocos e acerta 99,8% com s = 0,5, tendo visto menos blocos (4,1M contra
  6,1M). Parte da diferença é orçamento, parte é capacidade.
  - Com s = 1,0 a rodada longa fica um pouco pior (49,7% contra 54,1%). O σ médio subiu (0,087 → 0,099) e o KL caiu
    (2,65 → 2,48): mais treino afrouxou um pouco o posterior. Uma leitura possível (§19.1.4) é que o decoder se
    especializa no ruído que vê no treino (σ ≈ 0,1 mais o dropout do latente), bem menor que s = 1,0. Com uma
    semente, essa diferença pode ser só variação.
- **O que isso diz sobre o sistema** (junto com o E13b). K maior reduz o custo do backbone (L/K passos), mas tem três
  custos:
  1. o latente aguenta menos erro da cabeça;
  2. a distribuição de blocos fica mais espalhada (todos os blocos de 8 tokens do teste são únicos);
  3. a temperatura em lote deixa de funcionar.

  Isso dá uma explicação mecânica para a queda com K = 8 que o paper atribui à "capacidade do modelo" (§7.2). Com
  K = 2, o autoencoder é pelo menos tão bom quanto o de K = 4 em todas as medidas, ao custo de 2× mais passos no
  backbone. O paper relata uma perda "marginal" de K = 2 para K = 1 no sistema completo.
- **Hipótese:**
  - "reconstrução alta até K = 8": confirmada em parte (99,1% por token, mas 93% dos blocos; com 3× o treino,
    99,8% e 98%);
  - "a robustez cai com K": confirmada;
  - "as dimensões ativas sobem": não deu para medir, porque com o limiar de 0,01 todas as 128 estão ativas em todo K.
    O KL por dimensão, que sobe com K, mostra o mesmo efeito por outro ângulo.

**Cuidados**
- Orçamento pequeno (16,4M tokens, ~0,1% do oficial) e uma semente por K. O controle K = 4 fica 0,024 ponto abaixo
  do oficial sem ruído e é mais robusto com s = 1,0 (78% contra 62%). Em parte, é a escala do latente (raiz da
  média de μ² ≈ 1,00 contra 0,90); os dados também diferem (WikiText contra Pile).
- O ruído s é absoluto, como no E1b e no paper. A escala de μ muda com K. A estimativa da raiz da média de μ² supõe
  σ constante em cada dimensão: é aproximada.
- O latente fixo em 128 é uma escolha. O paper usa 32K, e no desenho dele K = 8 e K = 16 teriam mais espaço.
- Não há backbone por K, então não há BrierLM por K. A ligação com o sistema vem do E13b e da tabela do plano.
- **Registro:** os treinos rodaram antes do commit do código, com o nome provisório E8. Os `treino_k*.json` têm
  `repositorio_modificado: true` e o comando com a pasta antiga (`experiments/e08_k_autoencoder/`); o código
  commitado só difere nos nomes. A avaliação rodou de novo com o repositório limpo (commit cb0db49) e deu os mesmos
  números, bit a bit. O K = 8 com 3000 passos rodou limpo.

---

## E13b: o K e a temperatura

| | |
|---|---|
| **Pergunta** | Mesmo com um modelo bom, a temperatura em lote do CALM funcionaria para cada K? No E1d ela falhou em 2 de cada 3 posições com K = 4: quanto disso é do K e quanto é do CALM-M? |
| **Responde a** | pedido do grupo de 08/12/2026 (o K do autoencoder); E1d; issues #14 e #18 |
| **Bishop** | §14.1.3 (rejeição); §14.1.1 (estimador de Monte Carlo); §12.3.2 (temperatura) |
| **Script** | `experiments/e13_k_autoencoder/temperatura_por_k.py` |
| **Comando** | `python experiments/e13_k_autoencoder/temperatura_por_k.py` (sem argumentos; constantes no topo do script); exige GPU |
| **Tempo** | 44 a 61 min na RTX 4050 (duas rodadas iguais) |
| **Saídas** | `results/e13_k_autoencoder/temperatura_por_k.json` e `temperatura_por_k.png` |

**Hipótese** (do plano, antes de rodar). A chance de duas amostras coincidirem cai depressa com K.
Parte das falhas do E1d vem do próprio K = 4, e não só do CALM-M.

**Desenho**
- **Modelo "perfeito":** o Pythia-410M, um LM discreto treinado no mesmo corpus do CALM (Pile).
  Amostras dele são amostras exatas da sua própria distribuição de blocos p(x₁, …, x_K | contexto),
  sem autoencoder nem cabeça contínua. Ele faz o papel de um CALM que modelasse os blocos sem erro.
- **Posições:** 256 posições do WikiText-103 (teste), sorteadas sem reposição com
  `numpy.default_rng(0)` entre os documentos tokenizados pelo Pythia e concatenados com
  `<|endoftext|>`. Contexto: os 128 tokens anteriores.
- **Amostras:** para cada posição, 1000 continuações de 16 tokens, com softmax em T = 1, sem top-k e
  sem top-p, e semente `torch.Generator(0)`. A amostra de K tokens é o prefixo de tamanho K da
  continuação, para K = 1, 2, 3, 4, 6, 8, 12 e 16. As primeiras 200 imitam o padrão oficial (N = 200).
- **Medidas por K:**
  - fração das posições com algum bloco repetido ≥ 2 vezes entre 200 amostras (T = 1/2 possível) e
    ≥ 3 vezes (T = 1/3);
  - o mesmo para ≥ 2 vezes com N = 1000;
  - blocos distintos;
  - se o bloco verdadeiro aparece entre as 200;
  - a probabilidade de colisão Σₓ p(x)², estimada sem viés com N = 1000 por Σ c(c − 1) / (N(N − 1)).
    É a taxa de aceitação de um par na rejeição exata para T = 1/2 (E0.3). É também o termo que o
    BrierLM estima com 2 amostras (E0.2).
- **Comparação:** o CALM-M real com K = 4 vem do E1d (N = 200).
- **Cálculo:** pesos e contas em bf16, softmax em fp32. Lotes de 50 amostras reaproveitando o cache
  K/V do contexto.
- **Tokenizadores:** são diferentes (GPT-NeoX no Pythia, Llama 3 no CALM), mas os tokens têm o mesmo
  tamanho no WikiText-103 (teste): 4,49 e 4,46 caracteres por token. Um bloco de K tokens cobre o
  mesmo trecho de texto nos dois.

**Resultado** (256 posições; N = 200, salvo indicação)

| K | T = 1/2 possível | T = 1/3 possível | T = 1/2 com N = 1000 | blocos distintos | bloco verdadeiro entre as 200 | colisão Σp² (média) | colisão (mediana) |
|---|---|---|---|---|---|---|---|
| 1 | 100% | 100% | 100% | 54,0 | 76,6% | 0,287 | 0,161 |
| 2 | 100% | 99,6% | 100% | 115,5 | 48,0% | 0,090 | 0,022 |
| 3 | 99,6% | 93,4% | 100% | 157,4 | 28,5% | 0,032 | 0,0046 |
| **4** | **93,8%** | **71,5%** | 100% | 180,1 | 14,5% | 0,015 | 0,0008 |
| 6 | 50,0% | 24,6% | 89,5% | 195,1 | 3,9% | 0,0047 | 0 |
| 8 | 18,4% | 6,2% | 53,9% | 198,3 | 1,2% | 0,0033 | 0 |
| 12 | 3,5% | 2,0% | 12,9% | 199,2 | 0% | 0,0029 | 0 |
| 16 | 1,2% | 0,4% | 5,1% | 199,4 | 0% | 0,0021 | 0 |
| **CALM-M, K = 4 (E1d)** | **33,4%** | **22,3%** | 65,6% | 192,0 | 4,3% | – | – |

Acerto médio do 1º token: Pythia 30,0%; CALM-M 21,7% (E1d).

**Leitura**
- **O K limita a temperatura mesmo com um modelo bom.** Até K = 4 a aproximação em lote quase
  sempre funciona (94% das posições com N = 200). Com K = 8 ela funciona em 18%, e com K ≥ 12 quase
  nunca, mesmo com N = 1000. É um custo de aumentar K que o paper não mostra. O paper só relata a
  queda de desempenho com K = 8 (§7.2).
- **Com K = 4, a falha do E1d é do CALM-M.** O Pythia permite T = 1/2 em 94% das posições; o CALM-M,
  em 33%. Em todas as medidas, o CALM-M com K = 4 se parece com o Pythia com K ≈ 6:
  - T = 1/3: 22% contra 25%;
  - bloco verdadeiro entre as amostras: 4,3% contra 3,9%;
  - blocos distintos: 192 contra 195.

  A distribuição de blocos que a cabeça aprendeu é tão espalhada quanto a de blocos 50% maiores.
  Bate com o diagnóstico do E5: o ruído da cabeça pesa mais que o contexto.
- **A colisão é muito desigual entre posições.** Com K = 4, a média é 0,015, mas a mediana é 0,0008.
  Poucas posições fáceis (fim de frase, "Category:", datas) concentram as colisões. Na mediana, a
  rejeição exata para T = 1/2 precisaria de ~1250 pares por bloco aceito, o que confirma o E0.3 no
  texto real.
- **Por que a regra por prefixo do E5 funciona:** ela compara um token por vez. Com K = 1 a colisão é
  0,29, e o 1º token se repete em 100% das posições.

**Cuidados**
- O Pythia não é a distribuição verdadeira; é um LM do tamanho do CALM-M. Um modelo melhor seria
  mais concentrado, com mais colisões, e a curva subiria. Os números valem "para um modelo da
  qualidade do Pythia-410M".
- O contexto difere: aqui são 128 tokens. No E1d, o contexto ia do início do bloco de 8192 tokens
  do E1 até a posição. O Pythia, com menos contexto, está em desvantagem e mesmo assim é mais
  concentrado que o CALM-M.
- As posições também diferem (E1d: 512; aqui: 256 outras). Os intervalos não foram calculados; com
  256 posições, o erro-padrão de uma fração de 50% é ~3 pontos.
- Amostragem em bf16: os logits têm ~3 algarismos significativos. Para as frações acima, o efeito é
  desprezível.

**Histórico.** A primeira rodada (pesos fp32 com autocast, lotes de 100) passou dos 6 GB da GPU. O
Windows passou 3,2 GB para a memória compartilhada (RAM pelo PCIe) sem dar erro, e o laço ficou ~12×
mais lento: 4 h 17 min sem terminar, até ser interrompido. A versão final usa pesos bf16, lotes de 50
e `torch.cuda.set_per_process_memory_fraction(0.8)`, para dar OOM em vez de vazar. Essa versão rodou duas
vezes: uma antes do commit, com o nome provisório E8b, e outra com o repositório limpo (commit cb0db49), que é a do
JSON. Os resultados são idênticos bit a bit.

---

## Modelo de ficha (para os próximos experimentos)

Copie o bloco abaixo, preencha e mantenha a tabela do topo deste arquivo e a do
[plano](plano-de-experimentos.md) em dia.

```markdown
## EN: título curto

| | |
|---|---|
| **Pergunta** | uma frase, que se responde com um número |
| **Responde a** | crítica do revisor ou issue |
| **Bishop** | seções |
| **Script** | `experiments/eNN_nome/script.py` |
| **Comando** | linha exata, com todos os argumentos |
| **Tempo** | tempo e hardware |
| **Saídas** | arquivos em `results/eNN_nome/` |

**Hipótese.** o que esperamos e por quê, escrito ANTES de rodar.

**Desenho.** dados (fonte, tamanho, divisão, sementes); modelo (arquitetura, o que está congelado);
treino (otimizador, lr, agenda, lote, passos, regularização); controle (o que muda em relação a
ele, e só isso); avaliação (métrica, protocolo, sementes, barras de erro).

**Resultado.** tabela com média ± dp e IC; para comparações, o IC da diferença pareada.

**Leitura.** o que o número responde à pergunta.

**Cuidados.** limitações e o que NÃO concluir.

**Histórico.** versões anteriores que não deram certo e por quê.
```
