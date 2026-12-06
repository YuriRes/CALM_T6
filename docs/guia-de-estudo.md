# Guia de estudo: o que saber para apresentar o CALM

Para o grupo do trabalho final de Aprendizado de Máquina Supervisionado (UFG).
Referência principal: **Bishop & Bishop, *Deep Learning: Foundations and Concepts*, Springer, 2024**.
As seções (§) e equações foram conferidas no PDF do livro. Leituras de fora do livro estão marcadas com ➕.
Os experimentos citados (E0.1 a E1d) têm ficha completa, com parâmetros e tabelas, em
[experimentos.md](experimentos.md).

---

## 1. A ideia em uma frase (o fio da apresentação)

> **O objetivo do aprendizado supervisionado é modelar uma distribuição condicional p(t|x)** (Bishop §6.5.1).

Um modelo de linguagem comum faz isso como **classificação**: o alvo é o próximo token, a saída é
um softmax e o treino minimiza a entropia cruzada, que é máxima verossimilhança (§5.4.4, §6.4.3).

O CALM troca o alvo: prevê um **vetor contínuo** z ∈ ℝ¹²⁸ que resume os próximos K = 4 tokens.
O problema vira uma **regressão**. Só que p(z | contexto) é **multimodal** (há vários jeitos
plausíveis de continuar o texto), e a regressão com perda quadrática devolve a **média condicional**
(§4.2, eq. 4.37). A média de vários vetores plausíveis não decodifica para texto nenhum (§6.5.1,
Fig. 6.17). Todo o resto do paper sai desse problema:

| Problema criado pela troca | Solução do CALM | Onde estudar |
|---|---|---|
| A média de vetores plausíveis é um vetor implausível | **cabeça geradora** (ruído + MLP) em vez de regressão | §4.2, §6.5, §16.4.4 |
| Sem softmax não há verossimilhança para treinar | **energy loss**: regra de pontuação estritamente própria, estimada só com amostras | §17.1; ➕ Gneiting & Raftery (2007) |
| Sem verossimilhança não há perplexidade para avaliar | **BrierLM**: regra própria estimada com 2 amostras (Monte Carlo) | §5.2, §14.1.1; ➕ Brier (1950) |
| Sem softmax não há temperatura | temperatura por **amostragem por rejeição** | §12.3.2, §14.1.3 |
| O vetor precisa ser decodificável e tolerar erro | **autoencoder variacional** com dropout e máscara | §19.1, §19.2 |

Se o grupo conseguir contar essa tabela de cabeça, a apresentação está estruturada.

---

## 2. Mapa: peça do CALM → conceito → Bishop

Prioridade: **E** = essencial (vai cair na apresentação), **I** = importante, **B** = bom saber.

| Peça do CALM | Em termos de aprendizado supervisionado | Bishop & Bishop (2024) | Prior. |
|---|---|---|---|
| LM discreto (o baseline) | classificação multiclasse do próximo token; softmax + entropia cruzada = máxima verossimilhança | §5.4.4, §6.4.3, §2.5.1, §2.5.5, §12.2.4 | E |
| Por que não regressão MSE | perda quadrática → média condicional; MSE = verossimilhança gaussiana | §4.1.2–4.1.3, **§4.2 (eq. 4.37)**, §6.4.1 | E |
| Multimodalidade | densidade condicional multimodal; rede de densidade de mistura (MDN) | **§6.5** (inteira), §3.2.9 | E |
| Backbone Transformer | aprendizado de representação h = f(contexto) | §12.1, §12.3.1, §7.4.3, §9.5, §6.3.3 | E |
| Entrada do CALM (4 embeddings → 1 vetor por um MLP) | compressão da entrada | §6.2, §12.2.1 | I |
| Autoencoder (4 tokens ↔ z ∈ ℝ¹²⁸) | VAE: ELBO, inferência amortizada, reparametrização; denoising (tokens zerados) e dropout | **§19.1.4, §19.1.5, §19.2**, §16.1.3 | E |
| Cabeça geradora + energy loss | modelo generativo implícito treinado sem verossimilhança, com regra estritamente própria | **§16.4.4, §17.1**; ➕ Gneiting & Raftery (2007) | E |
| "Energy" no nome | **não** é um modelo baseado em energia (EBM); é o *energy score*, uma distância entre distribuições | §14.3.1 (para contrastar) | I |
| Cabeças alternativas do código (difusão, flow matching) | outros modelos generativos condicionais | §20, §18 | B |
| BrierLM | regra própria para classificação probabilística; estimador de Monte Carlo não viesado | **§5.2, §14.1.1 (eqs. 14.3–14.4)**; ➕ Brier (1950) | E |
| Temperatura sem probabilidade | softmax com temperatura; amostragem por rejeição; entropia | **§12.3.2 (eq. 12.35), §14.1.3**, §2.5.1 | I |
| Eficiência (K = 4 → 4× menos passos) | custo da atenção e da geração autorregressiva | §12.1.8, §12.3.1 | I |
| Avaliação justa (barras de erro, protocolo, teste) | seleção de modelos, conjunto de teste finito, variância | **§1.2.6**, §4.3, §9.3 | E |
| Fine-tuning a partir do checkpoint | transfer learning; auto-supervisão em LLMs | §6.3.4, §12.3.5 | I |
| Otimização do treino (AdamW, warmup, clipping) | SGD, Adam, agenda de taxa, weight decay | §7.2–7.3, §9.2 | B |

---

## 3. Roteiro de estudo em 8 etapas

Ordem recomendada. As horas são estimativas para uma pessoa. Cada etapa tem um experimento do
repositório que vira slide.

### Etapa 1: aprendizado supervisionado como modelagem de p(t|x) (≈ 3 h)
- **Ler:** §1.2 (exemplo tutorial: erro, complexidade, regularização, seleção de modelos);
  §2.3 (gaussiana e verossimilhança); §4.1.1–4.1.3; §4.2; §5.2.4; §5.4.3–5.4.4; §6.4.
- **Entender:** MSE = máxima verossimilhança gaussiana; entropia cruzada = máxima verossimilhança
  categórica; a separação "inferência × decisão" (§4.2, §5.2.4).
- **Saber responder:** por que um LM usa entropia cruzada? O que a perda quadrática estima?

### Etapa 2: por que a média falha (o coração do trabalho) (≈ 2 h)
- **Ler:** §4.2 (eq. 4.37) e §6.5 inteira (MDN, exemplo do braço robótico e o problema inverso).
- **Rodar:** `experiments/e00_brinquedos/colapso_media.py` (E0.1, ≈ 20 min em CPU). Usa **o mesmo
  problema do livro** e compara MSE, MDN e o gerador com energy score do CALM. Resultado (energy score
  no teste, menor é melhor): MSE 0,153; gaussiana 0,112; MDN 0,097; gerador β = 1 0,099.
- **Saber responder:** por que o CALM não prevê o vetor com MSE? Uma MDN resolveria?
  (Em 128 dimensões com muitos modos, misturas de gaussianas escalam mal; o CALM prefere um gerador
  implícito, que amostra em um passo.)

### Etapa 3: modelos de linguagem e Transformers (≈ 4 h)
- **Ler:** §12.1 (atenção; §12.1.8 custo computacional); §12.2.2 (tokenização); §12.2.4 (modelos
  autorregressivos); §12.3.1 (decoder transformers); §12.3.2 (estratégias de amostragem);
  §12.3.5 (LLMs, auto-supervisão).
- **Entender:** o que muda no CALM: a entrada são os 4 tokens anteriores, embutidos e comprimidos
  por um MLP (`embed_proj`); a saída é a cabeça geradora, não um softmax; o backbone é um Llama comum.
- **Saber responder:** de onde vem o ganho de eficiência? (K vezes menos passos autorregressivos e
  sequências K vezes mais curtas na atenção.)

### Etapa 4: autoencoders e VAE (≈ 3 h)
- **Ler:** §19.1 (com §19.1.4 *denoising* e §19.1.5 *masked*); §19.2 (ELBO, §19.2.1 inferência
  amortizada, §19.2.2 truque da reparametrização); §16.1.3 (compressão); §2.5.5 (KL).
- **Entender o autoencoder do CALM** (código em `external/calm/models/modeling_autoencoder.py`):
  4 tokens → (μ, σ) ∈ ℝ¹²⁸ × ℝ¹²⁸; z = μ + σ·ε; perda = 4 × entropia cruzada de reconstrução
  + 0,001 × KL com piso de 0,5 por dimensão; 15% dos tokens de entrada zerados e dropout de 15% em z.
- **Rodar:** `experiments/e01_piloto/reconstrucao_ae.py` (E1b): 99,987% de acerto por token;
  aguenta ruído de até s ≈ 0,4 em z sem perder nada; σ médio do posterior ≈ 0,35.
- **Saber responder:** por que não um autoencoder determinístico comum? (O modelo de linguagem
  sempre erra um pouco o vetor; o espaço latente precisa ser suave e tolerante a erro.)

### Etapa 5: treinar sem verossimilhança com regras estritamente próprias (≈ 3 h)
- **Ler:** §16.4.4 (quatro abordagens de modelos generativos); §17.1 (GANs: gerador implícito
  treinado sem verossimilhança). ➕ Gneiting & Raftery (2007), partes sobre regras próprias e
  *energy score*.
- **Entender:** o que é regra própria e estritamente própria; por que o energy score só é
  estritamente próprio com 0 < β < 2; com β = 2 ele vira ‖E[X] − y‖² e só aprende a média; como o
  CALM estima a perda com N = 8 amostras do modelo e M = 100 amostras do alvo (o posterior do VAE).
- **Rodar:** E0.1 com a varredura β = 0,5 / 1 / 1,5 / 2.
- **Saber responder:** a crítica dos revisores FBcT e Wiky ("a energy loss é só uma gaussiana").
  Com β = 2 seria só a média; com β = 1 a regra aprende a distribuição inteira (E0.1, painel d × c).

### Etapa 6: avaliar sem verossimilhança, com Brier e Monte Carlo (≈ 2 h)
- **Ler:** §5.2 (teoria da decisão para classificação); §14.1.1 (estimadores de Monte Carlo,
  eqs. 14.3–14.4); §1.2.6 (seleção de modelos); §4.3 (viés e variância). ➕ Brier (1950), 3 páginas.
- **Rodar:** `experiments/e00_brinquedos/brier_monte_carlo.py` (E0.2) e
  `experiments/e01_piloto/avaliar_brierlm.py` (E1).
- **Saber responder:** por que BrierLM e não perplexidade? Qual o erro da medida? (Ruído de Monte
  Carlo ±0,06, mas incerteza do conjunto de teste ±0,85 com só 35 blocos.) BrierLM ordena modelos
  como a entropia cruzada? (Quase sempre, mas ignora probabilidade ~0 em tokens possíveis: E0.2,
  painel C; e a correlação do paper só foi medida em Transformers, issue #11.)

### Etapa 7: amostragem e temperatura (≈ 2 h)
- **Ler:** §12.3.2 (eq. 12.35); §14.1.2–14.1.3 (amostragem por rejeição).
- **Entender:** aceitar quando n amostras coincidem dá exatamente p^n/Σp^n = temperatura 1/n; o custo
  esperado é n/Σp^n (explode com a entropia); o código usa uma aproximação com N = 200 amostras.
- **Rodar:** `experiments/e00_brinquedos/temperatura_rejeicao.py` (E0.3) e
  `experiments/e01_piloto/diagnostico_temperatura.py` (E1d).
- **Saber responder:** por que o texto do CALM-M sai ruim mesmo com T = 1/2? (Em 67% das posições as
  200 amostras são blocos todos diferentes; aí a aproximação cai para T = 1.)

### Etapa 8: otimização, regularização e fine-tuning (≈ 2 h, para a parte das melhorias)
- **Ler:** §7.2–7.3 (SGD, mini-lotes, Adam, agenda de taxa); §7.4.3 (layer norm); §9.2 (weight
  decay); §9.3.1 (early stopping); §9.5 (conexões residuais); §9.6.1 (dropout); §6.3.4 (transfer
  learning).
- **Saber responder:** como vocês treinaram a melhoria? Qual era o grupo de controle? Como evitaram
  overfitting? (Ver `docs/plano-de-experimentos.md`.)

**Total:** ≈ 21 h de leitura e prática. Divisão sugerida para 3–4 pessoas: (1) etapas 1–2,
(2) etapas 3–4, (3) etapas 5–6, (4) etapas 7–8. Todos leem a seção 1 deste guia e a etapa 2.

---

## 4. Equações para saber escrever no quadro

1. **LM discreto** (máxima verossimilhança, §5.4.4):
   $\mathcal{L}_{CE} = -\sum_t \log p_\theta(x_t \mid x_{<t})$
2. **Regressão** (§4.2, eq. 4.37): $f^\star(\mathbf{x}) = \mathbb{E}[\mathbf{t} \mid \mathbf{x}]$
   minimiza $\mathbb{E}\,\lVert f(\mathbf{x}) - \mathbf{t}\rVert^2$.
3. **Autoencoder do CALM** (§19.2.2):
   $\mathbf{z} = \boldsymbol\mu + \boldsymbol\sigma \odot \boldsymbol\epsilon$, com
   $\mathcal{L}_{AE} = K \cdot \overline{\mathrm{CE}}_{\text{reconstr.}} + 10^{-3} \sum_{d=1}^{128} \max(\mathrm{KL}_d,\ 0{,}5)$.
4. **Energy score** (estritamente próprio para 0 < β < 2):
   $\mathrm{ES}_\beta(P, \mathbf{y}) = \mathbb{E}\lVert X - \mathbf{y}\rVert^\beta - \tfrac12\,\mathbb{E}\lVert X - X'\rVert^\beta$.
   Com β = 2: $\mathrm{ES}_2(P, \mathbf{y}) = \lVert \mathbb{E}X - \mathbf{y}\rVert^2$ (só a média importa).
5. **Perda do CALM** (N = 8 amostras $\mathbf{x}_i$ do modelo, M = 100 amostras $\mathbf{y}_j$ do alvo):
   $\mathcal{L} = \frac{2}{NM}\sum_{i,j}\lVert \mathbf{x}_i - \mathbf{y}_j\rVert - \frac{1}{N(N-1)}\sum_{i \ne k}\lVert \mathbf{x}_i - \mathbf{x}_k\rVert$
   (o primeiro termo aproxima as amostras do alvo; o segundo impede que elas colapsem num ponto).
6. **Brier** (maior é melhor): $S(q, y) = 2q(y) - \sum_x q(x)^2$; estimador com 2 amostras:
   $\hat S = \mathbb{1}[x_1 = y] + \mathbb{1}[x_2 = y] - \mathbb{1}[x_1 = x_2]$;
   $\mathrm{BrierLM} = 100\,(\mathrm{Brier}_1\,\mathrm{Brier}_2\,\mathrm{Brier}_3\,\mathrm{Brier}_4)^{1/4}$.
7. **Temperatura** (§12.3.2): $p_T(x) \propto p(x)^{1/T}$. Com T = 1/n:
   $P(\text{aceitar } x) = p(x)^n$, custo esperado $n / \sum_x p(x)^n$ sorteios.
8. **Monte Carlo** (§14.1.1, eq. 14.4): $\mathrm{var}[\hat f] = \frac{1}{L}\,\mathbb{E}\big[(f - \mathbb{E}f)^2\big]$.

---

## 5. Leitura dirigida do paper e das críticas

1. **Paper** (arXiv 2510.27688), nesta ordem: introdução; autoencoder; energy loss; BrierLM;
   temperatura; experimentos (Tabela 1, ablações de K e da cabeça). Pule a matemática da temperatura
   em lote na primeira leitura. Código correspondente em `external/calm/models/`.
2. **Blog do autor** (shaochenze.github.io/blog/2025/CALM): 20 min, boa visão geral.
3. **Revisões do ICLR 2026** (openreview.net/forum?id=Ce6Mep9oie): 4 revisões + meta-review,
   ≈ 30 min. Mostram exatamente o que um avaliador cobra.
4. **Issues do GitHub:** #1 (sem benchmarks), #11 (BrierLM só validado em Transformers),
   #14 (erros no meio do texto), #17 (o código dá BrierLM em [0,1]; o paper multiplica por 100),
   #18 (gera texto coerente?), #20 (reprodução independente e block_size), #21 (fine-tuning em
   matemática).
5. ➕ **Gneiting & Raftery (2007)**, "Strictly Proper Scoring Rules, Prediction, and Estimation",
   *JASA* 102(477): base teórica do energy score e de regras próprias.
6. ➕ **Brier (1950)**, "Verification of forecasts expressed in terms of probability",
   *Monthly Weather Review* 78(1).
7. Para trabalhos relacionados (o revisor yTzS cobrou): Large Concept Models (Meta, 2024; prevê
   embeddings de sentenças, testa MSE e difusão); multi-token prediction (Gloeckle et al., 2024;
   várias cabeças softmax, mantém verossimilhança); Block Transformer (2024) e MegaByte (2023).

---

## 6. Perguntas prováveis na apresentação (com respostas curtas)

**"Isso é aprendizado supervisionado?"**
Sim. É auto-supervisionado: os rótulos vêm do próprio texto, mas o problema continua sendo modelar
p(alvo | entrada) a partir de pares rotulados. O Bishop discute isso para LLMs em §12.3.5.

**"Por que não prever o vetor com MSE?"**
Porque o minimizador da perda quadrática é a média condicional (§4.2) e a distribuição do próximo
vetor é multimodal. A média cai entre os modos (E0.1, painel a; Bishop Fig. 6.17).

**"A energy loss não é só uma gaussiana disfarçada?"** (crítica de FBcT e Wiky)
Só se β = 2: aí a regra deixa de ser estritamente própria e aprende apenas a média (E0.1, painel d:
energy score 0,57 contra 0,099 com β = 1). Com β = 1, como no CALM, ela é estritamente própria e
chega perto da MDN do Bishop (0,099 × 0,097). A crítica tem um fundo correto: a cabeça é um
MLP alimentado por ruído, e uma função contínua de um ruído "conexo" não separa modos desconexos.
Por isso sempre sobram amostras entre os modos (as "pontes" do E0.1, painel c).

**"Por que BrierLM e não perplexidade?"**
Perplexidade exige p(y|x) explícita; o CALM só sabe amostrar. Brier é uma regra própria que dá para
estimar sem viés com duas amostras (E0.2).

**"O BrierLM é confiável?"**
É própria e não viesada, mas: (i) depende do protocolo, e com block_size = 1024 cai 30% (E1, issue
#20); (ii) o ruído de Monte Carlo é pequeno (±0,06 com 10 sementes); (iii) a incerteza do conjunto
de teste é grande (IC 95% de ±0,85 com 35 blocos), então comparações precisam ser pareadas;
(iv) a correlação com a entropia cruzada só foi mostrada para Transformers (issue #11).

**"O CALM é melhor que um Transformer?"**
Não em qualidade absoluta. O CALM-M (371M) chega perto do Transformer-S (281M) no BrierLM (5,72 × 6,05)
gastando 44% menos FLOPs de treino; com K = 1 ele é pior. E a geração do CALM-M é ruim na prática (E1c).

**"Por que o texto gerado é ruim?"**
A distribuição sobre blocos de 4 tokens é muito espalhada (192 blocos distintos em 200 amostras).
A temperatura do código não atua em 67% das posições (E1d). Erros no meio do texto contaminam o
resto (issue #14), e o CALM-M é o menor modelo.

**"Qual a diferença para o Large Concept Model?"**
O LCM prevê embeddings de sentenças de um codificador pré-treinado e fixo; o CALM usa blocos fixos de
K tokens com um autoencoder treinado para reconstrução quase perfeita, e uma cabeça de energia que
gera em um passo.

**"O que vocês fizeram de novo?"**
Ver `docs/plano-de-experimentos.md`: barras de erro e comparação pareada (o revisor Wiky pediu),
diagnóstico da temperatura no checkpoint real e a melhoria escolhida pelo grupo.

---

## 7. Checklist: estou pronto para apresentar?

- [ ] Explico em 1 minuto por que regressão MSE falha (eq. 4.37 + figura do E0.1).
- [ ] Desenho o pipeline: tokens → autoencoder → z → Transformer → cabeça geradora → z → decoder → tokens.
- [ ] Escrevo o energy score e explico os dois termos (fidelidade × diversidade).
- [ ] Explico por que β = 2 não funciona.
- [ ] Escrevo o estimador de Brier com 2 amostras e explico por que é não viesado.
- [ ] Sei dizer de onde vem cada barra de erro (sementes × bootstrap dos blocos).
- [ ] Explico a temperatura por rejeição e por que ela falha no CALM-M com N = 200.
- [ ] Conheço as 4 críticas principais do ICLR e qual delas o nosso trabalho responde.
- [ ] Sei os números do nosso piloto: BrierLM 5,71 ± 0,06; IC 95% [4,89; 6,58]; 99,987% de reconstrução.
