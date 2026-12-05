# Plano de experimentos

Para o grupo. Atualizado em 05/12/2026. Pergunta do trabalho: **como melhorar o CALM?**
Estratégia: responder com medidas às críticas que levaram à rejeição no ICLR 2026, partindo dos
checkpoints públicos.

## Regras que valem para todo experimento

1. **Partir dos checkpoints públicos.** Nada de pré-treino do zero: os autores usaram ~100B tokens e
   8 GPUs, e modelos pequenos treinados do zero tendem a colapsar (issue #18).
2. **Um protocolo só:** WikiText-103 (teste, por documento), `block_size = 8192`, BrierLM × 100,
   sempre via `experiments/e01_piloto/avaliar_brierlm.py`. Mudar o block_size muda o BrierLM em ~30%.
3. **Toda métrica com barra de erro**, separando as duas fontes:
   sementes (ruído de Monte Carlo do estimador) e bootstrap por bloco (conjunto de teste finito).
   Para comparar dois modelos, usar a **diferença pareada** nos mesmos blocos e sementes.
4. **Uma mudança por vez, com grupo de controle** treinado igual (mesmos dados, passos e sementes).
5. **Todo resultado vira JSON** em `results/`, com configuração, versões e revisão do checkpoint.

## Hardware (notebook do grupo: RTX 4050 Laptop 6 GB, 7,6 GB de RAM)

- **Avaliação:** CALM-M cabe com folga (pico de 3,5 GB; 12–15 s por semente na avaliação completa).
  O CALM-L (735M parâmetros, 3,2 GB no disco em fp32) deve caber, porque a avaliação já carrega em
  bf16. O CALM-XL (1,82B, 3,9 GB no disco) é incerto: o limite é a RAM de 7,6 GB na hora de carregar.
- **Treino:** só partes pequenas: a cabeça geradora (27,5M parâmetros), o compressor de entrada ou
  LoRA no backbone. O fine-tuning completo do CALM-M não cabe: pesos, gradientes e estados do AdamW
  em fp32 somam 16 bytes × 372M ≈ 6 GB, antes de contar as ativações.
- Quem tiver GPU maior (ou Colab) pode rodar CALM-L/XL: `bash setup_env.sh --colab`.

## Visão geral e status

| ID | Pergunta | Responde a | Bishop | Custo | Status |
|---|---|---|---|---|---|
| E0.1 | A perda quadrática colapsa para a média? E o energy score com β = 1 e β = 2? | FBcT, Wiky ("é só uma gaussiana") | §4.2, §6.5, §16.4.4 | 20 min CPU | ✅ |
| E0.2 | Brier é próprio? Qual o erro do estimador de 2 amostras? Ordena modelos como a CE? | Wiky (barras de erro); FBcT, Wiky, issue #11 | §5.2, §14.1.1 | 1 min CPU | ✅ |
| E0.3 | Rejeição exata, custo e viés da aproximação em lote | issues #14, #18 | §12.3.2, §14.1.3 | 1 min CPU | ✅ |
| E1 | Reproduzir o BrierLM do CALM-M; sensibilidade ao block_size | base de tudo; issue #20 | §14.1.1, §1.2.6 | 5 min GPU | ✅ |
| E1b | Reconstrução e robustez do autoencoder | afirmação do paper | §19.1, §19.2 | 1 min GPU | ✅ |
| E1c | Geração com T = 1, 1/2, 1/3 | issues #14, #18 | §12.3.2 | 2 min GPU | ✅ |
| E1d | A temperatura funciona no checkpoint real? | issues #14, #18 | §14.1.3 | 3 min GPU | ✅ |
| E2 | Barras de erro e comparação pareada M × L (× XL); curva BrierLM × block_size | Wiky; issue #20 | §14.1.1, §1.2.6 | < 1 h GPU | próximo |
| E3 | A cabeça como aprendizado supervisionado de p(z\|h): MSE, MDN, energy β = 1 e 2, profundidade | FBcT (ablações); FBcT, Wiky | §4, §6.5, §16.4.4 | horas GPU | a fazer |
| E4 | Melhoria de treino: energy + λ·CE pelo decoder congelado | fiNd ("e treinando com CE?") | §5.4.4, §19.2.2 | horas a 1 dia GPU | a fazer |
| E5 | Melhoria de amostragem sem retreino (temperatura por prefixo, medoide, ruído reduzido) | issues #14, #18; E1d | §12.3.2, §14.1 | horas GPU | a fazer |
| E6 | Tarefa por amostragem: LAMBADA com IC, contra Pythia-410M e GPT-2 medium | os 4 revisores; issue #1 | §14.1.1, §5.2.5 | horas GPU | a fazer |
| E7 | Recall em contexto (pares chave-valor) × alinhamento com os blocos de 4 tokens | yTzS | §12.1 | ~1 h GPU | a fazer |

## Resultados até agora

**E1: o piloto reproduz o paper.** CALM-M, protocolo oficial, 35 blocos de 8192 tokens:

| Medida | Valor | Arquivo |
|---|---|---|
| BrierLM, média ± dp de 10 sementes | **5,713 ± 0,058** (paper: 5,72; reprodução da issue #20: 5,717) | `results/e01_piloto/brierlm_m_bs8192_bf16.json` |
| IC 95% por bootstrap dos 35 blocos | **[4,89; 6,58]** | idem |
| Brier-1, -2, -3, -4 | 0,248; 0,082; 0,033; 0,016 | idem |
| BrierLM com block_size = 1024 | 3,97 ± 0,13 (−30%, como na issue #20) | `results/e01_piloto/brierlm_m_bs1024_bf16.json` |
| Nossa conta × `CALM.eval_brier` oficial (mesmas amostras) | diferença 0,0 | campo `verificacao` do JSON |

Leitura: o ruído de Monte Carlo é pequeno (±1%), mas a incerteza do conjunto de teste é grande
(±15%). A diferença CALM-M × Transformer-S do paper (5,72 × 6,05) cabe dentro do intervalo de um
modelo só. Por isso o E2 precisa ser **pareado**.

**E1b: o autoencoder.** 99,987% de acerto por token decodificando μ (paper: > 99,9%); 99,95% dos
blocos de 4 tokens inteiros. Somando ruído s·ε a μ, nada muda até s ≈ 0,4; com s = 0,7 o acerto por
token cai para 97,4%, e com s = 1,0 para 61,8%. O σ médio do posterior é 0,35.
Arquivo: `results/e01_piloto/reconstrucao_ae.json` e `.png`.

**E1c e E1d: a geração e a temperatura.** O texto do CALM-M é ilegível com T = 1, 1/2 e 1/3
(`results/e01_piloto/geracoes_m.md`), e T = 1/2 e T = 1/3 dão o mesmo texto. O diagnóstico explica:
com o padrão oficial de N = 200 amostras por passo, **em 67% das posições as 200 amostras são blocos
todos diferentes**. Aí a aproximação em lote não tem repetições para escolher e cai para T = 1.
T = 1/2 só é possível em 33% das posições, e T = 1/3 em 22%. Com N = 1000: 66% e 44%. O bloco
verdadeiro aparece entre as 200 amostras em só 4,3% das posições. Isso contradiz a recomendação
"use T ≤ 0,5 para texto legível" e motiva o E5. Arquivo: `results/e01_piloto/diagnostico_temperatura_m.json`.

**E0 (brinquedos).** Figuras em `results/e00_brinquedos/`:
- E0.1: no problema inverso do Bishop (§6.5.1), o MSE dá a média condicional, que passa entre os
  ramos; a MDN e o gerador com energy score β = 1 recuperam os ramos; com β = 2 o gerador só acerta a
  média e espalha as amostras (regra não estritamente própria). Energy score no teste (β = 1, menor é
  melhor; 3 sementes, 8000 passos): MSE 0,153; gaussiana 0,112; **MDN 0,097; gerador β = 1 0,099**;
  β = 0,5 0,099; β = 1,5 0,101; **β = 2 0,57 ± 0,34**. O gerador com β = 1 deixa "pontes" entre os
  modos (80% de amostras válidas, contra 92% da MDN): uma função contínua de ruído uniforme não
  separa modos desconexos. Cuidado com a taxa de amostras válidas: ela é leniente neste brinquedo.
  Onde p(x|t) tem um ramo só (a maior parte do eixo t), até a média é válida, e por isso o MSE marca
  77%. Ela só discrimina na região de 3 ramos. Tabela em `colapso_media.md`.
- E0.2: Brier e entropia cruzada são ambas ótimas em T = 1; o estimador de 2 amostras converge com
  erro ∝ 1/√L; as duas concordam na maioria dos modelos (ρ = 0,66), mas a concordância cai para
  ρ = 0,19 quando entram modelos que dão probabilidade ~0 a tokens possíveis (a CE explode, o Brier
  quase não muda).
- E0.3: a rejeição exata reproduz p^n/Σp^n (variação total 0,006); o custo cresce como n/Σpⁿ e, para
  um bloco de 4 tokens, passa de 10⁵ sorteios já em T = 1/2; a aproximação em lote só fica sem viés
  com N grande.

## Próximos experimentos

### E2: barras de erro e comparação pareada (próximo passo, < 1 h)
- **Fazer:** rodar `avaliar_brierlm.py` no CALM-L (e no XL, se carregar) com as mesmas 10 sementes;
  escrever `experiments/e02_barras_de_erro/comparar.py`, que lê os JSONs e calcula o IC 95% da
  diferença de BrierLM por bootstrap **pareado** (mesmos blocos e sementes).
- **Curva de protocolo:** BrierLM do CALM-M com block_size 1024, 2048, 4096 e 8192 (3 sementes).
- **Resultado esperado:** IC da diferença M × L bem mais estreito que o IC de cada modelo; isso
  mostra como o paper deveria ter reportado as comparações.

### E3: a cabeça geradora como aprendizado supervisionado de p(z | h) (horas)
É o experimento mais próximo da disciplina: com o backbone congelado, prever o próximo vetor vira um
problema supervisionado clássico. A entrada é h ∈ ℝ¹⁰²⁴, o alvo é z ∈ ℝ¹²⁸ (posterior do VAE).
- **Dados:** extrair trios (h, μ/σ do alvo, 4 tokens) de ~2M tokens do Pile (mesmo domínio do
  pré-treino, via streaming) para treino e validação. O WikiText fica só para o BrierLM final.
- **Cabeças:** (a) linear + MSE (Bishop cap. 4); (b) MLP + MSE; (c) MDN com mistura diagonal (§6.5);
  (d) energy β = 1 reinicializada, que é o **controle**; (e) energy β = 2; (f) profundidade 1, 2, 4
  e 8 blocos (o revisor FBcT perguntou quantos são necessários); (g) a cabeça original.
- **Métricas:** energy score em pares de validação; acerto dos tokens decodificados; BrierLM no
  WikiText. A função `brier_bloco(modelo, ids, cabeca=...)` já aceita trocar a cabeça.
- **Hipótese:** (a), (b) e (e) colapsam para a média e o BrierLM despenca; (d) recupera ~5,7.

### E4: melhoria, energy + cross-entropy pelo decoder (horas a 1 dia)
A ideia "barata e promissora" do resumo do grupo, que responde à pergunta do revisor fiNd.
- **Perda:** ES + λ·CE(decoder(z), tokens), com z amostrado da cabeça e o decoder congelado. O
  gradiente passa pela amostra, como na reparametrização (§19.2.2), e devolve ao treino um sinal no
  espaço de tokens.
- **Desenho:** mesma infraestrutura do E3; λ ∈ {0 (controle), 0,1, 1}; treinar só a cabeça e,
  depois, a cabeça + LoRA nas últimas camadas.
- **Cuidado:** os logits de 128k tokens são grandes. Usar lotes de ~256 posições no termo de CE.
- **Hipótese:** sobe o Brier-1 (mais acerto de token), com risco de perder diversidade. O BrierLM, por
  ser próprio, mostra se a troca valeu.

### E5: melhoria de amostragem sem retreino (horas)
Nasce do E1d. Alternativas à aproximação em lote:
1. N maior (1000, 2000): mesmo algoritmo, mais caro;
2. **temperatura por prefixo:** aplicar o critério "n amostras concordam" token a token dentro do
   bloco (1º token, depois o 2º entre as amostras que concordam no 1º, ...), que quase sempre tem
   repetições;
3. medoide no espaço latente (a amostra mais "central" do lote);
4. ruído da cabeça multiplicado por α < 1 (barato, mas sem garantia teórica).
- **Avaliação:** o BrierLM só vale para T = 1, então usar um juiz externo: perplexidade das
  continuações num LM de referência + diversidade (distinct-n, repetição) + tempo por token.
  100 prompts do WikiText, 64 tokens, várias sementes.

### E6: tarefa por amostragem, LAMBADA (horas)
- **Tarefa:** prever a última palavra (LAMBADA OpenAI, 5153 exemplos). A acurácia é medida em
  palavras, então dá para comparar modelos com tokenizadores diferentes.
- **CALM:** estimar P(acerto) por amostragem (m amostras por exemplo), com IC; testar também as
  regras do E5.
- **Baselines discretos de tamanho parecido:** Pythia-410M (treinado no Pile, a mesma família de dados
  do CALM) e GPT-2 medium (355M).
- **Detalhe:** o contexto precisa ter comprimento múltiplo de 4 tokens. Completar no começo, sem
  cortar o fim, que é onde está a pista.

### E7: recall em contexto (≈ 1 h)
Pares chave-valor sintéticos, uma consulta no fim, número de pares e posição do valor em relação aos
blocos de 4 tokens variando. Hipótese do revisor yTzS: arquiteturas "eficientes" igualam a
perplexidade, mas falham em copiar tokens exatos. No CALM pode piorar quando o valor fica partido
entre dois blocos.

## Recomendação para o prazo

- **Mínimo (1–2 semanas):** E2 (avaliação pareada) + E5 (melhoria sem treino) + E6 (tarefa).
  Responde às críticas centrais com medidas e traz uma melhoria testada.
- **Completo (3–4 semanas):** + E3 e E4, que compartilham a mesma infraestrutura. O E3 é o mais
  alinhado à disciplina e dá o "porquê" teórico. O E4 é a melhoria de treino sugerida no resumo.
- **Extra:** E7.

Um resultado negativo bem medido (por exemplo, "a CE pelo decoder não melhora o BrierLM, IC 95% da
diferença = [−0,1; 0,05]") também é resultado.
