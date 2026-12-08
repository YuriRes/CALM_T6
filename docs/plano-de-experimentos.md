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
5. **Todo resultado vira JSON** em `results/`, com `meta` (commit, versões, hardware, comando) e
   `config` (todos os parâmetros). Para isso, use `calm_t6.registro.metadados` e `salvar_json`.
   Primeiro commite o código, depois rode com o repositório limpo, e por fim commite os resultados
   ([reprodutibilidade.md](reprodutibilidade.md)).
6. **Todo experimento concluído ganha ficha** em [experimentos.md](experimentos.md), escrita a
   partir do modelo de ficha, com a hipótese escrita ANTES de rodar, e uma entrada no
   [diário](diario.md).

## Hardware (notebook do grupo: RTX 4050 Laptop 6 GB, 7,6 GB de RAM)

- **Avaliação:** CALM-M cabe com folga (pico de 3,5 GB; 12–15 s por semente na avaliação completa).
  O CALM-L (735M parâmetros, 3,2 GB em fp32) deve caber, mas no limite. A avaliação carrega os pesos
  em fp32 e só calcula em bf16: o CALM-M ocupa 1,8 GB de pesos e chega a 3,5 GB de pico. Se faltar
  memória, primeiro reduza `--pedaco` (ex.: 128), o que não muda o resultado. Em último caso, carregue
  os pesos em bf16 (`carregar_calm(..., dtype=torch.bfloat16)`), o que muda um pouco a conta e precisa
  ser registrado. O CALM-XL (1,82B, 3,9 GB no disco) é incerto: o limite é a RAM de 7,6 GB na hora
  de carregar.
- **Treino:** só partes pequenas: a cabeça geradora (27,5M parâmetros), o compressor de entrada ou
  LoRA no backbone. O fine-tuning completo do CALM-M não cabe: pesos, gradientes e estados do AdamW
  em fp32 somam 16 bytes × 372M ≈ 6 GB, antes de contar as ativações.
- Quem tiver GPU maior (ou Colab) pode rodar CALM-L/XL: `bash setup_env.sh --colab`.

## Visão geral e status

Os IDs concluídos têm ficha em [experimentos.md](experimentos.md).

| ID | Pergunta | Responde a | Bishop | Custo | Status |
|---|---|---|---|---|---|
| E0.1 | A perda quadrática colapsa para a média? E o energy score com β = 1 e β = 2? | FBcT, Wiky ("é só uma gaussiana") | §4.2, §6.5, §16.4.4 | 18 min CPU | ✅ |
| E0.2 | Brier é próprio? Qual o erro do estimador de 2 amostras? Ordena modelos como a CE? | Wiky (barras de erro); FBcT, Wiky, issue #11 | §5.2, §14.1.1 | 10 s CPU | ✅ |
| E0.3 | Rejeição exata, custo e viés da aproximação em lote | issues #14, #18 | §12.3.2, §14.1.3 | 10 s CPU | ✅ |
| E1 | Reproduzir o BrierLM do CALM-M; sensibilidade ao block_size | base de tudo; issue #20 | §14.1.1, §1.2.6 | 5 min GPU | ✅ |
| E1b | Reconstrução e robustez do autoencoder | afirmação do paper | §19.1, §19.2 | 1 min GPU | ✅ |
| E1c | Geração com T = 1, 1/2, 1/3 | issues #14, #18 | §12.3.2 | 2 min GPU | ✅ |
| E1d | A temperatura funciona no checkpoint real? | issues #14, #18 | §14.1.3 | 3 min GPU | ✅ |
| E2 | Barras de erro e comparação pareada M × L (× XL); curva BrierLM × block_size | Wiky; issue #20 | §14.1.1, §1.2.6 | < 1 h GPU | ✅ (falta a curva de block_size) |
| E3 | A cabeça como aprendizado supervisionado de p(z\|h): MSE, MDN, energy β = 1 e 2, profundidade | FBcT (ablações); FBcT, Wiky | §4, §6.5, §16.4.4 | horas GPU | a fazer |
| E4 | Melhoria de treino: energy + λ·CE pelo decoder congelado | fiNd ("e treinando com CE?") | §5.4.4, §19.2.2 | horas a 1 dia GPU | a fazer |
| E5 | Melhoria de amostragem sem retreino (temperatura por prefixo, medoide, ruído reduzido) | issues #14, #18; E1d | §12.3.2, §14.1 | horas GPU | a fazer |
| E6 | Tarefa por amostragem: LAMBADA com IC, contra Pythia-410M e GPT-2 medium | os 4 revisores; issue #1 | §14.1.1, §5.2.5 | horas GPU | a fazer |
| E7 | Recall em contexto (pares chave-valor) × alinhamento com os blocos de 4 tokens | yTzS | §12.1 | ~1 h GPU | a fazer |
| E8 | N extremo (até 20.000 amostras por passo): o texto coerente está dentro do modelo? Abre a investigação de coerência (E8–E10) | issues #14, #18; E1c, E1d | §12.3.2, §14.1.3 | 91 min (M, 3050) + 61 min (L e XL, Spark) | ✅ |
| E9 | Por que o CALM não gera texto coerente? Laço de 5 rodadas, 68 hipóteses registradas antes, controle pareado e validação adversarial | issues #14, #18; E1c, E8 | §12.3.2, §14.1, §19.2 | ≈ 5,6 h de GPU (Spark + 3050) | ✅ |
| E10 | Experimento decisivo: (A) a cabeça não expressa o que o backbone sabe, ou (B) o h é pobre? Leituras sobre o backbone congelado (sondas lineares e um decoder pré-treinado), CALM-M contra a Pythia-410m e o Llama-1B | E9 | §5.4.4, §12.3 | ≈ 19,4 h de GPU (Spark, v2 a v7) | em andamento (referência longa do Llama); v2 a v7, v7L, braço Llama e julgamentos concluídos |

## O que já sabemos

Os detalhes de cada experimento concluído (desenho, parâmetros, tabelas) estão nas
[fichas](experimentos.md). Os pontos que guiam os próximos passos:

- **O piloto reproduz o paper:** BrierLM do CALM-M de 5,713 ± 0,058 em 10 sementes (paper: 5,72).
  Nossa conta é idêntica à do código oficial (E1).
- **A incerteza que importa é a do conjunto de teste.** IC 95% por bootstrap dos blocos:
  [4,89; 6,58], contra ±0,06 entre sementes. A diferença CALM-M × Transformer-S do paper
  (5,72 × 6,05) cabe dentro do IC de um modelo só. Comparações precisam ser **pareadas**: pareado, o IC da
  diferença L − M fica 13× mais estreito ([+0,77; +0,96]) (E2).
- **O protocolo importa:** com block_size 1024, o BrierLM cai 30% (E1, issue #20).
- **A temperatura quase não atua:** com N = 200, em 67% das posições as amostras são blocos todos
  diferentes, e a aproximação cai para T = 1 (E1d). Por isso o texto do CALM-M sai ilegível, e
  T = 1/2 e T = 1/3 geram o mesmo texto em 4 dos 5 prompts (E1c). Isso motiva o E5.
- **O energy score funciona, com um custo:** no problema inverso do Bishop, o gerador β = 1 quase
  empata com a MDN (0,099 × 0,097), mas deixa pontes entre os modos; com β = 2 ele falha (0,57) (E0.1).
  O E3 repete a comparação no latente real.
- **O autoencoder é sólido:** 99,987% de acerto por token, com perda desprezível até ruído s ≈ 0,5
  no latente (E1b).
- **O texto incoerente vem da distribuição do modelo, não da busca** (E9): a Pythia-410m com T = 1 exato vence o
  CALM-XL T = 1 por 59-0-1 (2 juízes cegos) e vence até o XL com voto N = 20.000. As amostras do CALM são combinações
  implausíveis de palavras válidas desde o 1º bloco. Não é bug nem acúmulo de erro, e nenhum amostrador ou ajuste de
  cabeça testado corrige ([investigacao-coerencia.md](investigacao-coerencia.md)).

## Próximos experimentos

### E2: barras de erro e comparação pareada (concluído, exceto a curva de block_size)
- **Fazer:**
  - baixar o CALM-L (`scripts/baixar_checkpoints.py l`, 3,2 GB);
  - rodar `avaliar_brierlm.py --modelo l --sementes 1 2 3 4 5 6 7 8 9 10` (e no XL, se carregar);
  - escrever `experiments/e02_barras_de_erro/comparar.py`, que lê os JSONs e calcula o IC 95% da
    diferença de BrierLM por bootstrap **pareado** (mesmos blocos e sementes).
- **Ponto de partida:** cada JSON do E1 já guarda `por_semente[i].por_bloco`, com o Brier-1..4 de cada
  bloco. O bootstrap pareado sorteia os mesmos índices de bloco para os dois modelos, calcula o
  BrierLM de cada um com a média entre sementes e guarda a diferença. A função
  `calm_t6.brier.bootstrap_brierlm` é a versão de um modelo só.
- **Limite:** os Transformers de referência do paper não foram publicados. Só dá para parear entre os
  CALMs ou contra modelos que nós mesmos avaliarmos.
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
  WikiText.
- **Ponto de partida no código:**
  - `calm_t6.brier.estados_ocultos` extrai h;
  - o encoder do autoencoder dá (μ, log σ) do alvo (ver o E1b);
  - `calm_t6.scoring_rules.energy_score` é a perda;
  - `brier_bloco(modelo, ids, cabeca=...)` já aceita trocar a cabeça na avaliação. A cabeça nova só
    precisa de um método `sample(h)`.
- **Dados de treino:** `monology/pile-uncopyrighted` por streaming (o mesmo domínio do pré-treino).
- **Hipótese:** (a), (b) e (e) colapsam para a média e o BrierLM despenca; (d) recupera ~5,7.
- **O que o E9 já respondeu em parte** ([investigacao-coerencia.md](investigacao-coerencia.md)): com o backbone
  congelado, uma cabeça 4× maior treinada com energy score não melhora o energy score (4×/1× = 0,998), e uma MLP com MSE
  extrai um pouco mais da média que a cabeça oficial (R² 0,142 × 0,110). O energy score não distinguiu cabeças que
  decodificam 4× pior: o E3 precisa medir também a acurácia de bloco e a plausibilidade das amostras. MDN, β = 2 e
  profundidade não foram testados.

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
- **O que o E9 já respondeu em parte** ([investigacao-coerencia.md](investigacao-coerencia.md)): num brinquedo em CPU,
  ES + λ·CE não corrige a falta de dependência entre os tokens do bloco (fração de moldes 0,217 com ES puro, 0,021 com
  λ = 0,1 e 0,035 com λ = 1, que colapsa). No CALM real o E4 não rodou; continuar a cabeça com ES puro (lr 1e-5, 2.000
  passos) foi só adaptação de domínio. Além do BrierLM, o critério de sucesso deve incluir a plausibilidade das amostras
  sob um LM de referência: +20% de acurácia de bloco não a mudou.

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
