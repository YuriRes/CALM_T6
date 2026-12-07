# r3_C-precisao-bf16 — PLANO (registrado antes de rodar)

- **Pergunta**: o autocast bf16 (e pesos bf16, com torch.rand(dtype=hidden.dtype) quantizado) da cabeça e do decoder muda os blocos
  e as votações? Quase toda a geração do laço usou pesos fp32 + autocast bf16.
- **Ramo**: C. **Nível**: N1 (Spark, CALM-M, ~5 min).
- **Desenho** (`rodar.py`): ~992 posições do F-dispersão (posicoes_wikitext(por_doc=16), 62 docs × 16, contexto ≤1024 tokens).
  h calculado UMA vez em fp32 puro. Ruído U(−½,½) gerado em fp32 num torch.Generator de CPU por (20261207, doc, posição), N=2000 por posição,
  o MESMO nos braços:
    A fp32 puro (cabeça + decoder fp32);  B pesos fp32 + autocast bf16 (como o laço);  C pesos bf16 (h e ruído convertidos para bf16);
    D bf16 nativo, NÃO pareado: cabeça bf16 com MLPGenerator.sample (torch.rand em bf16) — só estatísticas de votação.
  Decodificação: argmax do decoder (em cada braço na sua precisão).
  BrierLM oficial (block_size 8192), 10 sementes (torch.manual_seed(s)), braços A, B e C (modelo carregado em bf16).
- **Hipótese nula / previsão**: B×A troca ≤2% dos blocos (amostra a amostra, mesmo h e ruído); C×A ≤2%; diferença pareada (por posição,
  bootstrap por documento) na fração do bloco mais votado e no nº de blocos distintos com IC95% contendo 0; |ΔBrierLM| < 0,05 (10 sementes).
  **Falsifica** se algum braço trocar >5% dos blocos ou mudar o BrierLM em >0,1.
- **Métrica principal**: fração de blocos diferentes com h e ruído idênticos (A × B × C).
- **Controle**: mesmos h (fp32) e ruído (fp32 → convertido) nos braços; A repetido (determinismo) numa fatia de 32 posições.
- **Critério**: guarda, não promove. Falsificação → ressalva numérica em C-excesso, E-cascata e votações; padrão do laço passa a fp32.
- **Custo**: ~2 min de amostragem (3 × 2M amostras) + ~3 min de BrierLM (30 passadas de ~5 s) na Spark.
