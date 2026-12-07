# r4_C-subtreino-cabeca-M — continuar a cabeça oficial do CALM-M com ES puro (paridade + 2 braços)

*Rodada 4 · ramo C · nível N1 (treino curto, regime do H-sonda) · Spark · registrado em 07/12/2026 ANTES de qualquer execução na Spark.
Hipótese, previsões e critério são os do seletor (transcritos); escolhas do implementador marcadas "(impl.)".*

## Pergunta
A cabeça oficial do CALM-M está subtreinada para a distribuição conjunta? Continuar o treino com ES puro (backbone congelado,
WikiText-103 train) separa "subtreino" (ES, acc_bloco e lift geométrico melhoram juntos) de "cegueira do objetivo" (o ES cai,
mas acc_bloco e lift não se mexem). Junta a lacuna 1 da R3, r4_C-subtreino-vs-cegueira e r4_C-paridade-perda-continuacao.

## Hipótese e previsões (numéricas, registradas antes)
- **Paridade (pré-condição; qualquer falha → resultado INVÁLIDO até correção):**
  1. |Δ perda| entre o forward oficial (`EnergyTransformer.forward`, modo treino) e o nosso laço < 1%, com ruído e alvo fixos
     (impl.: mesma semente e mesma ordem de sorteios do forward — rand (8, P, 64) e depois randn (100, P, D) — em 4 docs × 512
     tokens = 508 posições, fp32; também registramos o Δ do nosso laço em autocast bf16).
  2. Braço lr = 0 com 200 passos reproduz R², acc_bloco e ES da oficial (IC da diferença contém 0) (impl.: hash dos pesos
     idêntico + reavaliação nas 300 primeiras posições com o mesmo ruído: Δ de ES, acc_bloco, SSE da média e C4).
  3. Nos primeiros 50 passos a perda começa a ±2% da oficial e não sobe mais de 3% (impl.: razão perda_nossa/perda_oficial nos
     MESMOS lotes e ruídos — a cabeça oficial congelada é avaliada em cada um dos 50 primeiros lotes —; média dos 10 primeiros
     passos em [0,98; 1,02] e máximo das janelas de 10 passos ≤ 1,03).
- **Subtreino:** a 8k passos, acc_bloco sobe ≥5% relativo e o lift geométrico com controle sobe ≥10%, ambos com IC > 0
  (razão com IC > 1), e o ES cai ≥0,3%.
- **Cegueira:** o ES cai ≥0,3% com Δacc e Δlift de IC contendo 0.
- Se o ES cair ≤0,1%: a cabeça já está no ótimo do ES e o N3-s fica sem base.
- Qualquer outra combinação: "intermediário".

## Métricas
- **Principal:** Δacc_bloco (razão de somas b/a) e Δlift geométrico com controle embaralhado a 2k e 8k passos contra a oficial,
  pareados nas 1959 posições do C-calibração (`posicoes_wikitext(por_doc=32)`), bootstrap por documento (2000).
  Lift geométrico com controle (impl., fixado aqui): por posição ℓ = log C4 − log C4_emb (C4 = colisão U do bloco decodificado
  entre as N amostras; C4_emb = o mesmo com as 4 colunas permutadas independentemente entre amostras); Δlift = exp(média de
  ℓ_b − ℓ_a) nas posições com C4 e C4_emb > 0 nos dois braços; estratos por Πc_k da oficial (≤1e-4 / >1e-4). Secundário: o
  mesmo sem controle (log C4 − log Πc_k).
- ΔES (prova de que o treino andou): Σ ES_b / Σ ES_a − 1, ES = E‖X−y‖ − ½E‖X−X′‖ com y = μ+σε (100 alvos fixos).
- Secundárias: ΔR² da média, acc_tok, blocos distintos, C4, fração no bloco-moda, ES de validação (domínio de treino) ao longo do treino.

## Controle
Braço (a) oficial e braço lr = 0 nas mesmas posições, com o mesmo h, o mesmo ruído e os mesmos 100 alvos μ+σε fixados por
semente (gerador por posição: 1_000_003·semente + 4099·doc + j), avaliação em fp32 sem autocast (regra do C-bf16).
Reinicialização fica para depois.

## Guardas
- BrierLM não piora mais de 1% (impl.: BrierLM aproximado nas 1959 posições, 100·(Π Brier-k)^(1/4) com Brier-k = 2·P(acerto
  do prefixo) − colisão U do prefixo; não é o protocolo oficial de 8192 tokens).
- Blocos distintos não caem mais de 10% (separa ganho de contração); C4 reportado.
- Checkpoint final pequeno em $SAIDA (`r4_C-subtreino-cabeca-M_cabeca_final.pt`, ~110 MB, usado pelo r4_F), o de 2k em $T
  (se $T não existir no ambiente da fila, vai para $SAIDA).
- Timebox de 12 min (impl.: o treino para quando o tempo restante não cobre as avaliações; se parar antes de 8k, avalia só o
  de 2k e registra o passo alcançado).

## Escolhas do implementador (impl.)
- Treino: perda oficial −score (β = 1, 8 amostras, 100 alvos ruidosos), reimplementada com cdist e checada na paridade 1;
  AdamW β (0,9; 0,95), wd 0,1, clip 1 (receita oficial); **lr 1e-5** constante após 100 passos de aquecimento linear. Motivo: o
  treino oficial usou lr 3e-4 com lotes de ~524 mil vetores; com lote de 512 vetores (1000× menor), a regra da raiz para Adam
  dá ~1e-5. Autocast bf16 no treino (como o oficial, --bf16); perda em fp32.
- Dados: 4000 documentos do WikiText-103 train (divisão do H-sonda, sem títulos/textos do teste), 512 tokens com BOS
  → ~508 mil pares (h, μ, logσ); 100 docs de validação. 8000 passos × 512 = 4,1 M vetores (~8 épocas do conjunto).
- Avaliação com N = 512 amostras por posição (todas decodificadas; ES com as 512). O C-calibração usou N = 2000 (485 s);
  com 3–4 avaliações não caberia no timebox. Sanidade: acc_bloco da oficial deve ficar perto de 0,0098 (C-calibração).

## Critério de promoção
PRÉ-CONDIÇÃO: as 3 checagens de paridade passam. "Subtreino" vira hipótese principal do N3-s (proposta ao Gustavo, sem
implementar) só se Δacc e Δlift tiverem IC > 0 a 8k E o r4_F-dominio-continuacao não atribuir o ganho a domínio E passar na
validação adversarial. Guardas acima registradas.

## Custo
Estimativa ~11–12 min de Spark (carga 35 s; extração ~60 s; avaliação ~40–60 s × 3 + 300 posições do lr0; treino 8000 ×
~0,05 s). Teste rápido (`--rapido`) na 3050 em 53 s: paridade 1 Δ = 0 (bf16: 1,7e-5), paridade 2 hash idêntico, paridade 3
razão 0,99997.

## Comando (fila Spark)
`r4_C-subtreino-cabeca-M|python3 <RAIZ_SPARK>/_laco/rodada4/r4_C-subtreino-cabeca-M/rodar.py --modo subtreino --parquet-wikitext <RAIZ_SPARK>/_laco/rodada2/H-sonda-cabeca/dados_wikitext/wikitext-103-raw-v1-train.parquet --saida "$SAIDA/r4_C-subtreino-cabeca-M.json"`
Deve rodar ANTES do r4_F-dominio-continuacao.

## Revisão (revisor G1, R4, antes de qualquer execução na Spark)
- Ressalva de leitura: com lr 1e-5 e 8k passos, um resultado "cabeca_no_otimo_do_ES" (ES cai ≤ 0,1%) não separa "ótimo do
  ES" de "passo pequeno demais". A análise deve citar a curva `validacao_es` e só dizer "sem ganho com lr 1e-5/8k passos".
- Um ganho aqui pode vir de recozimento (lr menor que o 3e-4 final do treino oficial), e não de "mais passos". Para o N3-s
  as duas leituras dão o mesmo encaminhamento (a cabeça oficial não está no ótimo), mas o texto não deve dizer "subtreino"
  sem essa ressalva.
- O código do modo `dominio` ganhou um gate (ver PLANO do r4_F); o modo `subtreino` não mudou.
