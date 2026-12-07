# r5_C-vazamento-cabecas — as cabeças adaptadas (b, c) da R4 mexem no vazamento reverso e na cobertura?

*Rodada 5 · ramo C · nível N1 · máquina 3050 (CALM-M fp32 + Pythia-1b fp16, sequenciais) · registrado em 07/12/2026 ANTES da fila.
Escolhas do implementador marcadas "(impl.)".*

## Pergunta (lacuna 5 do crítico da R4)
O veredito "domínio" da R4 se apoia só na razão de acc_bloco. A cabeça (b) (continuada 2k passos em WikiText, lr 1e-5) ganhou
+20% de acc_bloco; a (c) (continuada no Pile) quase nada no WikiText. Elas mexem no vazamento reverso e na cobertura?

## Hipótese e previsões (transcritas do seletor)
- Δ vazamento (b − oficial) e Δ (c − oficial) com IC contendo 0, |Δ| < 1 nat/bloco.
- Cobertura n = 128: razão (b/oficial e c/oficial) com IC contendo 1.
- Se (b) melhorar ≥ 2 nats com IC > 0, a adaptação de domínio também move a plausibilidade e o N3-s volta à pauta como "domínio".

## Braços (uma mudança: só os pesos da cabeça; backbone, AE, posições e ruído idênticos)
- oficial: `generative_head` do CALM-M (revisão HF gravada).
- (b): `_spark/calm-fila/r4_C-subtreino-cabeca-M_cabeca_final.pt` — sha256 `24e58c20013cb9c1f3c16a9a712599d4bd06553b027e32458c25191dfa982e52`, passos 2000.
- (c): `_spark/calm-fila/r4_F-dominio-continuacao_cabeca_final.pt` — sha256 `439722c59e03234b6879f7bb0ad91232643c37f6aafdbdd1804ed563893808dc`, passos 2000.
  (Os JSONs da R4 não gravaram o hash do .pt; impl.: confiro o sha256 acima, registrado hoje a partir dos arquivos trazidos da Spark,
  `passos == 2000` e que cada .pt difere da oficial — hash sha1 do state_dict gravado.)

## Medidas
1. **Vazamento reverso** — as MESMAS 60 posições abertas do controle do validador da R4
   (`r4_C-vazamento-reverso/_validacao_metrica/controle.json`, arquivo `posicoes_vaz60.json` com sha256), dentro das 500 de
   `posicoes_c.json` (hash conferido). 64 amostras por braço e posição com o ruído da R4: gerador cuda semeado em 7000 + doc,
   `rand(P_doc, 64, 64) − 0,5` para TODAS as posições do documento em `posicoes_c.json`, e seleção das 60 (mesmo ruído nos 3 braços).
   Decodificação argmax do AE → 4 ids Llama. Pontuação Pythia-1b fp16, exatamente como a R4 (`pontuar_blocos`: contexto = texto
   Llama do prefixo tokenizado pela Pythia com BOS, últimos 256 tokens; bloco tokenizado à parte). Por posição: mediana do log p
   sobre as amostras válidas (≥ 8). **Métrica principal**: média das diferenças pareadas por posição (b − oficial), (c − oficial),
   e (c − b) secundária; IC95% por bootstrap por documento (B = 5000, semente 0). Reporto também a mediana das diferenças, por token,
   e o bloco verdadeiro como referência.
2. **Cobertura n = 128** — as 610 posições holdout do r4_E (`posicoes_holdout.json`, hash conferido). N = 512 amostras por braço
   e posição (impl.: N = 2000 custaria ~4× mais na 3050), ruído = gerador cuda semeado em doc, `rand(P, N, 64) − 0,5` (os primeiros
   N do mesmo gerador da R4 só quando N = 2000; com N = 512 é o mesmo gerador e outra forma do tensor — o ruído é comum aos 3 braços,
   que é o que importa). Cobertura(n) = 1 − C(N−K, n)/C(N, n) (hipergeométrica, K = acertos em N). **Razão de cobertura n = 128**
   = Σ cob_braço / Σ cob_oficial, IC por documento (B = 5000). Também n = 8 e n = 64, razão de acc_bloco (massa), c4, distintos.
3. **ES por braço** nas 610 posições: E‖X − y‖ − ½E‖X − X′‖ com y = μ + σε (μ, log σ do encoder do AE para o bloco verdadeiro;
   64 alvos ε com gerador semeado em 900000 + doc), sobre as N amostras. Razão ES braço/oficial com IC.

## Controles
- Mesmas posições, mesmo ruído, mesmo AE e backbone para os três braços; CALM-M fp32 sem autocast (regra C-bf16).
- Cabeça oficial como referência; reprodução da R4: (i) blocos da cabeça oficial nas 60 posições contra os blocos do M em
  `_spark/calm-fila/r4_C-vazamento-reverso_calm.json` (fração idêntica gravada; GPU diferente, então espero ≥ 0,9 e não 1);
  (ii) mediana do log p do braço oficial contra `med_m` da R4 nas mesmas posições (Pearson e Δ médio gravados).

## Guardas
- Hash dos pesos (acima); hash das posições.
- Tokens Pythia por bloco e fração OOV por braço (mesmo léxico da R4) — Δ entre braços reportado; se |Δ tokens/bloco| > 0,3 ou a OOV
  mudar > 2×, a leitura cita comprimento/OOV.
- ES por braço reportado (a R4 viu ES b/a 0,993).
- Pico de memória da GPU ≤ 3 GB (pedaço do decoder 128; no teste com 256 o pico foi 3,07 GB).

## Critério de promoção
Diagnóstico. Se o IC de Δ vazamento (b − oficial) contiver 0 com acc_bloco +20% (ou acc_bloco b/oficial com IC > 1 aqui), entra no
ESTADO a regra "acc_bloco não é métrica de sucesso de N3". Se (b) melhorar ≥ 2 nats com IC > 0, o N3-s volta à pauta como
"domínio também move a plausibilidade". Resultado intermediário (IC exclui 0 mas |Δ| < 2): registrar o tamanho, sem regra nova.

## Custo
3050: carga CALM-M ~30 s; 60 × 64 × 3 decodificações + 610 × 512 × 3 (~0,94 M blocos) — estimado no teste rápido; Pythia-1b ~1 min.
Alvo ≤ 12 min (timeout 40). Seletor: 5 min.
