# r4_C-sensibilidade-ES-a-conjunta — permutar coordenadas de z entre amostras mexe no ES?

*Rodada 4 · ramo C · nível N1 · RTX 3050 · registrado em 07/12/2026 ANTES da execução. Hipótese, previsões e critério do
seletor; escolhas do implementador marcadas "(impl.)".*

## Pergunta
"ES cego à conjunta" vem do brinquedo e de inferência indireta. No CALM-M real: permutar cada coordenada de z de forma
independente entre as N amostras da cabeça (marginais exatas, dependência entre dimensões destruída) muda o ES? Se o ES é
cego, ele quase não muda, e a decodificação desaba.

## Previsões (registradas antes)
- ΔES relativo (permutado contra original, alvo = blocos verdadeiros) ≤ 1% (impl.: as duas pontas do IC dentro de ±1%).
- acc_bloco e fração no bloco-moda caem ≥ 30% relativo (IC excluindo 0).
- O variogram score (p = 0,5) separa os braços com |Δ| ≥ 5% (IC excluindo 0).
- **Falsifica** se ΔES ≥ 5%.

## Métricas
- **Principal:** razão de sensibilidade (queda relativa de acc_bloco)/(subida relativa do ES), IC por bootstrap de posição
  (5000); e ΔES relativo com IC. Também com bootstrap por documento (secundário).
- ES = E‖X−y‖ − ½E_{i≠j}‖X_i−X_j‖ com as N = 2000 amostras, y = μ+σε (100 alvos fixos; principal) e y = μ (secundário).
- Variogram score p = 0,5, pesos 1, Σ_{i<j} sobre as 128 dimensões; média nos 100 alvos ruidosos (e com y = μ).
- Decodificação argmax das primeiras 1000 amostras de cada braço (impl., custo): acc_bloco, acc_tok, fração no bloco-moda,
  blocos distintos, C4.

## Controle
Pareamento amostra a amostra: mesmo h, mesmo ruído, as MESMAS N = 2000 amostras nos três braços (os permutados são
rearranjos delas; checagem: as marginais ordenadas são idênticas, `controle_marginais_max_abs_dif` = 0), fp32.
Dose intermediária: uma permutação por grupo de 32 dimensões (dependência dentro do grupo preservada).

## Guardas
- Só CALM-M na 3050 (≤ 3 GB): (impl.) o backbone roda em fp32 na CPU só para extrair h; na GPU ficam só a cabeça e o AE
  (pico 0,84 GB no teste rápido). Conferir nvidia-smi antes.
- fp32 em tudo (sem autocast).
- 300–500 posições do C-calibração: (impl.) `posicoes_wikitext(por_doc=6)` → ~372 posições, subconjunto das 1959 (as 6
  primeiras da permutação de cada documento).
- Monotonicidade: a dose intermediária precisa ficar entre os dois extremos em ΔES e Δacc_bloco (registrada em
  `monotonicidade_dose`; se falhar, o veredito leva a ressalva).

## Critério de promoção
Diagnóstico para os slides ("ES cego à conjunta medido no modelo real") se ΔES ≤ 1% com IC e Δacc ≥ 30% com IC excluindo 0,
após validação adversarial.

## Custo
Estimativa ~6–8 min na 3050 (h na CPU ~2 min; por posição: 3 braços × [cdist 2000², variograma 2000×128², decodificação de
1000]). Teste rápido (`--rapido`, 6 posições, N = 300): 60 s, pico 0,84 GB.

## Comando (fila 3050)
`r4_C-sensibilidade-ES-a-conjunta|$PY rodada4/r4_C-sensibilidade-ES-a-conjunta/rodar.py --saida "$SAIDA/r4_C-sensibilidade-ES-a-conjunta.json"`

## Revisão (revisor G1, R4, antes da execução)
- Aprovado sem mudar código. Ressalva para a análise: o ΔES relativo tem no denominador o termo irredutível do alvo ruidoso,
  então "≤ 1%" sozinho não prova cegueira. Reportar o ΔES ao lado de duas escalas de referência: o limiar de 0,3% que o
  r4_C-subtreino usa como "o treino andou" e a diferença de ES entre cabeças já medida. A razão de sensibilidade é a leitura
  principal. O IC por documento (62 docs, 6 posições cada) deve aparecer junto com o IC por posição.
- O timeout da fila 3050 é 40 min (não 2 h); a estimativa de 6–8 min cabe.
