# r3_F-receita-posto-brinquedo: o déficit de conjunta do ES no brinquedo vem da receita ou do posto do ruído?

*Rodada 3 · ramo F (funde F-receita-oficial-brinquedo e r3_C-dim-ruido) · nível N0 (CPU do Linux, 0 min de GPU) ·
registrado em 07/12/2026 ~01:55, ANTES de qualquer execução.*

## Pergunta
No brinquedo da R2, a cabeça ES pura acerta molde em 0,217 das amostras, contra ~0,66 do gerador (0,9⁴). Isso vem de
detalhes de engenharia ou do posto do ruído da cabeça?
* (a) alvo borrado pelo σ do posterior (y = μ + σε);
* (b) só 8 amostras no ES (n_x = 8);
* (c) subtreino (2000 passos);
* posto: no CALM o ruído tem 64 dim. para latente 128, então as amostras vivem numa variedade de dimensão ≤ d/2.
  O controle do brinquedo usa ruído 32 para d = 16 (2d).

## Braços (uma única mudança cada contra o controle)
Controle = ES puro com a receita oficial do `rodada2/F-brinquedo-ES-vs-CE/rodar_n0.py`: 2000 passos, lote 128, ES com 8
amostras, 100 alvos μ + σε, β = 1, ruído 32, sementes {0, 1, 2}. É o mesmo controle de r3_F-objetivo-conjunta: mesmo motor
(`brinquedo_r3.py`, cópia idêntica), mesmo AE congelado `../F-objetivo-conjunta/_ae/ae.pt`.
* `alvo_mu`: y = μ (sem σε);
* `nx32`: 32 amostras no ES;
* `passos16k`: 16000 passos (cosseno sobre 16000);
* `ruido4`, `ruido8`, `ruido16`: dimensão do ruído d/4, d/2, d (controle 2d = 32).

## Métrica principal
Diferença pareada braço − controle na fração de moldes, média de 3 sementes × 64 contextos, IC95% por bootstrap de
contextos (mesmos contextos em todas as sementes).
Guardas: TV marginal, NLL do gerador (−log p(x | c) exata), ES de validação contra 64 alvos μ + σε (≤ 10% de piora).
Secundárias: distância RMS das amostras ao μ verdadeiro mais próximo em σ (`dist_sigma_mediana`), TV conjunta, blocos
distintos, acc_tok.

## Previsões (registradas antes)
* **Nula principal:** nenhum dos braços (a) alvo_mu, (b) nx32, (c) passos16k sobe ≥ +0,10 de moldes.
* **Alternativa:** algum braço com ≥ +0,20 indica a causa.
* **Posto:** ruido8 (d/2) dá ≥ 0,15 de moldes ABAIXO do controle (2d) e distância RMS ≥ 1,3× maior, com ES a < 2% de
  diferença. ruido4 e ruido16 completam a curva.
* **Cai** (para cada braço) se a diferença for < 0,05 com IC contendo 0.

## Critério de promoção
Diagnóstico. (c) positivo → qualquer N3 usa mais passos. (a) positivo → N3 com alvo μ. Posto positivo → proposta de N3 com
noise_size 64→256 (colunas novas iniciadas em zero). Exige IC excluindo 0, guarda de ES ≤ 10% e validação adversarial.

## Controle pareado
Mesmo gerador, AE congelado, contextos, referência e fluxo de dados por semente (rng numpy por semente; o fluxo de dados
é idêntico ao controle em todos os braços, exceto pelo comprimento em passos16k).

## Ressalvas registradas antes
* No braço nx32 o fluxo de ruído da cabeça muda (mais amostras), o fluxo de dados não.
* No braço ruido* muda só a primeira camada (noise_embd); a inicialização dos demais pesos também muda de sequência
  aleatória (torch.manual_seed único); efeito de inicialização entra no erro entre sementes.
* passos16k: ~8× o custo; roda com 2–4 threads.

## Custo
0 min de GPU; CPU ~5–6 h·núcleo (passos16k 8×, nx32 ~4×), em paralelo com r3_F-objetivo-conjunta, ~1–1,5 h de relógio.
Saídas: `resultado_n0.json` (agregado) e `_bracos/<braco>_s<semente>.json`.

## Adendo 1 (07/12 ~02:35): execução na RTX 3050 (fila), sem mudança de desenho
* CPU do Linux saturada por outros agentes (carga 40–60): os jobs na CPU não chegaram ao passo 500 em 15 min e foram
  interrompidos; nenhum resultado de braço visto. Mesmo código com `--dispositivo cuda`, mesmo AE (`../F-objetivo-conjunta/_ae/ae.pt`).
* O controle ES puro roda neste item, no mesmo dispositivo e diretório dos braços (não é mais lido do outro item), para
  parear no mesmo dispositivo. Visto: só o controle ES semente 0 na GPU (teste de tempo): moldes 0,203.
* Custo medido: ~25 ms/passo na 3050; passos16k ~7 min por semente; total ~15–20 min com 4 processos (< 1,2 GB de VRAM).

## Adendo do revisor (R3, G3, 07/12 ~02:40), antes de qualquer resultado de braço
* `agregar.py` (cópia idêntica nos dois itens) passou a gravar, no veredito do item receita, guardas anti-colapso só
  informativas: `distintos_ge_80pc`, `tv_conjunta_dif` com IC e `moldes_acima_do_gerador` (moldes > 0,66 do gerador
  indicaria concentração em moldes, e não conjunta melhor). As previsões registradas não mudam. Um "sobe ≥ 0,10" só conta como
  causa se essas guardas também passarem (vale sobretudo para alvo_mu, que pode estreitar a cabeça em torno de μ).
