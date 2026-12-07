# r3_E-paridade-maquinas — PLANO (registrado antes de rodar)

- **Pergunta**: Spark (torch 2.14, GB10, aarch64) e Linux (torch 2.5.1, RTX 3050) dão os mesmos números para o CALM-M?
  As comparações M×L×XL misturam máquinas (M em boa parte no Linux; L e XL só na Spark).
- **Ramo**: E. **Nível**: N1 (Spark ~2 min + 3050 ~3 min, CALM-M fp32 ~1,8 GB).
- **Desenho** (`rodar.py`, o mesmo script nas duas máquinas): pesos fp32, SEM autocast, flags de TF32/sdpa registradas (não alteradas:
  mede-se a pilha como o laço a usa). Hash SHA-256 do `pytorch_model.bin`.
  (a) h = estados_ocultos dos 4 primeiros documentos do WikiText-103 teste com 1024 tokens (BOS, posicoes.py) → (4, 255, 1024);
  (b) ruído U(−½,½) FIXO, gerado uma vez em CPU no Linux e salvo em `ruido.pt` (1020 posições × 16 amostras × 64), lido nas duas máquinas;
      z = cabeça(h, ruído) e blocos = argmax do decoder → 16 320 blocos por máquina;
  (c) BrierLM oficial (block_size 8192), 3 sementes (torch.manual_seed(s) antes de cada passada).
  Linha de base (não determinismo de base): (a) e (b) repetidos 2× no mesmo processo em cada máquina.
  `comparar.py` (N0, Linux) junta as duas saídas (JSON + `.tensores.pt`).
- **Hipótese nula / previsão**: erro relativo máximo de h (por vetor, ‖Δh‖/‖h‖) < 1e-3; ≥99,5% dos blocos idênticos com h e ruído pareados;
  |ΔBrierLM| (média de 3 sementes) ≤ 0,06. **Falsifica** se erro relativo >1e-2 ou blocos idênticos <98%.
- **Métrica principal**: fração de blocos idênticos entre as máquinas; erro relativo máximo de h.
- **Controle**: mesmo checkpoint (hash), mesmos ids, fp32 sem autocast; repetição na mesma máquina.
  Extra: blocos com o h da OUTRA máquina não são feitos (exigiria ordem fixa na fila); a decomposição h × cabeça/decoder sai da
  comparação dos h e da fração de blocos idênticos.
- **Critério**: guarda, não promove. Falsificação → comparações entre escalas ganham ressalva e passam a ser refeitas numa só máquina.
  Contingência: se o estágio 2 do recanoniza for cancelado, cortar a perna BrierLM (`--sem-brier`).
- **Custo**: ~2 min Spark + ~3 min 3050.

## Revisão (revisor G1, rodada 3)
- O estágio 2 do r3_B-tokenizacao-recanoniza foi reprovado → aplica-se a contingência registrada: as duas linhas de fila rodam com `--sem-brier`
  (a perna BrierLM também tinha pouco poder: erro de Monte Carlo da diferença ~0,045 contra limiar 0,06).
