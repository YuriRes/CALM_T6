"""A-fase-grade (rodada 2, N1): a fase da continuação na grade de 4 tokens muda a PLL do humano e o viés de ' the'?

20 documentos do WikiText-103 teste (0, 3, ..., 57: os da rodada 1). Fase k (k = 0..3): sequência de 192 tokens
  seq_k = [BOS] + doc[1 + k : 192 + k]
(o contexto perde k tokens no início, o BOS fica). O token humano doc[j] cai na posição j − k, ou seja, no bloco
(j − k) // 4 e na posição (j − k) % 4 dentro do bloco. Pontuam-se os blocos 31..47 (h[30..46]), que cobrem
doc[124 + k .. 191 + k]; a interseção pontuada em TODAS as fases é doc[128..191] (os mesmos 64 tokens humanos).
Estimador RB (rb_comum.py), N=2000, MESMO ruído por índice de bloco em todas as fases (números aleatórios comuns);
fase 0 também com uma segunda semente de ruído (guarda). Também mede, por posição no bloco, a probabilidade média
(RB) e a frequência de argmax de ' the' em todos os 17 blocos pontuados, e a frequência de ' the' no texto humano.
Uso: python3 rodar.py --saida X.json [--modelo m] [--rapido]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import rb_comum as RB  # noqa: E402

from calm_t6.paths import WIKITEXT_TESTE  # noqa: E402
from calm_t6.registro import metadados, salvar_json  # noqa: E402
from calm_t6.upstream import carregar_calm, carregar_tokenizer, revisao_checkpoint  # noqa: E402

K = 4
FASES = [0, 1, 2, 3]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", default="m")
    ap.add_argument("--saida", required=True)
    ap.add_argument("--rapido", action="store_true", help="teste: 2 documentos, N=64")
    ap.add_argument("--docs", type=int, default=20)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--sementes-ruido", type=int, nargs=2, default=[0, 1])
    ap.add_argument("--pedaco-dec", type=int, default=1024)
    ap.add_argument("--pedaco-n", type=int, default=2000)
    ap.add_argument("--calculo", choices=["bf16", "fp32"], default="bf16")
    args = ap.parse_args()
    if args.rapido:
        args.docs, args.n, args.pedaco_dec, args.pedaco_n = 2, 64, 128, 64
    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    autocast = (torch.autocast(device_type=dev, dtype=torch.bfloat16) if args.calculo == "bf16"
                else torch.autocast(device_type=dev, enabled=False))
    tok = carregar_tokenizer(args.modelo)
    modelo = carregar_calm(args.modelo, device=dev)
    cab = modelo.generative_head
    t_carga = time.time() - t0
    the = tok(" the", add_special_tokens=False)["input_ids"]
    assert len(the) == 1
    the = the[0]
    L_SEQ, B0, B1 = 192, 31, 48            # blocos pontuados 31..47
    blocos = list(range(B0, B1))
    J0, J1 = 128, 192                      # tokens humanos da interseção (índices no documento)

    docs = [json.loads(l)["text"] for l in WIKITEXT_TESTE.read_text(encoding="utf-8").splitlines()]
    escolhidos = []
    for d in range(0, len(docs), 3):
        ids = [tok.bos_token_id] + tok(docs[d])["input_ids"]   # o tokenizador NÃO põe BOS sozinho
        if len(ids) >= L_SEQ + max(FASES):
            escolhidos.append((d, ids))
        if len(escolhidos) == args.docs:
            break
    S, S2 = args.sementes_ruido
    rS = RB.ruido_comum(len(blocos), args.n, cab.noise_size, S, dev)
    rS2 = RB.ruido_comum(len(blocos), args.n, cab.noise_size, S2, dev)

    t1 = time.time()
    por_doc = []
    for i, (d, ids) in enumerate(escolhidos):
        reg = {"documento": d, "fases": {}}
        for k in FASES + ["0_S2"]:
            kk = 0 if k == "0_S2" else k
            seq = torch.tensor([ids[0]] + ids[1 + kk: L_SEQ + kk], device=dev)
            assert seq.shape[0] == L_SEQ
            r = RB.pontuar_blocos(modelo, seq, blocos, rS2 if k == "0_S2" else rS, autocast, args.pedaco_dec,
                                  args.pedaco_n, extras=[the])
            # posição na sequência de doc[j] = j − kk; índice no array pontuado = (j − kk) − 4·B0
            pos = np.arange(J0, J1) - kk - K * B0
            lp_rb = r["logp_rb"].reshape(-1)[pos]
            lp_fq = r["logp_freq"].reshape(-1)[pos]
            assert (seq.cpu().numpy()[np.arange(J0, J1) - kk] == np.array(ids[J0:J1])).all()
            reg["fases"][str(k)] = {
                "pll_rb": float(lp_rb.mean()), "pll_freq": float(lp_fq.mean()),
                "logp_rb_por_token": lp_rb.tolist(), "n_tokens": int(len(pos)),
                "frac_rb_abaixo_1_2N": float((lp_rb < np.log(1 / (2 * args.n))).mean()),
                "pll_rb_por_posicao_bloco": [float(lp_rb[((np.arange(J0, J1) - kk) % K) == q].mean()) for q in range(K)],
                "p_the_rb_por_posicao": r["p_extra"][:, :, 0].mean(0).tolist(),
                "freq_the_argmax_por_posicao": r["freq_extra"][:, :, 0].mean(0).tolist(),
                "the_humano_por_posicao": [float((seq.reshape(-1, K)[B0:B1, q] == the).float().mean()) for q in range(K)]}
        por_doc.append(reg)
        print(f"doc {i + 1}/{len(escolhidos)} ({time.time() - t0:.0f}s): " +
              " ".join(f"f{k}={reg['fases'][str(k)]['pll_rb']:.3f}" for k in FASES + ['0_S2']), flush=True)
    t_pont = time.time() - t1

    nb = 2000 if args.rapido else 10000
    pll = {str(k): np.array([r["fases"][str(k)]["pll_rb"] for r in por_doc]) for k in FASES + ["0_S2"]}
    pllf = {str(k): np.array([r["fases"][str(k)]["pll_freq"] for r in por_doc]) for k in FASES + ["0_S2"]}
    pthe = {str(k): np.array([r["fases"][str(k)]["p_the_rb_por_posicao"] for r in por_doc]) for k in FASES}
    fthe = {str(k): np.array([r["fases"][str(k)]["freq_the_argmax_por_posicao"] for r in por_doc]) for k in FASES}
    resumo = {"documentos": len(por_doc), "pll_rb_media": {k: float(v.mean()) for k, v in pll.items()},
              "comparacoes": {}, "p_the_rb_por_posicao_media": {k: v.mean(0).tolist() for k, v in pthe.items()},
              "freq_the_argmax_por_posicao_media": {k: v.mean(0).tolist() for k, v in fthe.items()}}
    for k in ["1", "2", "3", "0_S2"]:
        d = pll[k] - pll["0"]
        resumo["comparacoes"][f"fase{k}_menos_fase0"] = {
            "rb": RB.resumo_dif(d, nb), "freq": RB.resumo_dif(pllf[k] - pllf["0"], nb)}
    # P(' the' | pos 4) por fase (pos índice 3) e maior variação entre fases
    p4 = {k: float(pthe[k][:, 3].mean()) for k in pthe}
    resumo["p_the_pos4_rb"] = p4
    resumo["p_the_pos4_freq"] = {k: float(fthe[k][:, 3].mean()) for k in fthe}
    resumo["dif_p_the_pos4_fase_k_menos_0"] = {k: RB.resumo_dif(pthe[k][:, 3] - pthe["0"][:, 3], nb) for k in ["1", "2", "3"]}
    piso_max = max(r["fases"][str(k)]["frac_rb_abaixo_1_2N"] for r in por_doc for k in FASES + ["0_S2"])
    ntok = {r["fases"][str(k)]["n_tokens"] for r in por_doc for k in FASES}
    cmp = resumo["comparacoes"]
    resumo["guardas"] = {"sementes_ic_contem_0": not RB.exclui0(cmp["fase0_S2_menos_fase0"]["rb"]["ic95"]),
                         "mesmo_n_tokens_todas_fases": len(ntok) == 1, "n_tokens": sorted(ntok),
                         "frac_piso_rb_max_por_doc": piso_max,
                         "frac_piso_rb_media": float(np.mean([r["fases"][str(k)]["frac_rb_abaixo_1_2N"] for r in por_doc for k in FASES])),
                         "piso_ok_10pct": float(np.mean([r["fases"][str(k)]["frac_rb_abaixo_1_2N"] for r in por_doc for k in FASES])) <= 0.10}
    efeito = any(abs(cmp[f"fase{k}_menos_fase0"]["rb"]["media"]) >= 0.1 and RB.exclui0(cmp[f"fase{k}_menos_fase0"]["rb"]["ic95"])
                 for k in ["1", "2", "3"])
    efeito_the = max(abs(p4[k] - p4["0"]) for k in ["1", "2", "3"]) >= 0.1
    nula = all(abs(cmp[f"fase{k}_menos_fase0"]["rb"]["media"]) < 0.05 and not RB.exclui0(cmp[f"fase{k}_menos_fase0"]["rb"]["ic95"])
               for k in ["1", "2", "3"])
    resumo["leitura"] = ("fase importa" if (efeito or efeito_the) else "nula confirmada" if nula else "inconclusivo")
    resumo["promove"] = bool(efeito and all(v for kk, v in resumo["guardas"].items()
                                            if kk in ("sementes_ic_contem_0", "mesmo_n_tokens_todas_fases", "piso_ok_10pct")))
    resumo["tempos_s"] = {"carga": t_carga, "pontuacao": t_pont, "total": time.time() - t0}
    print(json.dumps(resumo, indent=1, ensure_ascii=False), flush=True)
    salvar_json(Path(args.saida), {
        "meta": metadados("r2 A-fase-grade: fase da continuação na grade de 4 tokens (PLL RB do humano)",
                          id="r2_A-fase-grade", revisao_hf={"modelo": revisao_checkpoint(args.modelo),
                                                            "autoencoder": revisao_checkpoint("autoencoder")},
                          dispositivo=dev, segundos_total=time.time() - t0,
                          pico_memoria_gpu_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2) if dev == "cuda" else None),
        "config": {**vars(args), "fases": FASES, "seq": "[BOS] + doc[1+k : 192+k]", "blocos_pontuados": [B0, B1 - 1],
                   "tokens_comparados": "doc[128..191] (interseção)", "id_the": the,
                   "ruido": "torch.rand(17, N, 64) − 0.5, semente 1000 + S; mesmo tensor por índice de bloco em todas as fases",
                   "estimador": "RB: log mean_i softmax(decoder(z_i))[k, t_k]"},
        "resumo": resumo, "por_documento": por_doc})
    print("salvo em", args.saida, f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
