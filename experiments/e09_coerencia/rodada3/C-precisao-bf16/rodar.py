"""r3_C-precisao-bf16 (N1, Spark, CALM-M): fp32 × autocast bf16 × pesos bf16 com h e ruído pareados. Ver PLANO.md.

Uso: python3 rodar.py --saida X.json [--rapido] [--sementes-brier 0 1 ...] [--sem-brier]
"""
from __future__ import annotations

import argparse
import copy
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
from posicoes import posicoes_wikitext  # noqa: E402

from calm_t6.brier import brier_bloco, brierlm, decodificar_argmax, estados_ocultos  # noqa: E402
from calm_t6.data import blocos_wikitext  # noqa: E402
from calm_t6.registro import metadados, salvar_json  # noqa: E402
from calm_t6.upstream import carregar_calm, carregar_tokenizer, revisao_checkpoint  # noqa: E402

SEM = 20261207
PDEC = 1024
NBOOT = 5000


@torch.no_grad()
def amostrar_cabeca(cabeca, h, ruido):
    ne = cabeca.norm_noise(cabeca.noise_embd(ruido))
    hs = cabeca.norm_hidden(cabeca.hidden_embd(h)).unsqueeze(1).expand(-1, ruido.shape[1], -1)
    for b in cabeca.mlp_blocks:
        ne = b(ne, hs)
    return cabeca.final_layer(ne)


def stats_voto(bl):
    """bl (P, N, K) -> (fração do mais votado, nº distintos) por posição."""
    fr, nd = [], []
    for x in bl:
        _, c = torch.unique(x, dim=0, return_counts=True)
        fr.append(float(c.max()) / x.shape[0]); nd.append(int(c.numel()))
    return fr, nd


def boot_doc(vals, docs, semente=0):
    vals, docs = np.asarray(vals, float), np.asarray(docs)
    ud = np.unique(docs); mem = [np.where(docs == u)[0] for u in ud]
    rng = np.random.default_rng(semente)
    ms = [vals[np.concatenate([mem[i] for i in rng.integers(0, len(ud), len(ud))])].mean() for _ in range(NBOOT)]
    return {"media": float(vals.mean()), "ic95": [float(np.percentile(ms, 2.5)), float(np.percentile(ms, 97.5))], "n": int(len(vals))}


def brier_sementes(modelo, blocos, sementes, dev, autocast):
    out = {}
    ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if autocast else nullcontext()
    for s in sementes:
        torch.manual_seed(s)
        if dev == "cuda":
            torch.cuda.manual_seed_all(s)
        with ctx:
            v = torch.stack([brier_bloco(modelo, blocos[i:i + 1].to(dev), pedaco=PDEC).float().cpu() for i in range(len(blocos))])
        out[s] = brierlm(v.mean(0).numpy())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--saida", required=True)
    ap.add_argument("--n-amostras", type=int, default=2000)
    ap.add_argument("--por-doc", type=int, default=16)
    ap.add_argument("--sementes-brier", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--sem-brier", action="store_true")
    ap.add_argument("--pedaco-pos", type=int, default=16)
    ap.add_argument("--pedaco-dec", type=int, default=2048, help="latentes por chamada do decoder (64 na 3050)")
    ap.add_argument("--rapido", action="store_true", help="2 docs × 2 posições, N=200, 1 semente de Brier em 2 blocos")
    a = ap.parse_args()
    if a.rapido:
        a.n_amostras, a.por_doc, a.sementes_brier = 200, 2, [0]
    global PDEC
    PDEC = min(a.pedaco_dec, 1024)
    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = carregar_tokenizer("m")
    modelo = carregar_calm("m", dtype=torch.float32, device=dev)
    docs = posicoes_wikitext(tok, a.por_doc)
    if a.rapido:
        docs = docs[:2]
    hs, meta_pos = [], []
    with torch.no_grad():
        for d in docs:
            h = estados_ocultos(modelo, torch.tensor([d["ids"]], device=dev))[0]
            for j in d["posicoes"]:
                hs.append(h[j - 1]); meta_pos.append((d["doc"], j))
    H = torch.stack(hs).float()
    P = H.shape[0]
    print(f"{P} posições; h em fp32", flush=True)
    cab32, ae32 = modelo.generative_head, modelo.ae_model
    cab16 = copy.deepcopy(cab32).to(torch.bfloat16); ae16 = copy.deepcopy(ae32).to(torch.bfloat16)
    ac = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if dev == "cuda" else torch.autocast(device_type="cpu", dtype=torch.bfloat16)
    dif_ab, dif_ac, tokdif_ab, tokdif_ac, rep_a = [], [], [], [], []
    voto = {k: ([], []) for k in ("A", "B", "C", "D")}
    torch.manual_seed(SEM)
    with torch.no_grad():
        for i in range(0, P, a.pedaco_pos):
            idx = range(i, min(P, i + a.pedaco_pos))
            eps = torch.stack([torch.rand((a.n_amostras, cab32.noise_size), generator=torch.Generator().manual_seed(SEM * 1000003 + meta_pos[q][0] * 4099 + meta_pos[q][1])) - 0.5
                               for q in idx]).to(dev)
            h = H[i:i + len(idx)]
            n = len(idx)
            za = amostrar_cabeca(cab32, h, eps)
            ba = decodificar_argmax(ae32, za.reshape(-1, za.shape[-1]), a.pedaco_dec).reshape(n, a.n_amostras, -1)
            with ac:
                zb = amostrar_cabeca(cab32, h, eps)
                bb = decodificar_argmax(ae32, zb.reshape(-1, zb.shape[-1]), a.pedaco_dec).reshape(n, a.n_amostras, -1)
            zc = amostrar_cabeca(cab16, h.to(torch.bfloat16), eps.to(torch.bfloat16))
            bc = decodificar_argmax(ae16, zc.reshape(-1, zc.shape[-1]), a.pedaco_dec).reshape(n, a.n_amostras, -1)
            zd = cab16.sample(h.to(torch.bfloat16).unsqueeze(1).repeat(1, a.n_amostras, 1))
            bd = decodificar_argmax(ae16, zd.reshape(-1, zd.shape[-1]), a.pedaco_dec).reshape(n, a.n_amostras, -1)
            if i < 32:
                za2 = amostrar_cabeca(cab32, h, eps)
                ba2 = decodificar_argmax(ae32, za2.reshape(-1, za2.shape[-1]), a.pedaco_dec).reshape(n, a.n_amostras, -1)
                rep_a += (ba2 != ba).any(-1).float().mean(1).tolist()
            dif_ab += (bb != ba).any(-1).float().mean(1).tolist(); dif_ac += (bc != ba).any(-1).float().mean(1).tolist()
            tokdif_ab += (bb != ba).float().mean((1, 2)).tolist(); tokdif_ac += (bc != ba).float().mean((1, 2)).tolist()
            for k, bl in (("A", ba), ("B", bb), ("C", bc), ("D", bd)):
                f, nd = stats_voto(bl.cpu())
                voto[k][0].extend(f); voto[k][1].extend(nd)
    t_amostra = time.time() - t0
    dd = [m[0] for m in meta_pos]
    res = {"posicoes": P, "blocos_diferentes": {"autocast_bf16_vs_fp32": boot_doc(dif_ab, dd), "pesos_bf16_vs_fp32": boot_doc(dif_ac, dd)},
           "tokens_diferentes": {"autocast_bf16_vs_fp32": float(np.mean(tokdif_ab)), "pesos_bf16_vs_fp32": float(np.mean(tokdif_ac))},
           "determinismo_fp32_repetido": {"n_pos": len(rep_a), "blocos_diferentes": float(np.mean(rep_a)) if rep_a else None},
           "votacao": {}, "votacao_pareada": {}}
    for k in voto:
        res["votacao"][k] = {"fracao_mais_votado_media": float(np.mean(voto[k][0])), "fracao_mais_votado_mediana": float(np.median(voto[k][0])),
                             "distintos_media": float(np.mean(voto[k][1]))}
    for k in ("B", "C", "D"):
        res["votacao_pareada"][f"{k}-A"] = {
            "fracao_mais_votado": boot_doc(np.array(voto[k][0]) - np.array(voto["A"][0]), dd),
            "distintos": boot_doc(np.array(voto[k][1], float) - np.array(voto["A"][1], float), dd),
            "pareado_por_ruido": k != "D"}
    del cab16, ae16
    if not a.sem_brier:
        blocos = blocos_wikitext(tok, block_size=8192)
        if a.rapido:
            blocos = blocos[:2]
        br = {"fp32": brier_sementes(modelo, blocos, a.sementes_brier, dev, False),
              "autocast_bf16": brier_sementes(modelo, blocos, a.sementes_brier, dev, dev == "cuda")}
        del modelo
        if dev == "cuda":
            torch.cuda.empty_cache()
        m16 = carregar_calm("m", dtype=torch.bfloat16, device=dev)
        br["pesos_bf16"] = brier_sementes(m16, blocos, a.sementes_brier, dev, False)
        del m16
        res["brier"] = {k: {"por_semente": v, "media": float(np.mean(list(v.values()))),
                            "dp": float(np.std(list(v.values()), ddof=1)) if len(v) > 1 else None} for k, v in br.items()}
        for k in ("autocast_bf16", "pesos_bf16"):
            d = [br[k][s] - br["fp32"][s] for s in a.sementes_brier]
            res["brier"][f"delta_{k}_menos_fp32"] = {"media": float(np.mean(d)), "dp": float(np.std(d, ddof=1)) if len(d) > 1 else None,
                                                     "nota": "mesma semente; o RNG é consumido igual, mas o ruído em bf16 (pesos bf16) é outro"}
        res["brier"]["n_blocos"] = len(blocos)
    ab, acb = res["blocos_diferentes"]["autocast_bf16_vs_fp32"]["media"], res["blocos_diferentes"]["pesos_bf16_vs_fp32"]["media"]
    vp = res["votacao_pareada"]
    res["previsoes"] = {"autocast_troca_le_2pc": ab <= 0.02, "pesos_bf16_troca_le_2pc": acb <= 0.02,
                        "voto_B_ic_contem_0": all(vp["B-A"][m]["ic95"][0] <= 0 <= vp["B-A"][m]["ic95"][1] for m in ("fracao_mais_votado", "distintos")),
                        "brier_autocast_delta_lt_0_05": None if "brier" not in res else abs(res["brier"]["delta_autocast_bf16_menos_fp32"]["media"]) < 0.05,
                        "falsifica": ab > 0.05 or acb > 0.05 or ("brier" in res and any(abs(res["brier"][f"delta_{k}_menos_fp32"]["media"]) > 0.1 for k in ("autocast_bf16", "pesos_bf16")))}
    meta = metadados("r3_C-precisao-bf16 (N1)", id="r3_C-precisao-bf16",
                     revisao_hf={"m": revisao_checkpoint("m"), "autoencoder": revisao_checkpoint("autoencoder")}, dispositivo=dev,
                     segundos_amostragem=t_amostra, segundos_total=time.time() - t0,
                     pico_memoria_gpu_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2) if dev == "cuda" else None)
    cfg = {**vars(a), "ruido": f"U(−½,½) fp32, torch.Generator CPU por posição (semente {SEM}·1000003 + doc·4099 + j)",
           "bracos": {"A": "fp32 puro", "B": "pesos fp32 + autocast bf16", "C": "pesos bf16 (h, ruído → bf16)", "D": "pesos bf16, sample() nativo (torch.rand bf16), não pareado"},
           "posicoes": "posicoes_wikitext(por_doc) — as do F-dispersão (r1)"}
    salvar_json(Path(a.saida), {"meta": meta, "config": cfg, "resultado": res,
                                "por_posicao": {"doc_j": meta_pos, "dif_ab": dif_ab, "dif_ac": dif_ac, "voto": {k: {"frac": v[0], "distintos": v[1]} for k, v in voto.items()}}})
    print({k: v for k, v in res.items() if k in ("blocos_diferentes", "tokens_diferentes", "determinismo_fp32_repetido", "votacao")})
    print("brier:", res.get("brier")); print("previsões:", res["previsoes"])
    print("salvo em", a.saida, f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
