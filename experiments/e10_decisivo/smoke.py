"""dec_smoke (PLANO §2.3, guardas 3a–3d, portão): paridades de h, 30 passos de cada braço (t_passo, memória),
t_passo do piso sem h, e N pela regra registrada N = min(2500, ⌊6600 s / max(t_calm, t_pythia)⌋).
PORTÃO: paridades ok e N ≥ 760; senão "portao_ok": false (os treinos se recusam a rodar).
Uso: python3 smoke.py --dados "$SAIDA/dec_dados" --saida "$SAIDA/dec_smoke.json"
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import comum as C  # noqa: E402
from treinar import CFG_RAPIDO, CFG_REAL, Treinador, lr_de  # noqa: E402


# (revisor 07/12) A correção é exigida em fp32 (exata); em bf16 o plano pedia relerr < 1%, mas isso nunca foi medido
# (na CPU o autocast é desligado) e ruído de bf16 num backbone de 24 camadas pode passar de 1% sem nenhum erro. Treino e
# avaliação usam o MESMO h em bf16, então o portão usa 5% e o JSON registra também o critério de 1% do plano.
LIM_BF16 = 0.05
# (v2, 07/12) Pythia: backbone sempre em fp32 (comum.BasePythia); o portão exige só a paridade fp32 dela. bf16 só do CALM.


def relerr(a, b):
    a, b = a.float(), b.float()
    return float((a - b).norm() / b.norm().clamp_min(1e-12))


@torch.no_grad()
def paridade(base, val: np.ndarray, dev: str, comp_kv: int, prompt_kv: int = 32) -> dict:
    out = {}
    ids4 = torch.from_numpy(np.asarray(val[:4], dtype=np.int64)).to(dev)
    # (a) h do laço de treino × referência; fp32 e bf16
    h32 = base.h(ids4)
    if base.nome == "calm":
        from calm_t6.brier import estados_ocultos
        ref = estados_ocultos(base.modelo, ids4)
        rotulo_ref = "calm_t6.brier.estados_ocultos"
    else:
        hs = base.modelo(ids4, output_hidden_states=True).hidden_states[-1]
        ref = hs[:, C.K - 1:-1:C.K]
        rotulo_ref = "GPTNeoXForCausalLM(output_hidden_states).hidden_states[-1][:, 4j+3]"
    with C.autocast(dev):
        h16 = base.h(ids4)
    a_max = float((h32 - ref).abs().max())
    out["3a"] = {"referencia": rotulo_ref, "forma": list(h32.shape), "max_abs_fp32": a_max,
                 "relerr_bf16": relerr(h16, h32), "passa": a_max <= 1e-5 and relerr(h16, h32) < LIM_BF16,
                 "passa_fp32": a_max <= 1e-5, "passa_bf16_1pct_plano": relerr(h16, h32) < 0.01, "limite_bf16": LIM_BF16}
    # (b) caminho de geração com KV cache × forward completo
    ids1 = ids4[:1, :comp_kv]
    res = {}
    for nome, ativo in (("fp32", False), ("bf16", True)):
        with C.autocast(dev, ativo):
            cheio = base.h(ids1)[0]                                    # (L/4−1, d)
            hs, (h, cache) = [], base.iniciar(ids1[:, :prompt_kv])
            hs.append(h[0])
            for i in range(prompt_kv, comp_kv - C.K, C.K):
                h, cache = base.avancar(ids1[:, i:i + C.K], cache)
                hs.append(h[0])
        kv = torch.stack(hs)
        j0 = prompt_kv // C.K - 1
        res[nome] = relerr(kv, cheio[j0:j0 + len(hs)])
    out["3b"] = {"comprimento": comp_kv, "prompt": prompt_kv, "relerr_fp32": res["fp32"], "relerr_bf16": res["bf16"],
                 "passa": res["fp32"] < 1e-3 and res["bf16"] < LIM_BF16, "passa_fp32": res["fp32"] < 1e-3,
                 "passa_bf16_1pct_plano": res["bf16"] < 0.01, "limite_bf16": LIM_BF16}
    # (c) Pythia: embed_out(h) reproduz os logits do GPTNeoXForCausalLM
    if base.nome == "pythia":
        x = ids4[:, :512]
        lg = base.modelo(x).logits
        lg2 = base.modelo.embed_out(base.modelo.gpt_neox(x).last_hidden_state)
        d = float((lg - lg2).abs().max())
        out["3c"] = {"max_abs_fp32": d, "passa": d < 1e-3}
    # (d) alinhamento: alvo do bloco j = ids[4(j+1):4(j+2)]; h_j só depende dos blocos 0..j
    L = ids1.shape[1]
    cheio = base.h(ids1)
    alvos = C.alvos_de(ids1)
    nb = L // C.K - 1
    js = sorted({0, 1, 5, nb // 2, nb - 1})
    ok_alvo = all(torch.equal(alvos[0, j], ids1[0, C.K * (j + 1):C.K * (j + 2)]) for j in js)
    d_trunc, d_mod, d_mod_prox = [], [], []
    g = torch.Generator(device="cpu").manual_seed(0)
    for j in js:
        ht = base.h(ids1[:, :C.K * (j + 2)])[0, -1]
        d_trunc.append(relerr(ht, cheio[0, j]))
        mod = ids1.clone()
        mod[0, C.K * (j + 1):C.K * (j + 2)] = torch.randint(10, 20000, (C.K,), generator=g).to(dev)
        hm = base.h(mod)
        d_mod.append(relerr(hm[0, j], cheio[0, j]))
        if j + 1 < nb:
            d_mod_prox.append(relerr(hm[0, j + 1], cheio[0, j + 1]))
    out["3d"] = {"js": js, "alvos_ok": ok_alvo, "relerr_h_truncado": d_trunc, "relerr_h_j_com_alvo_trocado": d_mod,
                 "relerr_h_j+1_com_alvo_trocado": d_mod_prox,
                 "passa": ok_alvo and max(d_trunc) < 1e-3 and max(d_mod) < 1e-3 and (min(d_mod_prox) > 1e-3 if d_mod_prox else True)}
    if base.nome == "pythia":  # (v2) portão da Pythia = só fp32; bf16 fica registrado como informação
        for k in ("3a", "3b"):
            out[k]["passa_bf16_informativo"] = out[k]["passa"]
            out[k]["passa"] = out[k]["passa_fp32"]
            out[k]["criterio_v2"] = "pythia: só fp32 (backbone sem autocast)"
    return out


def medir(tr: Treinador, passos: int, dev: str) -> dict:
    ts, perdas = [], []
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for s in range(passos):
        t0 = time.time()
        perdas.append(tr.passo(s, lr_de(s, 2500, 3e-4, 3e-5, 0.05)))
        C.sinc(dev)
        ts.append(time.time() - t0)
    medio = float(np.median(ts[min(5, passos - 1):]))
    return {"passos": passos, "t_passo_mediana": medio, "t_primeiros": ts[:5], "perdas": perdas,
            "memoria_pico_gb": (torch.cuda.max_memory_allocated() / 1e9) if dev == "cuda" else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dados", required=True)
    ap.add_argument("--saida", required=True)
    ap.add_argument("--passos", type=int, default=30)
    ap.add_argument("--passos-semh", type=int, default=10)
    ap.add_argument("--lote", type=int, default=32)
    ap.add_argument("--micro", type=int, default=8)
    ap.add_argument("--rapido", action="store_true")
    args = ap.parse_args()
    if args.rapido:
        args.passos, args.passos_semh, args.lote, args.micro = 4, 3, 4, 2
    t0 = time.time()
    dev = C.dispositivo()
    dados = Path(args.dados)
    cfg = CFG_RAPIDO if args.rapido else CFG_REAL
    meta = json.loads((dados / "meta.json").read_text())
    seq = int(meta["seq"])
    res = {"paridade": {}, "tempo": {}, "tempo_semh": {}}
    for b in ("pythia", "calm"):
        base = C.carregar_base(b, dev)
        val = np.load(dados / f"val_{b}.npy", mmap_mode="r")
        res["paridade"][b] = paridade(base, val, dev, comp_kv=min(seq, 512))
        C.log(b, "paridade:", json.dumps(res["paridade"][b])[:800])
        tr = Treinador(b, dados, dev, cfg, False, args.lote, args.micro, base_obj=base)
        res["tempo"][b] = medir(tr, args.passos, dev)
        res["tempo"][b]["parametros"] = tr.leitura.contar()
        C.log(b, "tempo:", res["tempo"][b]["t_passo_mediana"], "s/passo; perdas", res["tempo"][b]["perdas"][:3], "...",
              res["tempo"][b]["perdas"][-3:])
        del tr, base
        gc.collect()
        if dev == "cuda":
            torch.cuda.empty_cache()
        ts = Treinador(b, dados, dev, cfg, True, args.lote, args.micro)
        res["tempo_semh"][b] = medir(ts, args.passos_semh, dev)
        del ts
        gc.collect()
    t_max = max(res["tempo"][b]["t_passo_mediana"] for b in res["tempo"])
    N = min(2500, int(6600 // t_max))
    t_semh = max(res["tempo_semh"][b]["t_passo_mediana"] for b in res["tempo_semh"])
    N_semh, aprox = (N, False) if N * t_semh <= 22 * 60 else (N // 4, True)
    par_ok = all(v["passa"] for b in res["paridade"] for v in res["paridade"][b].values())
    n_ok = N >= 760
    portao = {"paridades_ok": par_ok, "N_ok": n_ok, "regra": "N = min(2500, floor(6600 / max(t_calm, t_pythia))); N >= 760",
              "rapido_ignora_N": args.rapido}
    ok = par_ok and (n_ok or args.rapido)
    C.salvar_json(args.saida, {"meta": C.metadados("dec_smoke: paridades, tempo por passo e N (experimento decisivo)"),
                               "config": {**vars(args), "seq": seq, "leitura": cfg, "dispositivo": dev},
                               **res, "t_passo_max": t_max, "N": N, "tokens_alvo_previstos": N * args.lote * (seq - C.K),
                               "t_passo_semh_max": t_semh, "N_semh": N_semh, "piso_aproximado": aprox,
                               "portao": portao, "portao_ok": ok, "segundos": time.time() - t0})
    C.log(f"N={N} (t_max {t_max:.2f}s), N_semh={N_semh} aprox={aprox}, portão {'ABERTO' if ok else 'FECHADO'}: {portao}")


if __name__ == "__main__":
    main()
