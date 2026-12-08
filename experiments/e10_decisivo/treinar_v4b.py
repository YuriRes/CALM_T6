"""v4b (Adendo 6): treino das sondas lineares por posição k=1..4 (sonda_v4.Sonda, MESMA receita da v4) sobre várias
fontes de estado ao mesmo tempo, extraídas num único forward por lote.

  --modo camadas : fontes c{25,50,75%} (sonda_v4b.CAMADAS) com a norma final do próprio modelo -> 3×4 sondas
  --modo emb     : linhas de base emb4, emb8 (média dos embeddings de entrada dos últimos 4/8 tokens) -> 2×4 sondas
Cada fonte tem sua Sonda (parâmetros disjuntos); um único AdamW sobre todas (sem clip, wd 0 => elemento a elemento,
equivalente a otimizadores separados: as sondas são independentes). Receita idêntica à v4: mesmo fluxo do Pile
($SAIDA/dec_dados, passo s usa as sequências [s·lote, (s+1)·lote)), N=700, lote 8, lr 3e-3 -> 1e-4 (cosseno, 2% de
aquecimento), β (0,9; 0,999), pré-condicionamento diagonal com μ, σ POR FONTE nas 32 primeiras sequências de treino,
validação fp32 nas 64 primeiras de val_{base} no passo 0 e a cada 10%, melhor ponto de validação por (fonte, k).
--base aceita "calm", "pythia" ou "calm,pythia" (em sequência no mesmo item; cada base tem JSON/.pt/checkpoint próprios).
Timebox interno --timebox-min (padrão 23): salva o checkpoint em --ckpt-dir e sai; rodar a MESMA linha retoma até o
mesmo N (base já completa é pulada).
Saídas: {saida-dir}/dec_camadas_{base}_v4b.{json,pt} ou {saida-dir}/dec_base_emb_{base}_v4b.{json,pt}.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import comum as C  # noqa: E402
import sonda_v4 as S4  # noqa: E402
import sonda_v4b as SB  # noqa: E402
from treinar_v4 import D_H, VOCAB, _Matriz, lr_de  # noqa: E402

LN2 = math.log(2)
PREFIXO = {"camadas": "dec_camadas", "emb": "dec_base_emb"}


def treinar_base(args, nome_base: str, t_ini: float, dev: str) -> bool:
    """True se a base terminou (ou já estava completa); False se parou por timebox."""
    pref = PREFIXO[args.modo]
    sd = Path(args.saida_dir)
    saida, saida_pt = sd / f"{pref}_{nome_base}_v4b.json", sd / f"{pref}_{nome_base}_v4b.pt"
    if saida.exists() and json.loads(saida.read_text()).get("completo"):
        C.log(f"{nome_base}/{args.modo}: já completo ({saida}); nada a fazer")
        return True
    if time.time() - t_ini > 60 * (args.timebox_min - args.margem_min):
        C.log(f"{nome_base}/{args.modo}: sem tempo para começar (timebox); rode a MESMA linha de novo")
        return False
    torch.manual_seed(args.semente)
    dados = Path(args.dados)
    meta = json.loads((dados / "meta.json").read_text())
    treino = np.load(dados / f"treino_{nome_base}.npy", mmap_mode="r")
    val = np.load(dados / f"val_{nome_base}.npy", mmap_mode="r")[: args.val_max]
    seq = int(meta["seq"]) if not args.seq_max else min(int(meta["seq"]), args.seq_max)
    N, lote, micro = args.passos, args.lote, min(args.micro, args.lote)
    assert seq % C.K == 0 and lote % micro == 0
    if len(treino) < N * lote:
        raise SystemExit(f"treino tem {len(treino)} sequências < N×lote = {N * lote}")

    base = C.carregar_base(nome_base, dev)
    base.descartar_cabeca()
    assert base.vocab == VOCAB[nome_base] and base.d_h == D_H
    n_tot = SB.n_camadas(base)
    if args.modo == "camadas":
        cams = [int(c) for c in args.camadas.split(",")] if args.camadas else list(SB.CAMADAS[nome_base])
        assert all(0 < c < n_tot for c in cams), (cams, n_tot)
        fontes = [SB.nome_fonte_camada(c) for c in cams]
    else:
        fontes = [SB.nome_fonte_emb(int(w)) for w in args.janelas.split(",")]

    def ids(arr, i0, n):
        return torch.from_numpy(np.asarray(arr[i0:i0 + n, :seq], dtype=np.int64)).to(dev, non_blocking=True)

    def f_e_alvos(x):
        return SB.feats(base, x, fontes), C.alvos_de(x).reshape(-1, C.K)

    # paridade: a última camada pelo caminho de h_camadas == h da v4 (comum.Base*.h), mesmo autocast
    paridade = None
    if args.modo == "camadas":
        x = ids(val, 0, 1)
        with torch.no_grad(), C.autocast(dev):
            ref = base.h(x).float()
            hl = SB.h_camadas(base, x, [n_tot])[n_tot]
        dif = float((hl - ref).abs().max())
        paridade = {"camada": n_tot, "max_abs": dif, "relerr": dif / float(ref.abs().max()), "ok": dif <= 1e-2 * float(ref.abs().max())}   # esperado 0 (mesmo caminho); 1% só tolera ruído de bf16
        C.log(f"{nome_base}: paridade última camada {paridade}")
        if not paridade["ok"]:
            raise SystemExit(3)

    # μ, σ por fonte (pré-condicionamento; mesma regra da v4, por fonte)
    estat, mu, sigma = {}, {}, {}
    with torch.no_grad():
        acc = {f: [] for f in fontes}
        for i in range(0, min(args.n_estat, len(treino)), micro):
            fs, _ = f_e_alvos(ids(treino, i, micro))
            for f in fontes:
                acc[f].append(fs[f])
        for f in fontes:
            hs = torch.cat(acc[f])
            mu[f], sigma[f] = hs.mean(0), hs.std(0).clamp_min(1e-6)
            estat[f] = {"blocos": int(hs.shape[0]), "norma_media": float(hs.norm(dim=1).mean()),
                        "sigma_min": float(sigma[f].min()), "sigma_mediana": float(sigma[f].median()),
                        "sigma_max": float(sigma[f].max()), "abs_mu_max": float(mu[f].abs().max())}
        del acc
    C.log(f"{nome_base}: estatísticas {estat}")
    sondas = torch.nn.ModuleDict({f: S4.criar(base, VOCAB[nome_base], D_H, mu=mu[f], sigma=sigma[f]) for f in fontes}).to(dev)
    opt = torch.optim.AdamW(sondas.parameters(), lr=args.lr, betas=(0.9, 0.999), weight_decay=0.0,
                            **({"fused": True} if dev == "cuda" else {}))

    @torch.no_grad()
    def validar() -> dict:
        sondas.eval()
        soma = {f: torch.zeros(C.K, dtype=torch.float64) for f in fontes}
        n = 0
        for i in range(0, len(val), micro):
            fs, al = f_e_alvos(ids(val, i, micro))
            for f in fontes:
                soma[f] += sondas[f].nats(fs[f], al, exato=True).double().sum(0).cpu()
            n += al.shape[0]
        return {f: {"bits_por_posicao": (soma[f] / LN2 / n).tolist()} for f in fontes} | {"_blocos": n}

    ck_dir = Path(args.ckpt_dir)
    ck_dir.mkdir(parents=True, exist_ok=True)
    ck = ck_dir / f"{pref}_{nome_base}_v4b.pt"
    pontos_val = sorted({0} | {int(round(f * N)) for f in np.linspace(0.1, 1.0, 10)})
    estado = {"passo": 0, "curva": [], "val": [], "segundos_treino": 0.0, "execucoes": [], "hash_backbone_inicio": None}
    melhor = {f: [None] * C.K for f in fontes}
    if ck.exists():
        d = torch.load(ck, map_location="cpu", weights_only=False)
        if d["N"] != N or d["lote"] != lote or d["seq"] != seq or d["fontes"] != fontes:
            raise SystemExit(f"checkpoint {ck} incompatível")
        sondas.load_state_dict(d["sondas"])
        opt.load_state_dict(d["opt"])
        estado, melhor = d["estado"], d["melhor"]
        C.log(f"{nome_base}: retomando do passo {estado['passo']}")

    def congelados():
        e = S4.matriz_vocab(base)[0]
        return {**base.modulos_congelados(), "sonda_E": _Matriz(e)}

    if estado["hash_backbone_inicio"] is None:
        estado["hash_backbone_inicio"] = C.hash_modulos(congelados())

    def salvar_ck():
        tmp = ck.with_suffix(".tmp")
        torch.save({"N": N, "lote": lote, "seq": seq, "fontes": fontes, "sondas": sondas.state_dict(),
                    "opt": opt.state_dict(), "estado": estado, "melhor": melhor}, tmp)
        tmp.replace(ck)

    def registrar_val(s: int):
        v = validar()
        estado["val"].append({"passo": s, **v})
        for f in fontes:
            for k in range(C.K):
                b = v[f]["bits_por_posicao"][k]
                if melhor[f][k] is None or b < melhor[f][k]["bits"]:
                    melhor[f][k] = {"passo": s, "bits": b, "estado": sondas[f].estado_k(k)}
        C.log(f"{nome_base} val passo {s}: " + "; ".join(f"{f} {[round(x, 3) for x in v[f]['bits_por_posicao']]}" for f in fontes))

    def resultado(completo: bool, extra=None):
        s = estado["passo"]
        v0 = next((v for v in estado["val"] if v["passo"] == 0), None)
        return {"meta": C.metadados(f"{pref}_{nome_base}_v4b: sondas lineares por posição k=1..4, fontes {fontes} (Adendo 6)"),
                "versao": "v4b", "modo": args.modo, "base": nome_base, "fontes": fontes, "n_camadas_modelo": n_tot,
                "fracao_profundidade": {f: (int(f[1:]) / n_tot) for f in fontes if f.startswith("c")},
                "norma_antes_da_sonda": SB.NORMA[nome_base] if args.modo == "camadas" else "nenhuma (média de E_in)",
                "config": {**vars(args), "N": N, "seq": seq, "sonda": next(iter(sondas.values())).config,
                           "parametros_por_fonte": next(iter(sondas.values())).contar(), "pontos_val": pontos_val,
                           "dispositivo": dev, "estatisticas": estat, "revisao_backbone": getattr(base, "revisao", None)},
                "completo": completo, "incompleto": not completo, "passos_feitos": s, "N": N, "lote": lote,
                "tokens_alvo_vistos": int(s * lote * (seq - C.K)),
                "hash_lista_docs_treino": meta.get("hash_lista_docs_treino"),
                "segundos_treino": estado["segundos_treino"], "segundos_por_passo": estado["segundos_treino"] / max(1, s),
                "curva_treino": estado["curva"], "validacao": estado["val"], "execucoes": estado["execucoes"],
                "melhor_por_fonte": {f: [{"passo": m["passo"], "bits": m["bits"]} if m else None for m in melhor[f]] for f in fontes},
                "bits_val_passo0": {f: v0[f]["bits_por_posicao"] for f in fontes} if v0 else None,
                "paridade_ultima_camada": paridade,
                "hash_backbone_inicio": estado["hash_backbone_inicio"], **(extra or {})}

    inicio_exec = estado["passo"]
    seg_ini = estado["segundos_treino"]
    t_ck = time.time()
    C.log(f"{nome_base}/{args.modo}: fontes {fontes}, N={N}, lote {lote}, seq {seq}, início {inicio_exec}, dev {dev}")
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    ema = None
    s = estado["passo"]
    parou = False
    nm = lote // micro
    while s < N:
        if s in pontos_val and not any(v["passo"] == s for v in estado["val"]):
            registrar_val(s)
            C.salvar_json(saida, resultado(False))
        t0 = time.time()
        lr = lr_de(s, N, args.lr, args.lr_min, args.aquec)
        for g in opt.param_groups:
            g["lr"] = lr
        sondas.train()
        opt.zero_grad(set_to_none=True)
        tot = {f: 0.0 for f in fontes}
        for m in range(nm):
            fs, al = f_e_alvos(ids(treino, s * lote + m * micro, micro))
            for f in fontes:                       # backward por fonte: sondas independentes, menos memória
                with C.autocast(dev):
                    perda = sondas[f].perda(fs[f], al) / nm
                perda.backward()
                tot[f] += float(perda.detach())
        opt.step()
        C.sinc(dev)
        estado["segundos_treino"] += time.time() - t0
        media = float(np.mean(list(tot.values())))
        ema = media if ema is None else 0.95 * ema + 0.05 * media
        if s % max(1, N // 100) == 0 or s == N - 1:
            estado["curva"].append([s, {f: tot[f] / LN2 for f in fontes}, ema / LN2, lr])
            C.log(f"{nome_base} passo {s}/{N}: bits/token {[round(tot[f] / LN2, 3) for f in fontes]} ema {ema / LN2:.3f} "
                  f"({estado['segundos_treino']:.0f}s de treino, {time.time() - t_ini:.0f}s no item)")
        s += 1
        estado["passo"] = s
        if time.time() - t_ck > 60 * args.ckpt_min and s < N:
            salvar_ck()
            t_ck = time.time()
        if time.time() - t_ini > 60 * args.timebox_min and s < N:
            parou = True
            break
    estado["execucoes"].append({"de": inicio_exec, "ate": s, "segundos_item": time.time() - t_ini,
                                "segundos_por_passo_exec": (estado["segundos_treino"] - seg_ini) / max(1, s - inicio_exec),
                                "memoria_pico_gb": (torch.cuda.max_memory_allocated() / 1e9) if dev == "cuda" else None})
    if parou:
        salvar_ck()
        C.salvar_json(saida, resultado(False, {"motivo": "timebox"}))
        C.log(f"{nome_base}: TIMEBOX no passo {s}/{N}; rode a MESMA linha de novo para retomar")
        return False
    if not any(v["passo"] == N for v in estado["val"]):
        registrar_val(N)
    hash_fim = C.hash_modulos(congelados())
    v70 = min((v for v in estado["val"] if v["passo"] >= 0.7 * N), key=lambda v: v["passo"])
    vf = estado["val"][-1]
    conv = {}
    for f in fontes:
        q = [v70[f]["bits_por_posicao"][k] - vf[f]["bits_por_posicao"][k] for k in range(C.K)]
        conv[f] = {"passo_70pct": v70["passo"], "queda_bits_ultimos_30pct_por_k": q,
                   "convergiu_por_k_(queda<=0,10)": [x <= 0.10 for x in q]}
    SB.salvar_pequeno(saida_pt, nome_base, args.modo, dict(sondas.items()), melhor, {"N": N, "lote": lote})
    C.salvar_json(saida, resultado(True, {"hash_backbone_fim": hash_fim,
                                          "backbone_inalterado": hash_fim == estado["hash_backbone_inicio"],
                                          "guarda_convergencia": conv, "saida_pt": saida_pt.name}))
    if ck.exists():
        ck.unlink()
    C.log(f"{nome_base}/{args.modo}: completo, {s} passos; JSON em {saida}")
    del sondas, opt, base
    gc.collect()
    if dev == "cuda":
        torch.cuda.empty_cache()
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="calm | pythia | calm,pythia")
    ap.add_argument("--modo", choices=["camadas", "emb"], required=True)
    ap.add_argument("--camadas", default=None, help="sobrepõe sonda_v4b.CAMADAS (só testes)")
    ap.add_argument("--janelas", default="4,8")
    ap.add_argument("--dados", required=True)
    ap.add_argument("--passos", type=int, required=True)
    ap.add_argument("--lote", type=int, default=8)
    ap.add_argument("--micro", type=int, default=8)
    ap.add_argument("--seq-max", type=int, default=None)
    ap.add_argument("--val-max", type=int, default=64)
    ap.add_argument("--n-estat", type=int, default=32)
    ap.add_argument("--saida-dir", required=True)
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--lr-min", type=float, default=1e-4)
    ap.add_argument("--aquec", type=float, default=0.02)
    ap.add_argument("--timebox-min", type=float, default=23)
    ap.add_argument("--margem-min", type=float, default=4, help="não começa uma base nova com menos que isto de timebox")
    ap.add_argument("--ckpt-min", type=float, default=6)
    ap.add_argument("--semente", type=int, default=0)
    ap.add_argument("--rapido", action="store_true")
    args = ap.parse_args()
    t_ini = time.time()
    dev = C.dispositivo()
    for b in args.base.split(","):
        assert b in VOCAB, b
        if not treinar_base(args, b, t_ini, dev):
            return
    C.log(f"todas as bases completas ({args.base}, {args.modo}) em {time.time() - t_ini:.0f}s")


if __name__ == "__main__":
    main()
