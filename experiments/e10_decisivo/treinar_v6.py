"""v6 (Adendo 8): cópia de treinar_v4.py com UMA mudança — a matriz de vocabulário E da sonda é TREINÁVEL (sonda_v6:
nn.Parameter fp32, init = cópia da âncora do backbone; Pythia embed_out, CALM embed_tokens), num grupo do AdamW com lr
próprio (--lr-E, pico; mesmo aquecimento e cosseno, mínimo = --lr-min · lr_E/lr). A âncora original segue congelada no
backbone (o hash inclui a âncora). "Melhor ponto por k" guarda (A_k, b_k) e a E daquele passo (E_snap; passo 0 = âncora).
Saídas com rótulo v6; o checkpoint de retomada inclui E, o estado do Adam de E e as E do melhor ponto.
Texto original da v4:
v4 (Adendo 5): treino das SONDAS LINEARES por posição k=1..4 (sonda_v4) sobre h congelado, calculado on the fly.

Receita (idêntica nos dois braços): mesmo fluxo do Pile da v2/v3 ($SAIDA/dec_dados; passo s usa as sequências
[s·lote, (s+1)·lote) de treino_{base}.npy, mesma ordem de documentos), backbone congelado (eval, no_grad; CALM em
autocast bf16 como na v2/v3; Pythia em fp32, Adendo 3), AdamW lr 3e-3 (Adendo 5: diagnóstico N0), wd 0, β (0,9; 0,999), sem clip (cada k é um
problema convexo independente), aquecimento linear em 2% e cosseno até 1e-4. N e lote vêm da linha de fila (--passos,
--lote), os MESMOS nos dois braços.
Validação (fp32 exato) nas primeiras --val-max sequências de val_{base}.npy no passo 0 e a cada 10% de N; para CADA k
guarda-se o melhor ponto de validação (as sondas são independentes, então escolher o melhor passo por k é legítimo).
No passo 0 da Pythia, k=1 é exatamente embed_out(h) = Pythia completa (verificado em `identidade_pythia_passo0`).
Checkpoint de retomada em --ckpt-dir a cada --ckpt-min; timebox interno --timebox-min (salva e sai com "incompleto";
rodar a MESMA linha de novo retoma até o mesmo N). Final pequeno (A, b finais + melhores por k, fp32, ~34 MB) em --saida-pt.
Uso (v6): python3 treinar_v6.py --base calm|pythia --dados "$SAIDA/dec_dados" --passos 3500 --lote 8 --lr 3e-3 --lr-E 3e-4
       --val-max 64 --saida "$SAIDA/dec_sonda_calm_v6.json" --saida-pt "$SAIDA/dec_sonda_calm_v6.pt" --ckpt-dir "$SAIDA/dec_ckpt_v6"
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import comum as C  # noqa: E402
import sonda_v6 as S  # noqa: E402

VOCAB = {"calm": 128257, "pythia": 50304}
D_H = 1024
LN2 = math.log(2)


def lr_de(s: int, n: int, pico: float, minimo: float, aquec: float) -> float:
    a = max(1, int(round(aquec * n)))
    if s < a:
        return pico * (s + 1) / a
    fr = (s - a) / max(1, n - a)
    return minimo + (pico - minimo) * 0.5 * (1 + math.cos(math.pi * min(1.0, fr)))


class _Matriz(torch.nn.Module):
    def __init__(self, w):
        super().__init__()
        self.register_buffer("w", w, persistent=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", choices=["calm", "pythia"], required=True)
    ap.add_argument("--dados", required=True)
    ap.add_argument("--passos", type=int, required=True)
    ap.add_argument("--lote", type=int, default=8)
    ap.add_argument("--micro", type=int, default=8)
    ap.add_argument("--seq-max", type=int, default=None, help="corta as sequências (só testes na CPU)")
    ap.add_argument("--val-max", type=int, default=64)
    ap.add_argument("--n-estat", type=int, default=32, help="seqs de treino para μ, σ de h (pré-condicionamento)")
    ap.add_argument("--saida", required=True)
    ap.add_argument("--saida-pt", required=True)
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--lr-min", type=float, default=1e-4)
    ap.add_argument("--lr-E", type=float, default=3e-4, help="v6: lr de pico da E treinável (mesma forma de cronograma)")
    ap.add_argument("--aquec", type=float, default=0.02)
    ap.add_argument("--timebox-min", type=float, default=24)
    ap.add_argument("--ckpt-min", type=float, default=8)
    ap.add_argument("--semente", type=int, default=0)
    ap.add_argument("--rapido", action="store_true")
    args = ap.parse_args()
    t_ini = time.time()
    dev = C.dispositivo()
    saida = Path(args.saida)
    if saida.exists() and json.loads(saida.read_text()).get("completo"):
        C.log(f"{args.base}: já completo ({saida}); nada a fazer")
        return
    torch.manual_seed(args.semente)
    dados = Path(args.dados)
    meta = json.loads((dados / "meta.json").read_text())
    treino = np.load(dados / f"treino_{args.base}.npy", mmap_mode="r")
    val = np.load(dados / f"val_{args.base}.npy", mmap_mode="r")[: args.val_max]
    seq = int(meta["seq"]) if not args.seq_max else min(int(meta["seq"]), args.seq_max)
    assert seq % C.K == 0
    N, lote, micro = args.passos, args.lote, min(args.micro, args.lote)
    assert lote % micro == 0
    if len(treino) < N * lote:
        raise SystemExit(f"treino tem {len(treino)} sequências < N×lote = {N * lote}")

    base = C.carregar_base(args.base, dev)
    base.descartar_cabeca()
    assert base.vocab == VOCAB[args.base] and base.d_h == D_H, (base.vocab, base.d_h)
    # estatísticas de h (μ, σ por coordenada) nas primeiras --n-estat sequências de TREINO do braço (mesma regra nos
    # dois braços): só pré-condicionam o otimizador (A = W·diag(1/σ), b = c − Aμ); a init continua A = I, b = 0.
    with torch.no_grad():
        hs = []
        for i in range(0, min(args.n_estat, len(treino)), micro):
            x = torch.from_numpy(np.asarray(treino[i:i + micro, :seq], dtype=np.int64)).to(dev)
            with C.autocast(dev):
                hs.append(base.h(x).reshape(-1, D_H).float())
        hs = torch.cat(hs)
        mu, sigma = hs.mean(0), hs.std(0).clamp_min(1e-6)
        estat = {"seqs": min(args.n_estat, len(treino)), "blocos": int(hs.shape[0]), "norma_h_media": float(hs.norm(dim=1).mean()),
                 "sigma_min": float(sigma.min()), "sigma_mediana": float(sigma.median()), "sigma_max": float(sigma.max()),
                 "abs_mu_max": float(mu.abs().max())}
        del hs
    C.log(f"{args.base}: estatísticas de h {estat}")
    sonda = S.criar(base, VOCAB[args.base], D_H, mu=mu, sigma=sigma).to(dev)
    E_ancora, _ = S.matriz_vocab(base)          # âncora congelada do backbone (referência; não é otimizada)
    p_ab, p_E = sonda.grupos()
    razao_E = args.lr_E / args.lr
    opt = torch.optim.AdamW([{"params": p_ab, "lr": args.lr, "nome": "A_b", "fator": 1.0},
                             {"params": p_E, "lr": args.lr_E, "nome": "E", "fator": razao_E}],
                            lr=args.lr, betas=(0.9, 0.999), weight_decay=0.0,
                            **({"fused": True} if dev == "cuda" else {}))

    def ids(arr, i0, n):
        return torch.from_numpy(np.asarray(arr[i0:i0 + n, :seq], dtype=np.int64)).to(dev, non_blocking=True)

    def h_e_alvos(x):
        with torch.no_grad(), C.autocast(dev):
            h = base.h(x)
        return h.reshape(-1, h.shape[-1]), C.alvos_de(x).reshape(-1, C.K)

    @torch.no_grad()
    def validar() -> dict:
        sonda.eval()
        soma = torch.zeros(C.K, dtype=torch.float64)
        n = 0
        for i in range(0, len(val), micro):
            h, al = h_e_alvos(ids(val, i, micro))
            nt = sonda.nats(h, al, exato=True)
            soma += nt.double().sum(0).cpu()
            n += nt.shape[0]
        bits = (soma / LN2 / n).tolist()
        return {"bits_por_posicao": bits, "bits_media": float(np.mean(bits)), "blocos": n}

    ck_dir = Path(args.ckpt_dir)
    ck_dir.mkdir(parents=True, exist_ok=True)
    ck = ck_dir / f"dec_sonda_{args.base}_v6.pt"
    pontos_val = sorted({0} | {int(round(f * N)) for f in np.linspace(0.1, 1.0, 10)})
    estado = {"passo": 0, "curva": [], "val": [], "segundos_treino": 0.0, "execucoes": [], "hash_backbone_inicio": None}
    melhor = [None] * C.K
    E_snap = {}                                   # passo -> E (CPU fp32) referida por algum melhor[k]; passo 0 = âncora
    if ck.exists():
        d = torch.load(ck, map_location="cpu", weights_only=False)
        if d["N"] != N or d["lote"] != lote or d["seq"] != seq:
            raise SystemExit(f"checkpoint {ck} incompatível")
        sonda.load_state_dict(d["sonda"])
        opt.load_state_dict(d["opt"])
        estado, melhor, E_snap = d["estado"], d["melhor"], d["E_snap"]
        C.log(f"{args.base}: retomando do passo {estado['passo']}")

    def congelados():
        return {**base.modulos_congelados(), "E_ancora": _Matriz(E_ancora)}

    if estado["hash_backbone_inicio"] is None:
        estado["hash_backbone_inicio"] = C.hash_modulos(congelados())

    def salvar_ck():
        tmp = ck.with_suffix(".tmp")
        torch.save({"N": N, "lote": lote, "seq": seq, "sonda": sonda.state_dict(), "opt": opt.state_dict(),
                    "estado": estado, "melhor": melhor, "E_snap": E_snap}, tmp)
        tmp.replace(ck)

    def registrar_val(s: int):
        v = validar()
        v["deriva_E"] = sonda.deriva_E(E_ancora)
        estado["val"].append({"passo": s, **v})
        for k in range(C.K):
            b = v["bits_por_posicao"][k]
            if melhor[k] is None or b < melhor[k]["bits"]:
                melhor[k] = {"passo": s, "bits": b, "estado": sonda.estado_k(k)}
                if s != 0 and s not in E_snap:
                    E_snap[s] = sonda.E.detach().float().cpu().clone()
        for p in [p for p in E_snap if p not in {m["passo"] for m in melhor if m}]:
            del E_snap[p]                          # só ficam as E referidas por algum melhor[k]
        C.log(f"{args.base} deriva de E: {v['deriva_E']}; E guardadas nos passos {sorted(E_snap)}")
        C.log(f"{args.base} val passo {s}: bits/k {[round(x, 3) for x in v['bits_por_posicao']]}")

    def resultado(completo: bool, extra=None):
        s = estado["passo"]
        v0 = next((v for v in estado["val"] if v["passo"] == 0), None)
        return {"meta": C.metadados(f"dec_sonda_{args.base}_v6: sondas lineares por posição k=1..4 sobre h congelado, E treinável (Adendo 8)"),
                "versao": "v6_sonda_linear_E_treinavel",
                "config": {**vars(args), "N": N, "seq": seq, "sonda": sonda.config, "parametros": sonda.contar(),
                           "pontos_val": pontos_val, "dispositivo": dev, "estatisticas_h": estat, "revisao_backbone": getattr(base, "revisao", None),
                           "otimizador": "AdamW(β=(0,9; 0,999), wd 0, sem clip) sobre (W, c) com A = W·diag(1/σ), b = c − Aμ (lr) e E (lr_E); aquecimento linear + cosseno, lr_E(s) = lr(s)·lr_E/lr",
                "lr_E": args.lr_E, "razao_lr_E": razao_E},
                "completo": completo, "incompleto": not completo, "passos_feitos": s, "N": N, "lote": lote,
                "tokens_alvo_vistos": int(s * lote * (seq - C.K)),
                "hash_lista_docs_treino": meta.get("hash_lista_docs_treino"),
                "segundos_treino": estado["segundos_treino"],
                "segundos_por_passo": estado["segundos_treino"] / max(1, s),
                "curva_treino": estado["curva"], "validacao": estado["val"], "execucoes": estado["execucoes"],
                "melhor_por_k": [{"passo": m["passo"], "bits": m["bits"]} if m else None for m in melhor],
                "bits_val_passo0": v0["bits_por_posicao"] if v0 else None,
                "hash_backbone_inicio": estado["hash_backbone_inicio"], **(extra or {})}

    inicio_exec = estado["passo"]
    estado["passo_inicial_exec"] = inicio_exec
    estado["segundos_treino_ini_exec"] = estado["segundos_treino"]
    t_ck = time.time()
    C.log(f"{args.base}: N={N}, lote {lote}, seq {seq}, parâmetros {sonda.contar()}, início {inicio_exec}, dev {dev}")
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    identidade = None
    if args.base == "pythia" and inicio_exec == 0:
        # passo 0: k=1 da sonda (A=I, b=0, s=1) == Pythia completa (embed_out(h)) nas mesmas posições, fp32
        x = ids(val, 0, min(2, len(val)))
        with torch.no_grad(), C.fp32(dev):
            lg = base.modelo(x).logits[:, C.K - 1:-1:C.K].reshape(-1, base.vocab).float()
            ref = torch.nn.functional.cross_entropy(lg, x[:, C.K::C.K].reshape(-1), reduction="none")
        h, al = h_e_alvos(x)
        nk1 = sonda.nats(h, al, exato=True)[:, 0]
        identidade = {"max_abs_dif_nats": float((nk1 - ref).abs().max()), "bits_sonda_k1": float(nk1.mean() / LN2),
                      "bits_pythia_completa": float(ref.mean() / LN2), "blocos": int(ref.numel())}
        identidade["ok"] = identidade["max_abs_dif_nats"] < 1e-3
        estado["identidade"] = identidade
        C.log(f"identidade Pythia passo 0: {identidade}")
    identidade = estado.get("identidade", identidade)
    ema = None
    s = estado["passo"]
    parou = False
    while s < N:
        if s in pontos_val and not any(v["passo"] == s for v in estado["val"]):
            registrar_val(s)
            C.salvar_json(saida, resultado(False, {"identidade_pythia_passo0": identidade}))
        t0 = time.time()
        lr = lr_de(s, N, args.lr, args.lr_min, args.aquec)
        for g in opt.param_groups:
            g["lr"] = lr * g["fator"]
        sonda.train()
        opt.zero_grad(set_to_none=True)
        tot = 0.0
        for m in range(lote // micro):
            h, al = h_e_alvos(ids(treino, s * lote + m * micro, micro))
            with C.autocast(dev):
                perda = sonda.perda(h, al) / (lote // micro)
            perda.backward()
            tot += float(perda.detach())
        opt.step()
        C.sinc(dev)
        estado["segundos_treino"] += time.time() - t0
        ema = tot if ema is None else 0.95 * ema + 0.05 * tot
        if s % max(1, N // 100) == 0 or s == N - 1:
            estado["curva"].append([s, tot / LN2, ema / LN2, lr])
            C.log(f"{args.base} passo {s}/{N}: bits/token {tot / LN2:.3f} ema {ema / LN2:.3f} "
                  f"({estado['segundos_treino']:.0f}s de treino, {time.time() - t_ini:.0f}s no item)")
        s += 1
        estado["passo"] = s
        if time.time() - t_ck > 60 * args.ckpt_min and s < N:
            salvar_ck()
            t_ck = time.time()
        if time.time() - t_ini > 60 * args.timebox_min and s < N:
            parou = True
            break
    seg_exec = estado["segundos_treino"] - estado["segundos_treino_ini_exec"]
    estado["execucoes"].append({"de": inicio_exec, "ate": s, "segundos_item": time.time() - t_ini,
                                "segundos_por_passo_exec": seg_exec / max(1, s - inicio_exec),
                                "memoria_pico_gb": (torch.cuda.max_memory_allocated() / 1e9) if dev == "cuda" else None})
    if parou:
        salvar_ck()
        C.salvar_json(saida, resultado(False, {"motivo": "timebox", "identidade_pythia_passo0": identidade}))
        C.log(f"{args.base}: TIMEBOX no passo {s}/{N}; rode a MESMA linha de novo para retomar")
        return
    if not any(v["passo"] == N for v in estado["val"]):
        registrar_val(N)
    hash_fim = C.hash_modulos(congelados())
    # guarda de convergência: queda (bits) entre o ponto de 70% e o final, por k
    v70 = min((v for v in estado["val"] if v["passo"] >= 0.7 * N), key=lambda v: v["passo"])
    vf = estado["val"][-1]
    conv = {"passo_70pct": v70["passo"], "queda_bits_ultimos_30pct_por_k":
            [v70["bits_por_posicao"][k] - vf["bits_por_posicao"][k] for k in range(C.K)]}
    conv["convergiu_por_k_(queda<=0,10)"] = [q <= 0.10 for q in conv["queda_bits_ultimos_30pct_por_k"]]
    S.salvar_pequeno(sonda, args.saida_pt, melhor, E_snap, N, {"base": args.base, "N": N, "lote": lote, "lr_E": args.lr_E})
    C.salvar_json(saida, resultado(True, {"hash_backbone_fim": hash_fim,
                                          "backbone_inalterado": hash_fim == estado["hash_backbone_inicio"],
                                          "guarda_convergencia": conv, "identidade_pythia_passo0": identidade,
                                          "deriva_E_final": estado["val"][-1].get("deriva_E"),
                                          "E_passo_por_k": [m["passo"] for m in melhor],
                                          "saida_pt": Path(args.saida_pt).name}))
    if ck.exists():
        ck.unlink()
    C.log(f"{args.base}: completo, {s} passos em {time.time() - t_ini:.0f}s; JSON em {saida}")


if __name__ == "__main__":
    main()
