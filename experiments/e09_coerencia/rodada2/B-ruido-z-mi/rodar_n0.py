"""B-ruido-z-mi (rodada 2, N0, CPU): z verdadeiro + ruído isotrópico → decodificação → razão de excesso de MI.

Ver PLANO.md. Duas fases:
  --piloto : 30 posições, N = 200, grade de k → piloto_sigma.json (escolhe σ* com acc por token = alvo)
  (padrão) : 227 posições do r1_C com referência; k ∈ {0; 0,5; 1,5} em N = 500 e {3,4; σ*} em N = 2000
             → resultado_n0.json (gravação incremental)
Uso (Linux): cd CALM_T6 && .venv/bin/python <pasta>/rodar_n0.py [--piloto] [--threads 8]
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
EXP = AQUI.parents[2]
sys.path.insert(0, str(AQUI))
from medidas import correlacao_total, permutar_colunas  # noqa: E402
from posicoes import posicoes_wikitext  # noqa: E402

from calm_t6.brier import decodificar_argmax  # noqa: E402
from calm_t6.registro import metadados, salvar_json  # noqa: E402
from calm_t6.upstream import carregar_autoencoder, carregar_tokenizer, revisao_checkpoint  # noqa: E402

N_GRANDE, N_PEQ = 2000, 500
NIVEIS_PEQ = [0.0, 0.5, 1.5]
GRADE_PILOTO = [3.0, 3.4, 4.0, 4.5, 5.0, 5.5, 6.0, 7.0]
R1C = EXP / "_spark/calm-fila/r1_C-quimeras-pmi.json"
R1F = EXP / "_spark/calm-fila/r1_F-dispersao-vs-margem.json"
REF1 = EXP / "_laco/rodada1/C-quimeras-pmi/referencia.json"


def posicoes_com_ref(tok, B, A):
    """As 227 posições do r1_C com referência, em ordem embaralhada fixa (semente 7)."""
    ordem = np.argsort(A, kind="stable")
    Ao = A[ordem]
    out = []
    for item in posicoes_wikitext(tok, por_doc=5):
        ids = np.asarray(item["ids"])
        for j in item["posicoes"]:
            prev = int(ids[4 * j - 1])
            ini, fim = np.searchsorted(Ao, prev, "left"), np.searchsorted(Ao, prev, "right")
            if fim - ini >= N_GRANDE:
                out.append({"doc": item["doc"], "j": j, "prev": prev, "idx": ordem[ini:fim],
                            "y": ids[4 * j: 4 * j + 4].tolist()})
    perm = np.random.default_rng(7).permutation(len(out))
    return [out[i] for i in perm]


def medir(blocos, semente):
    """Permutação de colunas com a MESMA semente em D e R da posição (controle permutado pareado)."""
    rng = np.random.default_rng(semente)
    x, xp = correlacao_total(blocos), correlacao_total(permutar_colunas(blocos, rng))
    return {"exc_mi": x["mi_pares_soma_mm"] - xp["mi_pares_soma_mm"], "exc_tc": x["tc_mm"] - xp["tc_mm"],
            "h_marg": x["h_marg_soma_mm"], "distintos": int(len(np.unique(blocos, axis=0)))}


@torch.no_grad()
def decodificar_ruido(ae, mu, sig, eps, k, pedaco):
    z = mu + k * sig * eps
    return decodificar_argmax(ae, z, pedaco).cpu().numpy()


def boot_razao(num, den, grupos=None, n=10000, semente=0):
    """IC95% da razão de somas, reamostrando posições (grupos=None) ou grupos (documentos)."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    rng = np.random.default_rng(semente)
    if grupos is None:
        idx = rng.integers(0, len(num), (n, len(num)))
        r = num[idx].sum(1) / den[idx].sum(1)
    else:
        g = np.asarray(grupos)
        ug = np.unique(g)
        mem = [np.where(g == u)[0] for u in ug]
        r = []
        for _ in range(n):
            esc = np.concatenate([mem[i] for i in rng.integers(0, len(ug), len(ug))])
            r.append(num[esc].sum() / den[esc].sum())
        r = np.asarray(r)
    return [float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))]


def boot_dif_razoes(n1, d1, n2, d2, n=10000, semente=1):
    n1, d1, n2, d2 = (np.asarray(v, float) for v in (n1, d1, n2, d2))
    rng = np.random.default_rng(semente)
    idx = rng.integers(0, len(n1), (n, len(n1)))
    r = n1[idx].sum(1) / d1[idx].sum(1) - n2[idx].sum(1) / d2[idx].sum(1)
    return [float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--piloto", action="store_true")
    ap.add_argument("--rapido", action="store_true", help="teste: 3 posições, N reduzido")
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--pedaco", type=int, default=250)
    ap.add_argument("--sigma-estrela", type=float, default=None, help="padrão: lido de piloto_sigma.json")
    ap.add_argument("--saida", default=None)
    ap.add_argument("--exportar-fontes", action="store_true", help="só grava fontes/fontes.npz + fontes_meta.json (sem decodificar)")
    ap.add_argument("--fontes", default=None, help="pasta com fontes.npz/fontes_meta.json (dispensa tokenizer, treino e JSONs do r1)")
    ap.add_argument("--max-posicoes", type=int, default=None, help="só as primeiras M posições da ordem embaralhada")
    ap.add_argument("--dispositivo", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    t0 = time.time()
    dev = args.dispositivo
    ae = carregar_autoencoder(device=dev)
    if args.fontes:
        meta_f = json.loads((Path(args.fontes) / "fontes_meta.json").read_text())
        Rall = np.load(Path(args.fontes) / "fontes.npz")["R"]
        pos = [{**m, "R": Rall[i]} for i, m in enumerate(meta_f["posicoes"])]
        alvo = meta_f["alvo_acc_tok"]
        acc_cab = {(m["doc"], m["j"]): m["acc_tok_cabeca"] for m in meta_f["posicoes"]}
    else:
        tok = carregar_tokenizer("m")
        B = np.load(AQUI / "_saida_dados/blocos_treino.npy", mmap_mode="r")
        A = np.load(AQUI / "_saida_dados/anterior_treino.npy")
        pos = posicoes_com_ref(tok, B, A)
        # alvo de acurácia: cabeça (r1_F, a = 1) nas mesmas posições
        f = json.loads(R1F.read_text())
        i1 = f["config"]["escalas"].index(1.0)
        S = {(p["doc"], p["j"]) for p in pos}
        acc_cab = {(l["doc"], l["j"]): l["acc_tok"][i1] for l in f["por_posicao"] if (l["doc"], l["j"]) in S}
        alvo = float(np.mean(list(acc_cab.values())))
    print(f"{len(pos)} posições com referência ({time.time() - t0:.0f}s)", flush=True)

    def fonte(p, n):
        if "R" in p:                      # fontes exportadas (n < 2000 só no --rapido: as n primeiras)
            R = np.asarray(p["R"][:n], dtype=np.int64)
        else:
            rng = np.random.default_rng(100_000 + 1000 * p["doc"] + p["j"])
            R = np.asarray(B[np.sort(rng.choice(p["idx"], n, replace=False))], dtype=np.int64)
            rng.shuffle(R)
        with torch.no_grad():
            lat = ae.encoder(input_ids=torch.from_numpy(R).to(dev).reshape(1, -1))[0]
        mu, log_std = torch.chunk(lat, 2, dim=-1)
        g = torch.Generator().manual_seed(200_000 + 1000 * p["doc"] + p["j"])
        eps = torch.randn(mu.shape, generator=g).to(dev)
        return R, mu, torch.exp(log_std), eps

    if args.exportar_fontes:
        c = json.loads(R1C.read_text())
        cab = {}
        for l in c["por_posicao"]:
            cab.setdefault((l["doc"], l["j"]), []).append(l)
        ref1 = {(l["doc"], l["j"]): l for l in json.loads(REF1.read_text())["por_posicao"]}
        Rs, metas = [], []
        for p in pos:
            rng = np.random.default_rng(100_000 + 1000 * p["doc"] + p["j"])
            R = np.asarray(B[np.sort(rng.choice(p["idx"], N_GRANDE, replace=False))], dtype=np.int64)
            rng.shuffle(R)
            Rs.append(R.astype(np.int32))
            cl = cab[(p["doc"], p["j"])]
            metas.append({"doc": p["doc"], "j": p["j"], "prev": p["prev"], "ocorrencias": int(len(p["idx"])), "y": p["y"],
                          "cab_exc_mi_n2000": float(np.mean([l["excesso_mi_pares_mm"] for l in cl])),
                          "cab_exc_mi_n500": float(np.mean([l["excesso_mi_pares_mm_n_pequeno"] for l in cl])),
                          "exc_mi_ref_r1": ref1[(p["doc"], p["j"])]["entropias_ref"]["excesso_mi_pares_mm"],
                          "acc_tok_cabeca": acc_cab.get((p["doc"], p["j"]))})
        np.savez_compressed(AQUI / "fontes/fontes.npz", R=np.stack(Rs))
        (AQUI / "fontes/fontes_meta.json").write_text(json.dumps({"alvo_acc_tok": alvo, "posicoes": metas,
            "nota": "R: 2000 blocos-fonte por posição, sementes 100000+1000·doc+j, ordem embaralhada (semente 7)"}))
        print("fontes exportadas", np.stack(Rs).shape, f"{time.time() - t0:.0f}s")
        return

    if args.piloto:
        npil, nps = (3, 50) if args.rapido else (30, 200)
        linhas = []
        for p in pos[:npil]:
            R, mu, sig, eps = fonte(p, nps)
            accs = []
            for k in GRADE_PILOTO:
                D = decodificar_ruido(ae, mu, sig, eps, k, args.pedaco)
                R = np.asarray(R)
                accs.append(float((D == R).mean()))
            linhas.append({"doc": p["doc"], "j": p["j"], "acc_tok": accs})
            print(p["doc"], p["j"], [round(a, 3) for a in accs], f"{time.time() - t0:.0f}s", flush=True)
        curva = np.mean([l["acc_tok"] for l in linhas], 0)
        # acc decresce em k: interpola k(acc) no ponto alvo
        ks = np.asarray(GRADE_PILOTO)
        if curva[-1] > alvo or curva[0] < alvo:
            sigma_estrela = float(ks[np.argmin(np.abs(curva - alvo))])
        else:
            sigma_estrela = float(np.interp(alvo, curva[::-1], ks[::-1]))
        sigma_estrela = round(sigma_estrela, 2)
        print("curva", curva.round(4).tolist(), "alvo", alvo, "σ*", sigma_estrela, flush=True)
        salvar_json(Path(args.saida or AQUI / "piloto_sigma.json"), {
            "meta": metadados("r2 B-ruido-z-mi: piloto para σ* (acc por token = acc da cabeça)",
                              revisao_hf={"autoencoder": revisao_checkpoint("autoencoder")}, dispositivo="cpu",
                              segundos_total=time.time() - t0),
            "config": {"posicoes": npil, "n": nps, "grade_k": GRADE_PILOTO, "alvo_acc_tok_cabeca_r1F_a1": alvo,
                       "fonte_alvo": str(R1F.relative_to(EXP)), "posicoes_alvo": len(acc_cab)},
            "curva_acc_tok": curva.tolist(), "sigma_estrela": sigma_estrela, "por_posicao": linhas})
        return

    sig_est = args.sigma_estrela
    if sig_est is None:
        sig_est = json.loads((AQUI / "piloto_sigma.json").read_text())["sigma_estrela"]
    niveis_grandes = [3.4, sig_est]
    nG, nP = (200, 50) if args.rapido else (N_GRANDE, N_PEQ)
    lista = pos[:3] if args.rapido else pos[: args.max_posicoes]
    saida = Path(args.saida or AQUI / "resultado_n0.json")

    # cabeça (r1_C): excesso por posição, N = 2000 (média das sementes) e N = 500
    if args.fontes:
        cab = {(m["doc"], m["j"]): [{"excesso_mi_pares_mm": m["cab_exc_mi_n2000"], "excesso_mi_pares_mm_n_pequeno": m["cab_exc_mi_n500"]}]
               for m in meta_f["posicoes"]}
        ref1 = {(m["doc"], m["j"]): {"entropias_ref": {"excesso_mi_pares_mm": m["exc_mi_ref_r1"]}} for m in meta_f["posicoes"]}
    else:
        c = json.loads(R1C.read_text())
        cab = {}
        for l in c["por_posicao"]:
            cab.setdefault((l["doc"], l["j"]), []).append(l)
        ref1 = {(l["doc"], l["j"]): l for l in json.loads(REF1.read_text())["por_posicao"]}

    linhas = []

    def resumir():
        res = {"posicoes": len(linhas), "sigma_estrela": sig_est, "alvo_acc_tok": alvo}
        if not linhas:
            return res
        L = linhas
        docs = [l["doc"] for l in L]
        def bloco(chave_d, chave_r, nome):
            num = [l[chave_d]["exc_mi"] for l in L]; den = [l[chave_r]["exc_mi"] for l in L]
            numt = [l[chave_d]["exc_tc"] for l in L]; dent = [l[chave_r]["exc_tc"] for l in L]
            r = float(np.sum(num) / np.sum(den))
            return {"razao_exc_mi": r, "ic95_pos": boot_razao(num, den), "ic95_doc": boot_razao(num, den, docs),
                    "razao_exc_tc": float(np.sum(numt) / np.sum(dent)), "ic95_tc_pos": boot_razao(numt, dent),
                    "exc_mi_media": float(np.mean(num)), "exc_mi_ref_media": float(np.mean(den)),
                    "acc_tok": float(np.mean([l[chave_d]["acc_tok"] for l in L])),
                    "acc_bloco": float(np.mean([l[chave_d]["acc_bloco"] for l in L])),
                    "h_marg_media": float(np.mean([l[chave_d]["h_marg"] for l in L])),
                    "distintos_media": float(np.mean([l[chave_d]["distintos"] for l in L]))}
        res["N500"] = {f"k={k}": bloco(f"D{k}_n500", "R_n500", k) for k in NIVEIS_PEQ + niveis_grandes}
        res["N2000"] = {f"k={k}": bloco(f"D{k}_n2000", "R_n2000", k) for k in niveis_grandes}
        res["referencia"] = {"exc_mi_R_n2000_media": float(np.mean([l["R_n2000"]["exc_mi"] for l in L])),
                             "ic95_exc_mi_R_n2000": boot_razao([l["R_n2000"]["exc_mi"] for l in L], np.ones(len(L))),
                             "exc_mi_R_n500_media": float(np.mean([l["R_n500"]["exc_mi"] for l in L])),
                             "exc_mi_ref_r1_media_mesmas_pos": float(np.mean([l["exc_mi_ref_r1"] for l in L]))}
        # cabeça pareada: N = 2000 contra a referência do r1 (como no r1_C) e contra R desta rodada; N = 500 contra R_n500
        hc2 = [l["cab_exc_mi_n2000"] for l in L]; hc5 = [l["cab_exc_mi_n500"] for l in L]
        rr1 = [l["exc_mi_ref_r1"] for l in L]; R2 = [l["R_n2000"]["exc_mi"] for l in L]; R5 = [l["R_n500"]["exc_mi"] for l in L]
        res["cabeca"] = {"razao_n2000_ref_r1": float(np.sum(hc2) / np.sum(rr1)), "ic95_n2000_ref_r1": boot_razao(hc2, rr1),
                         "razao_n2000_R": float(np.sum(hc2) / np.sum(R2)), "ic95_n2000_R": boot_razao(hc2, R2),
                         "razao_n500_R": float(np.sum(hc5) / np.sum(R5)), "ic95_n500_R": boot_razao(hc5, R5),
                         "acc_tok_r1F": float(np.mean([l["acc_tok_cabeca"] for l in L]))}
        # diferenças pareadas: ruído − cabeça (N = 2000, mesma referência R) e monotonicidade (N = 500)
        difs = {}
        for k in niveis_grandes:
            nk = [l[f"D{k}_n2000"]["exc_mi"] for l in L]
            difs[f"k={k}_menos_cabeca_N2000"] = {"dif": float(np.sum(nk) / np.sum(R2) - np.sum(hc2) / np.sum(R2)),
                                                 "ic95": boot_dif_razoes(nk, R2, hc2, R2)}
        seq = NIVEIS_PEQ + [3.4]
        for a, b in zip(seq[:-1], seq[1:]):
            na = [l[f"D{a}_n500"]["exc_mi"] for l in L]; nb = [l[f"D{b}_n500"]["exc_mi"] for l in L]
            difs[f"k={b}_menos_k={a}_N500"] = {"dif": float(np.sum(nb) / np.sum(R5) - np.sum(na) / np.sum(R5)),
                                               "ic95": boot_dif_razoes(nb, R5, na, R5)}
        res["diferencas"] = difs
        # veredito pelas regras do PLANO
        if len(L) == len(lista):
            r0 = res["N500"]["k=0.0"]["razao_exc_mi"]
            est = res["N2000"][f"k={sig_est}"]
            r34 = res["N2000"]["k=3.4"]
            acc_ok = abs(est["acc_tok"] - alvo) <= 0.10 * alvo
            guardas = {"razao_0sigma_ge_0_9": bool(r0 >= 0.9), "acc_sigma_estrela_dentro_10pc": bool(acc_ok),
                       "exc_R_positivo": bool(res["referencia"]["ic95_exc_mi_R_n2000"][0] > 0)}
            ic = est["ic95_pos"]
            if not all(guardas.values()):
                leitura = "guarda violada: não decide"
            elif ic[0] <= 0.314 <= ic[1] and ic[1] < 0.6:
                leitura = "dispersão/decoder"
            elif est["razao_exc_mi"] >= 0.6:
                leitura = "cabeça"
            else:
                leitura = "inconclusivo"
            mono = [res["N500"][f"k={k}"]["razao_exc_mi"] for k in seq]
            res["veredito"] = {"guardas": guardas, "leitura": leitura,
                               "previsao_Hd_3_4_em_0_20_0_45_e_ic_contem_0_314": bool(0.20 <= r34["razao_exc_mi"] <= 0.45 and r34["ic95_pos"][0] <= 0.314 <= r34["ic95_pos"][1]),
                               "previsao_Hc_ge_0_6": bool(r34["razao_exc_mi"] >= 0.6 and est["razao_exc_mi"] >= 0.6),
                               "monotonica_N500": bool(all(x > y for x, y in zip(mono[:-1], mono[1:]))),
                               "curva_N500": dict(zip([str(k) for k in seq], mono))}
        return res

    def gravar():
        salvar_json(saida, {
            "meta": metadados("r2 B-ruido-z-mi (N0): z verdadeiro + ruído → razão de excesso de MI por pares",
                              revisao_hf={"autoencoder": revisao_checkpoint("autoencoder")}, dispositivo=dev,
                              segundos_total=time.time() - t0, threads=args.threads, dispositivo_real=dev),
            "config": {"max_posicoes": args.max_posicoes, "fontes": args.fontes, "niveis_N500": NIVEIS_PEQ + niveis_grandes, "niveis_N2000": niveis_grandes, "N_grande": nG,
                       "N_pequeno": nP, "sigma_estrela": sig_est, "posicoes_total": len(lista),
                       "ruido": "z = μ + k·σ⊙ε, μ/σ do encoder do bloco-fonte, ε ~ N(0, I) fixo por posição (pareado entre níveis)",
                       "fonte": "2000 blocos do WikiText-103 treino que seguem o token anterior da posição (semente 100000+1000·doc+j)",
                       "estimador": "medidas.correlacao_total (Miller-Madow); excesso = valor − valor com colunas permutadas",
                       "razao": "Σ_pos excesso(D_k) / Σ_pos excesso(R), mesmo N; IC95% bootstrap sobre posições (10.000)",
                       "cabeca": "r1_C (média das 2 sementes) e r1_F acc_tok a=1", "rapido": args.rapido},
            "resumo": resumir(), "por_posicao": linhas})

    for ip, p in enumerate(lista):
        R, mu, sig, eps = fonte(p, nG)
        rng = 300_000 + 1000 * p["doc"] + p["j"]          # semente da permutação (igual para R e todos os D)
        lin = {"doc": p["doc"], "j": p["j"], "token_anterior": p["prev"], "ocorrencias": int(p["ocorrencias"]) if "ocorrencias" in p else int(len(p["idx"]))}
        lin["R_n2000"] = medir(R, rng)
        lin["R_n500"] = medir(R[:nP], rng)
        for k in NIVEIS_PEQ:
            D = decodificar_ruido(ae, mu[:nP], sig[:nP], eps[:nP], k, args.pedaco)
            m = medir(D, rng); m["acc_tok"] = float((D == R[:nP]).mean()); m["acc_bloco"] = float((D == R[:nP]).all(1).mean())
            lin[f"D{k}_n500"] = m
        for k in niveis_grandes:
            D = decodificar_ruido(ae, mu, sig, eps, k, args.pedaco)
            m = medir(D, rng); m["acc_tok"] = float((D == R).mean()); m["acc_bloco"] = float((D == R).all(1).mean())
            lin[f"D{k}_n2000"] = m
            m5 = medir(D[:nP], rng); m5["acc_tok"] = float((D[:nP] == R[:nP]).mean()); m5["acc_bloco"] = float((D[:nP] == R[:nP]).all(1).mean())
            lin[f"D{k}_n500"] = m5
        cl = cab.get((p["doc"], p["j"]), [])
        lin["cab_exc_mi_n2000"] = float(np.mean([l["excesso_mi_pares_mm"] for l in cl])) if cl else None
        lin["cab_exc_mi_n500"] = float(np.mean([l["excesso_mi_pares_mm_n_pequeno"] for l in cl])) if cl else None
        lin["exc_mi_ref_r1"] = ref1[(p["doc"], p["j"])]["entropias_ref"]["excesso_mi_pares_mm"]
        lin["acc_tok_cabeca"] = acc_cab.get((p["doc"], p["j"]))
        linhas.append(lin)
        print(f"[{ip + 1}/{len(lista)}] doc {p['doc']} j {p['j']}: R {lin['R_n2000']['exc_mi']:.3f} "
              f"D3.4 {lin['D3.4_n2000']['exc_mi']:.3f} D{sig_est} {lin[f'D{sig_est}_n2000']['exc_mi']:.3f} "
              f"acc* {lin[f'D{sig_est}_n2000']['acc_tok']:.3f} ({time.time() - t0:.0f}s)", flush=True)
        if (ip + 1) % 10 == 0 or ip + 1 == len(lista):
            gravar()
    print(json.dumps(resumir(), indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
