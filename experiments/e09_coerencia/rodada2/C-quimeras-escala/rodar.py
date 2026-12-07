"""C-quimeras-escala (rodada 2, N2): a razão de dependência entre posições se mantém em M, L e XL?

Teacher forcing no WikiText-103 (teste), posições `posicoes_wikitext(por_doc=8)` com referência (classe do token
anterior com ≥ 2000 ocorrências no treino), N = 2000 amostras da cabeça oficial por posição, decodificadas por
argmax (fp32). Por posição e escala: excesso de MI por pares e de TC (Miller-Madow, sobre o permutado; a
permutação usa a mesma semente por posição em todas as escalas) em N = 2000 e nas 500 primeiras amostras; a
referência (referencia.json, gerada no Linux) está no MESMO N (2000 e 500). Controle discreto: GPT-2 (124M)
nas suas posições (referencia_gpt2.json), 2000 continuações de 4 tokens com contexto de 128 tokens.
Ver PLANO.md. Uso: python3 rodar.py --saida X.json [--modelos m l xl] [--rapido] [--sem-gpt2]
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

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
from medidas import correlacao_total, permutar_colunas  # noqa: E402
from posicoes import posicoes_wikitext  # noqa: E402

from calm_t6.brier import decodificar_argmax, estados_ocultos  # noqa: E402
from calm_t6.registro import metadados, salvar_json  # noqa: E402
from calm_t6.upstream import carregar_calm, carregar_tokenizer, revisao_checkpoint  # noqa: E402


@torch.no_grad()
def amostrar_cabeca(cabeca, h, ruido):
    """Igual a MLPGenerator.sample, mas com o ruído dado. h (P, H), ruido (P, N, ruido) -> z (P, N, latente)."""
    ne = cabeca.norm_noise(cabeca.noise_embd(ruido))
    hs = cabeca.norm_hidden(cabeca.hidden_embd(h)).unsqueeze(1).expand(-1, ruido.shape[1], -1)
    for bloco in cabeca.mlp_blocks:
        ne = bloco(ne, hs)
    return cabeca.final_layer(ne)


def medir(b, semente):
    rng = np.random.default_rng(semente)
    x, xp = correlacao_total(b), correlacao_total(permutar_colunas(b, rng))
    return {"exc_mi": x["mi_pares_soma_mm"] - xp["mi_pares_soma_mm"], "exc_tc": x["tc_mm"] - xp["tc_mm"],
            "h_marg": x["h_marg_soma_mm"], "distintos": int(len(np.unique(b, axis=0)))}


def boot_razao(num, den, n=10000, semente=0, grupos=None):
    num, den = np.asarray(num, float), np.asarray(den, float)
    rng = np.random.default_rng(semente)
    if grupos is None:
        idx = rng.integers(0, len(num), (n, len(num)))
        r = num[idx].sum(1) / den[idx].sum(1)
    else:
        g = np.asarray(grupos); ug = np.unique(g); mem = [np.where(g == u)[0] for u in ug]
        r = []
        for _ in range(n):
            e = np.concatenate([mem[i] for i in rng.integers(0, len(ug), len(ug))])
            r.append(num[e].sum() / den[e].sum())
        r = np.asarray(r)
    return [float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))]


def boot_dif(n1, n2, den, n=10000, semente=1):
    """IC95% de Σn1/Σden − Σn2/Σden, reamostrando posições (pareado)."""
    n1, n2, den = (np.asarray(v, float) for v in (n1, n2, den))
    rng = np.random.default_rng(semente)
    idx = rng.integers(0, len(den), (n, len(den)))
    r = (n1[idx].sum(1) - n2[idx].sum(1)) / den[idx].sum(1)
    return [float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))]


def rodar_calm(nome, itens, ref, args, dev, log):
    t = time.time()
    modelo = carregar_calm(nome, device=dev)
    cab, ae = modelo.generative_head, modelo.ae_model
    t_carga = time.time() - t
    linhas = []
    for item in itens:
        js = [j for j in item["posicoes"] if (item["doc"], j) in ref]
        if not js:
            continue
        ids = torch.tensor([item["ids"]], device=dev)
        h = estados_ocultos(modelo, ids)[0]
        hsel = h[[j - 1 for j in js]]
        for s in args.sementes:
            g = torch.Generator(device=dev).manual_seed(1000 * s + item["doc"])
            ruido = torch.rand((len(js), args.n, cab.noise_size), generator=g, device=dev) - 0.5
            z = amostrar_cabeca(cab, hsel, ruido)
            blocos = decodificar_argmax(ae, z.reshape(-1, z.shape[-1]), args.pedaco_dec).reshape(len(js), args.n, 4).cpu().numpy()
            for i, j in enumerate(js):
                b = blocos[i]
                sem = 500_000 + 1000 * item["doc"] + j
                m2, m5 = medir(b, sem), medir(b[: args.n_pequeno], sem)
                _, cont = np.unique(b, axis=0, return_counts=True)
                linhas.append({"modelo": nome, "doc": item["doc"], "j": j, "semente": s,
                               "n2000": m2, "n500": m5, "frac_bloco_mais_votado": float(cont.max() / args.n)})
        log(f"  {nome} doc {item['doc']}: {len(js)} posições")
    del modelo, cab, ae
    gc.collect()
    if dev == "cuda":
        torch.cuda.empty_cache()
    return linhas, t_carga, time.time() - t


@torch.no_grad()
def rodar_gpt2(refg, args, dev, log):
    from transformers import GPT2LMHeadModel
    t = time.time()
    m = GPT2LMHeadModel.from_pretrained("gpt2").to(dev).eval()
    linhas = []
    lote = min(args.n, 1000)
    for p in refg:
        ctx = torch.tensor([p["ctx"]], device=dev)
        out = m(ctx, use_cache=True)
        lp0, pkv0 = out.logits[0, -1], out.past_key_values
        g = torch.Generator(device=dev).manual_seed(p["doc"] * 1000 + p["j"])
        amostras = []
        for _ in range(args.n // lote):
            pkv = tuple((k.expand(lote, -1, -1, -1).contiguous(), v.expand(lote, -1, -1, -1).contiguous()) for k, v in pkv0)
            logits, seq = lp0.expand(lote, -1), []
            for tt in range(4):
                x = torch.multinomial(torch.softmax(logits.float(), -1), 1, generator=g)
                seq.append(x)
                if tt < 3:
                    o = m(x, past_key_values=pkv, use_cache=True)
                    pkv, logits = o.past_key_values, o.logits[:, -1]
            amostras.append(torch.cat(seq, 1).cpu().numpy())
        b = np.concatenate(amostras)
        sem = 700_000 + 1000 * p["doc"] + p["j"]
        linhas.append({"doc": p["doc"], "j": p["j"], "n2000": medir(b, sem), "n500": medir(b[: args.n_pequeno], sem),
                       "ref": p["ref"]})
    log(f"  GPT-2: {len(linhas)} posições ({time.time() - t:.0f}s)")
    return linhas, time.time() - t


def resumir_modelo(L, ref, chaveN, refN):
    num = [l[chaveN]["exc_mi"] for l in L]; den = [ref[(l["doc"], l["j"])][refN]["excesso_mi_pares_mm"] for l in L]
    numt = [l[chaveN]["exc_tc"] for l in L]; dent = [ref[(l["doc"], l["j"])][refN]["excesso_tc_mm"] for l in L]
    docs = [l["doc"] for l in L]
    return {"posicoes": len(L), "razao_exc_mi": float(np.sum(num) / np.sum(den)), "ic95_pos": boot_razao(num, den),
            "ic95_doc": boot_razao(num, den, grupos=docs),
            "razao_exc_tc": float(np.sum(numt) / np.sum(dent)), "ic95_tc_pos": boot_razao(numt, dent),
            "exc_mi_media": float(np.mean(num)), "exc_mi_ref_media": float(np.mean(den)),
            "h_marg_media": float(np.mean([l[chaveN]["h_marg"] for l in L])),
            "distintos_media": float(np.mean([l[chaveN]["distintos"] for l in L]))}


def media_sementes(linhas):
    """Uma linha por (modelo, doc, j): média das sementes."""
    agg = {}
    for l in linhas:
        agg.setdefault((l["modelo"], l["doc"], l["j"]), []).append(l)
    out = []
    for (mod, d, j), ls in agg.items():
        r = {"modelo": mod, "doc": d, "j": j}
        for N in ("n2000", "n500"):
            r[N] = {k: float(np.mean([l[N][k] for l in ls])) for k in ("exc_mi", "exc_tc", "h_marg", "distintos")}
        r["frac_bloco_mais_votado"] = float(np.mean([l["frac_bloco_mais_votado"] for l in ls]))
        out.append(r)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelos", nargs="+", default=["m", "l", "xl"])
    ap.add_argument("--saida", required=True)
    ap.add_argument("--rapido", action="store_true", help="teste: 2 documentos, N = 200, GPT-2 em 3 posições")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--n-pequeno", type=int, default=500)
    ap.add_argument("--por-doc", type=int, default=8)
    ap.add_argument("--sementes", type=int, nargs="+", default=[0])
    ap.add_argument("--pedaco-dec", type=int, default=1000)
    ap.add_argument("--sem-gpt2", action="store_true")
    ap.add_argument("--referencia", default=str(AQUI / "referencia.json"))
    ap.add_argument("--referencia-gpt2", default=str(AQUI / "referencia_gpt2.json"))
    args = ap.parse_args()
    if args.rapido:
        args.n, args.n_pequeno, args.pedaco_dec = 200, 50, 100
    t0 = time.time()
    log = lambda s: print(f"[{time.time() - t0:5.0f}s] {s}", flush=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    r = json.loads(Path(args.referencia).read_text())
    ref = {(l["doc"], l["j"]): l["ref"] for l in r["por_posicao"] if l["ref"]}
    tok = carregar_tokenizer("m")
    itens = posicoes_wikitext(tok, por_doc=args.por_doc)
    if args.rapido:
        itens = itens[:2]
    todas, tempos = [], {}
    for nome in args.modelos:
        log(f"modelo {nome}")
        ls, tc, tt = rodar_calm(nome, itens, ref, args, dev, log)
        todas += ls
        tempos[nome] = {"carga_s": tc, "total_s": tt}
    gpt2 = []
    if not args.sem_gpt2 and Path(args.referencia_gpt2).exists():
        refg = json.loads(Path(args.referencia_gpt2).read_text())["por_posicao"]
        if args.rapido:
            refg = refg[:3]
        try:  # revisão r2: falha do controle GPT-2 não pode derrubar os resultados M/L/XL já calculados
            gpt2, tempos["gpt2_s"] = rodar_gpt2(refg, args, dev, log)
        except Exception as e:  # noqa: BLE001
            log(f"  GPT-2 falhou ({type(e).__name__}: {e}); seguindo sem o controle")
            tempos["gpt2_erro"] = f"{type(e).__name__}: {e}"

    pos = media_sementes(todas)
    res = {"modelos": {}, "tempos": tempos}
    por_mod = {m: sorted([p for p in pos if p["modelo"] == m], key=lambda p: (p["doc"], p["j"])) for m in args.modelos}
    for m, L in por_mod.items():
        res["modelos"][m] = {"N2000": resumir_modelo(L, ref, "n2000", "n2000"), "N500": resumir_modelo(L, ref, "n500", "n500"),
                             "frac_bloco_mais_votado_mediana": float(np.median([p["frac_bloco_mais_votado"] for p in L]))}
    # diferenças pareadas nas mesmas posições (mesmo denominador)
    difs = {}
    comuns = None
    for m, L in por_mod.items():
        k = {(p["doc"], p["j"]) for p in L}
        comuns = k if comuns is None else comuns & k
    comuns = sorted(comuns or [])
    idx = {m: {(p["doc"], p["j"]): p for p in L} for m, L in por_mod.items()}
    for a, b in (("xl", "m"), ("l", "m"), ("xl", "l")):
        if a in idx and b in idx and comuns:
            for N in ("n2000", "n500"):
                na = [idx[a][c][N]["exc_mi"] for c in comuns]; nb = [idx[b][c][N]["exc_mi"] for c in comuns]
                den = [ref[c][N]["excesso_mi_pares_mm"] for c in comuns]
                difs[f"{a}_menos_{b}_{N}"] = {"dif": float((np.sum(na) - np.sum(nb)) / np.sum(den)), "ic95": boot_dif(na, nb, den),
                                              "posicoes": len(comuns)}
    res["diferencas"] = difs
    if gpt2:
        res["gpt2"] = {}
        for N in ("n2000", "n500"):
            num = [l[N]["exc_mi"] for l in gpt2]; den = [l["ref"][N]["excesso_mi_pares_mm"] for l in gpt2]
            numt = [l[N]["exc_tc"] for l in gpt2]; dent = [l["ref"][N]["excesso_tc_mm"] for l in gpt2]
            res["gpt2"][N] = {"posicoes": len(gpt2), "razao_exc_mi": float(np.sum(num) / np.sum(den)), "ic95_pos": boot_razao(num, den),
                              "razao_exc_tc": float(np.sum(numt) / np.sum(dent)), "ic95_tc_pos": boot_razao(numt, dent)}
    # veredito (regras do PLANO), só na execução completa
    if not args.rapido and all(m in res["modelos"] for m in ("m", "l", "xl")):
        r2 = {m: res["modelos"][m]["N2000"] for m in ("m", "l", "xl")}
        d = difs.get("xl_menos_m_n2000", {})
        res["veredito"] = {
            "guardas": {"posicoes_ge_300": bool(min(v["posicoes"] for v in r2.values()) >= 300), "referencia_pareada_N": True},
            "abaixo_0_5_nas_tres": bool(all(v["razao_exc_mi"] < 0.5 for v in r2.values())),
            "xl_menos_m_lt_0_15": bool(d.get("dif", 9) < 0.15),
            "escala_resolve": bool(r2["xl"]["razao_exc_mi"] >= 0.6 or (d.get("dif", 0) >= 0.2 and d.get("ic95", [0])[0] > 0)),
            "abre_ramo_E": bool(d.get("dif", 0) >= 0.2 and d.get("ic95", [0])[0] > 0),
            "tc_mesma_direcao": {m: res["modelos"][m]["N2000"]["razao_exc_tc"] for m in ("m", "l", "xl")}}
    print(json.dumps(res, indent=1, ensure_ascii=False), flush=True)
    salvar_json(Path(args.saida), {
        "meta": metadados("r2 C-quimeras-escala: razão de excesso de MI/TC entre posições, M/L/XL, referência pareada em N",
                          revisao_hf={m: revisao_checkpoint(m) for m in args.modelos} | {"autoencoder": revisao_checkpoint("autoencoder")},
                          dispositivo=dev, segundos_total=time.time() - t0,
                          pico_memoria_gpu_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2) if dev == "cuda" else None),
        "config": {**vars(args), "posicoes": f"posicoes_wikitext(por_doc={args.por_doc}), só as com referência",
                   "ruido": "torch.rand(P, N, 64) − 0.5, gerador semeado em 1000·semente + doc (igual ao r1_C)",
                   "permutacao": "semente 500000 + 1000·doc + j, igual em todas as escalas (controle pareado)",
                   "precisao": "fp32", "referencia_resumo": r.get("resumo")},
        "resumo": res, "por_posicao": pos, "gpt2_por_posicao": gpt2})
    log(f"salvo em {args.saida}")


if __name__ == "__main__":
    main()
