"""v6 (Adendo 8): cópia de avaliar_v4.py que carrega as sondas v6 (sonda_v6: E treinável; para cada k usa A_k, b_k e a
E do melhor ponto de validação daquele k, gravados no .pt) e acrescenta a comparação com a v5 (--comparar-com
dec_aval_v5.json, pareada por documento). Critério, trechos, bytes e bootstrap idênticos aos da v4/v5.
Texto original da v4:
v4 (Adendo 5): avaliação das sondas lineares por posição. Mesmo trecho, mesma contagem de bytes e mesmos conjuntos da
v3 (reusa dividir_trecho / ids_segmento / encolher_para_caber / nats_ar de avaliar_v3, sem alterá-lo).

Modelos pontuados em cada segmento (inédito 2026 'bpb' e WikiText-103 teste):
  calm_sonda            sonda v4 do CALM (estado --estado: 'melhor' = melhor ponto de validação por k; ou 'final')
  pythia_sonda          sonda v4 da Pythia (idem)
  pythia_sonda_passo0   sonda da Pythia na init (A=I, b=0, s=1), sem treino: verificação da identidade no pipeline
  pythia410m            Pythia-410m AR completa (fp32), mesmas posições
Saídas: bits por token em cada posição k=1..4 (razão de somas), bits por byte de cada posição, BPB do bloco (Σ bits das
4 posições / bytes do trecho), Δ_k = bits_k(CALM) − bits_k(Pythia) com IC 95% por bootstrap pareado por documento,
CONTROLE POSITIVO (pythia_sonda k=1 ≤ pythia410m k=1 + 0,05 bit) e o VEREDITO pelo critério do Adendo 5:
  "A" se Δ_k ≤ +0,3 em k=1..4; "B" se Δ_k ≥ +1,0 em ≥ 2 posições; senão "intermediario" (valor pontual; "fronteira"
  quando algum IC cruza o limiar que decide). Controle reprovado -> "INVALIDO".
Uso: python3 avaliar_v4.py --ineditos .../textos.jsonl --sonda-calm "$SAIDA/dec_sonda_calm_v4.pt"
       --sonda-pythia "$SAIDA/dec_sonda_pythia_v4.pt" --saida "$SAIDA/dec_aval_v4.json"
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
import sonda_v6 as S  # noqa: E402
from avaliar_v3 import dividir_trecho, encolher_para_caber, ids_segmento, nats_ar  # noqa: E402

LN2 = math.log(2)
LIM_A, LIM_B, N_B = 0.3, 1.0, 2
LIM_CONTROLE = 0.05


def registro(tok, ids, s0, n_real, nats, tab, bytes_trecho) -> dict:
    """nats: (len(ids)−4,) para ids[4:]; pontua ids[s0:n_real] (o MESMO texto em todos os modelos)."""
    pont = np.array(ids[s0:n_real])
    nats = nats[s0 - C.K:n_real - C.K]
    bits = nats / LN2
    k = np.arange(s0, n_real) % C.K       # 0 -> 1º token do bloco (k=1)
    bt = tab[pont]
    return {"bits": float(bits.sum()), "bytes": bytes_trecho, "tokens": int(len(pont)),
            "bytes_decode": len(tok.decode(pont.tolist(), clean_up_tokenization_spaces=False).encode("utf-8")),
            "bits_k": [float(bits[k == i].sum()) for i in range(C.K)], "n_k": [int((k == i).sum()) for i in range(C.K)],
            "bytes_k": [int(bt[k == i].sum()) for i in range(C.K)]}


@torch.no_grad()
def nats_sonda(base, sonda, ids, dev):
    x = torch.tensor([ids], device=dev)
    alvos = C.alvos_de(x).reshape(-1, C.K)
    with C.autocast(dev):                 # só o backbone do CALM usa (como na v2/v3); a Pythia força fp32 por dentro
        h = base.h(x).reshape(-1, base.d_h)
    return sonda.nats(h, alvos, exato=True).reshape(-1).double().cpu().numpy()


def por_doc(segs, docs, m):
    pos = {d: i for i, d in enumerate(docs)}
    a = {c: np.zeros((len(docs), C.K)) for c in ("bits_k", "n_k", "bytes_k")}
    bits, byt = np.zeros(len(docs)), np.zeros(len(docs))
    for s in segs:
        r, i = s[m], pos[s["doc"]]
        for c in a:
            a[c][i] += r[c]
        bits[i] += r["bits"]
        byt[i] += r["bytes"]
    return a, bits, byt


def agregar(segs, modelos, n_boot, semente=0) -> dict:
    docs = sorted({s["doc"] for s in segs}, key=str)
    rng = np.random.default_rng(semente)
    idx = rng.integers(0, len(docs), size=(n_boot, len(docs)))
    pc = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]  # noqa: E731
    out = {"n_docs": len(docs), "n_segmentos": len(segs), "modelos": {}}
    rs = {}
    for m in modelos:
        a, bits, byt = por_doc(segs, docs, m)
        bpt_k = a["bits_k"].sum(0) / a["n_k"].sum(0)
        bpb_k = a["bits_k"].sum(0) / np.maximum(a["bytes_k"].sum(0), 1)
        r_bpt = a["bits_k"][idx].sum(1) / a["n_k"][idx].sum(1)                 # (n_boot, K)
        r_bpb_k = a["bits_k"][idx].sum(1) / np.maximum(a["bytes_k"][idx].sum(1), 1)
        r_bpb = bits[idx].sum(1) / byt[idx].sum(1)
        rs[m] = {"bpt_k": r_bpt, "bpb_k": r_bpb_k, "bpb": r_bpb}
        out["modelos"][m] = {"bpb_bloco": float(bits.sum() / byt.sum()), "bpb_bloco_ic95": pc(r_bpb),
                             "bits_por_token_k": bpt_k.tolist(), "bits_por_token_k_ic95": [pc(r_bpt[:, k]) for k in range(C.K)],
                             "bits_por_byte_k": bpb_k.tolist(), "bytes_por_token_k": (a["bytes_k"].sum(0) / a["n_k"].sum(0)).tolist(),
                             "tokens": int(a["n_k"].sum()), "bytes": float(byt.sum()),
                             "bytes_por_token": float(byt.sum() / max(1, a["n_k"].sum()))}
    if "calm_sonda" in rs and "pythia_sonda" in rs:
        mc, mp = out["modelos"]["calm_sonda"], out["modelos"]["pythia_sonda"]
        d = [mc["bits_por_token_k"][k] - mp["bits_por_token_k"][k] for k in range(C.K)]
        d_ic = [pc(rs["calm_sonda"]["bpt_k"][:, k] - rs["pythia_sonda"]["bpt_k"][:, k]) for k in range(C.K)]
        db = [mc["bits_por_byte_k"][k] - mp["bits_por_byte_k"][k] for k in range(C.K)]
        db_ic = [pc(rs["calm_sonda"]["bpb_k"][:, k] - rs["pythia_sonda"]["bpb_k"][:, k]) for k in range(C.K)]
        # Δ em bits por token reescalado para o comprimento médio do token da Pythia em cada k (auxiliar, sem o
        # confundidor "token Llama-3 carrega mais bytes"): Δ'_k = bits_k(CALM)·(bytes/tok_P,k ÷ bytes/tok_C,k) − bits_k(P)
        dn = [mc["bits_por_byte_k"][k] * mp["bytes_por_token_k"][k] - mp["bits_por_token_k"][k] for k in range(C.K)]
        out["delta_k"] = {"bits_por_token": d, "ic95": d_ic, "bits_por_byte": db, "bits_por_byte_ic95": db_ic,
                          "auxiliar_normalizado_por_bytes_da_pythia": dn,
                          "razao_bpb_bloco": mc["bpb_bloco"] / mp["bpb_bloco"],
                          "razao_bpb_bloco_ic95": pc(rs["calm_sonda"]["bpb"] / rs["pythia_sonda"]["bpb"])}
        out["veredito_sem_controle"] = veredito(d, d_ic)
        out["veredito_auxiliar_normalizado"] = veredito(dn, None)
    if "pythia_sonda" in rs and "pythia410m" in rs:
        ps, pa = out["modelos"]["pythia_sonda"], out["modelos"]["pythia410m"]
        dif = ps["bits_por_token_k"][0] - pa["bits_por_token_k"][0]
        out["controle_positivo"] = {"pythia_sonda_k1": ps["bits_por_token_k"][0], "pythia410m_k1": pa["bits_por_token_k"][0],
                                    "diferenca": dif, "ic95": pc(rs["pythia_sonda"]["bpt_k"][:, 0] - rs["pythia410m"]["bpt_k"][:, 0]),
                                    "limite": LIM_CONTROLE, "passa": dif <= LIM_CONTROLE}
        if "pythia_sonda_passo0" in rs:
            p0 = out["modelos"]["pythia_sonda_passo0"]["bits_por_token_k"][0]
            out["identidade_passo0"] = {"bits_k1_passo0": p0, "pythia410m_k1": pa["bits_por_token_k"][0],
                                        "diferenca": p0 - pa["bits_por_token_k"][0],
                                        "ok": abs(p0 - pa["bits_por_token_k"][0]) < 1e-3}
    return out


def comparar_com(segs, ref: dict, n_boot: int, semente: int = 0) -> dict:
    """Adendo 8: ganho da E treinável = bits(v5) − bits(v6), por braço e k, e a diferença de ganhos CALM − Pythia
    (= −(Δ_k(v6) − Δ_k(v5))), com IC 95% por bootstrap pareado por documento. Os segmentos da v5 são casados com os da
    v6 pela ordem, conferindo doc e bytes do trecho (mesmo código de trechos; divergência -> conjunto pulado)."""
    out = {}
    for conj, ss in segs.items():
        rs = (ref.get("por_segmento") or {}).get(conj)
        if not rs or len(rs) != len(ss) or any(str(a["doc"]) != str(b["doc"]) or a["bytes_trecho"] != b["bytes_trecho"]
                                               for a, b in zip(ss, rs)):
            out[conj] = {"erro": "segmentos da referência não casam (doc/bytes)"}
            continue
        if not all(m in ss[0] for m in ("calm_sonda", "pythia_sonda")) or not all(m in rs[0] for m in ("calm_sonda", "pythia_sonda")):
            out[conj] = {"erro": "faltam calm_sonda/pythia_sonda"}
            continue
        docs = sorted({s["doc"] for s in ss}, key=str)
        rng = np.random.default_rng(semente)
        idx = rng.integers(0, len(docs), size=(n_boot, len(docs)))
        pc = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]  # noqa: E731
        bpt, rbt = {}, {}
        for nome, fonte in (("v6", ss), ("v5", rs)):
            for m in ("calm_sonda", "pythia_sonda"):
                a, _, _ = por_doc(fonte, docs, m)
                bpt[(nome, m)] = a["bits_k"].sum(0) / a["n_k"].sum(0)
                rbt[(nome, m)] = a["bits_k"][idx].sum(1) / a["n_k"][idx].sum(1)
        g = {m: (bpt[("v5", m)] - bpt[("v6", m)]).tolist() for m in ("calm_sonda", "pythia_sonda")}
        gr = {m: rbt[("v5", m)] - rbt[("v6", m)] for m in ("calm_sonda", "pythia_sonda")}
        dif = (np.array(g["calm_sonda"]) - np.array(g["pythia_sonda"])).tolist()
        dif_r = gr["calm_sonda"] - gr["pythia_sonda"]
        d5 = (bpt[("v5", "calm_sonda")] - bpt[("v5", "pythia_sonda")]).tolist()
        d6 = (bpt[("v6", "calm_sonda")] - bpt[("v6", "pythia_sonda")]).tolist()
        out[conj] = {"bits_v5": {m: bpt[("v5", m)].tolist() for m in ("calm_sonda", "pythia_sonda")},
                     "bits_v6": {m: bpt[("v6", m)].tolist() for m in ("calm_sonda", "pythia_sonda")},
                     "ganho_E_treinavel_bits": g, "ganho_ic95": {m: [pc(gr[m][:, k]) for k in range(C.K)] for m in gr},
                     "delta_v5": d5, "delta_v6": d6, "variacao_delta_v6_menos_v5": [d6[k] - d5[k] for k in range(C.K)],
                     "dif_ganhos_calm_menos_pythia": dif, "dif_ganhos_ic95": [pc(dif_r[:, k]) for k in range(C.K)]}
        lo, hi = out[conj]["dif_ganhos_ic95"][0]
        out[conj]["resumo"] = {"delta_v5": d5, "delta_v6": d6, "ganho_calm_k": g["calm_sonda"], "ganho_pythia_k": g["pythia_sonda"],
                               "ganho_calm_k1_excede_pythia": dif[0] > 0, "ic95_dif_k1": [lo, hi],
                               "ganho_calm_k1_excede_pythia_ic_exclui_0": lo > 0}
    return out


def veredito(d, d_ic) -> dict:
    a = all(x <= LIM_A for x in d)
    nb = sum(x >= LIM_B for x in d)
    v = "A" if a else ("B" if nb >= N_B else "intermediario")
    fr = None
    if d_ic is not None:
        cruza_a = any(lo <= LIM_A <= hi for lo, hi in d_ic)
        cruza_b = sum(lo <= LIM_B <= hi for lo, hi in d_ic) > 0
        fr = (v == "A" and cruza_a) or (v == "B" and cruza_b) or (v == "intermediario" and (cruza_a or cruza_b))
    return {"veredito": v, "fronteira": fr, "n_posicoes_ge_1": nb, "todas_le_0_3": a,
            "regra": "A: Δ_k ≤ +0,3 em k=1..4; B: Δ_k ≥ +1,0 em ≥2 posições; senão intermediário (valor pontual)"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ineditos", required=True)
    ap.add_argument("--manifesto", default=None)
    ap.add_argument("--sonda-calm", default=None)
    ap.add_argument("--sonda-pythia", default=None)
    ap.add_argument("--estado", choices=["melhor", "final"], default="melhor")
    ap.add_argument("--saida", required=True)
    ap.add_argument("--n-bootstrap", type=int, default=5000)
    ap.add_argument("--max-bytes", type=int, default=6000)
    ap.add_argument("--comparar-com", default=None, help="dec_aval_v5.json: ganhos v5→v6 por braço e k, pareados por doc")
    ap.add_argument("--rapido", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    dev = C.dispositivo()
    ined = C.carregar_ineditos(args.ineditos, args.manifesto, *((4, 1) if args.rapido else (64, 16)))
    conj = {"ineditos_2026": [(d["id"], C.truncar_bytes(d["texto"], args.max_bytes, "paragrafo")) for d in ined["bpb"]],
            "wikitext103_teste": C.segmentos_wikitext(C.wikitext_teste(), args.max_bytes)}
    if args.rapido:
        conj = {k: v[:3] for k, v in conj.items()}
        args.n_bootstrap = 200
    toks = [C.carregar_tokenizer_base("calm"), C.carregar_tokenizer_base("pythia")]
    conj = {k: list(zip([d for d, _ in v], encolher_para_caber([t for _, t in v], toks))) for k, v in conj.items()}
    segs = {k: [{"doc": d, "bytes_trecho": len(dividir_trecho(t)[1].encode("utf-8"))} for d, t in v] for k, v in conj.items()}
    modelos, extra = [], {}

    def pontuar(nome, tok, inicio, fn):
        tab = C.tabela_bytes(tok)
        for k, v in conj.items():
            for s, (_, texto) in zip(segs[k], v):
                ids, s0, n_real = ids_segmento(tok, texto, inicio)
                s[nome] = registro(tok, ids, s0, n_real, fn(ids), tab, s["bytes_trecho"])
        modelos.append(nome)
        C.log(f"[{time.time() - t0:.0f}s] {nome} pontuado")

    if args.sonda_calm:
        base = C.BaseCALM(dev)
        base.descartar_cabeca()
        sc, dc = S.carregar_pequeno(args.sonda_calm, dev, base, args.estado)
        extra["sonda_calm"] = {"config": dc["config"], "estado": args.estado,
                               "passo_por_k": (dc.get("melhor") or {}).get("passo_por_k")}
        pontuar("calm_sonda", base.tok, C.BOS_LLAMA, lambda ids: nats_sonda(base, sc, ids, dev))
        del base, sc
        gc.collect()
        if dev == "cuda":
            torch.cuda.empty_cache()
    base = C.BasePythia(dev)
    if args.sonda_pythia:
        sp, dp = S.carregar_pequeno(args.sonda_pythia, dev, base, args.estado)
        extra["sonda_pythia"] = {"config": dp["config"], "estado": args.estado,
                                 "passo_por_k": (dp.get("melhor") or {}).get("passo_por_k")}
        pontuar("pythia_sonda", base.tok, C.EOT_NEOX, lambda ids: nats_sonda(base, sp, ids, dev))
    s0p, _ = S.carregar_pequeno(None, dev, base, "identidade")
    pontuar("pythia_sonda_passo0", base.tok, C.EOT_NEOX, lambda ids: nats_sonda(base, s0p, ids, dev))
    pontuar("pythia410m", base.tok, C.EOT_NEOX, lambda ids: nats_ar(base.modelo, ids, dev))
    del base
    gc.collect()

    res = {k: agregar(segs[k], modelos, args.n_bootstrap) for k in conj}
    fonte_de = {d["id"]: d["fonte"] for d in ined["bpb"]}
    ss = [s for s in segs["ineditos_2026"] if fonte_de.get(s["doc"]) != "wikipedia_2026"]
    if ss:
        res["ineditos_2026"]["sensibilidade_sem_wikipedia_2026"] = agregar(ss, modelos, args.n_bootstrap)
    principal = res["ineditos_2026"]
    decisao = None
    if "veredito_sem_controle" in principal and "controle_positivo" in principal:
        ok = principal["controle_positivo"]["passa"]
        decisao = {"conjunto": "ineditos_2026", "controle_positivo_passa": ok,
                   "veredito": principal["veredito_sem_controle"]["veredito"] if ok else "INVALIDO",
                   "fronteira": principal["veredito_sem_controle"]["fronteira"],
                   "delta_k": principal["delta_k"]["bits_por_token"], "delta_k_ic95": principal["delta_k"]["ic95"],
                   "veredito_wikitext": res["wikitext103_teste"].get("veredito_sem_controle", {}).get("veredito"),
                   "veredito_sem_wikipedia_2026": (principal.get("sensibilidade_sem_wikipedia_2026") or {})
                   .get("veredito_sem_controle", {}).get("veredito")}
        # (revisor v4) rótulos derivados do Adendo 5, explícitos no campo decisao
        v = decisao["veredito"]
        sens = [decisao["veredito_wikitext"], decisao["veredito_sem_wikipedia_2026"]]
        decisao["fragil"] = (v != "INVALIDO") and any(x is not None and x != v for x in sens)
        aux = principal["veredito_auxiliar_normalizado"]["veredito"]
        decisao["veredito_auxiliar_normalizado"] = aux
        decisao["auxiliar_diverge"] = (v != "INVALIDO") and aux != v
        conv = {}
        for nome, pt in (("calm", args.sonda_calm), ("pythia", args.sonda_pythia)):
            js = Path(pt).with_suffix(".json") if pt else None
            if js is not None and js.exists():
                conv[nome] = json.loads(js.read_text()).get("guarda_convergencia")
        decisao["guarda_convergencia"] = conv
        qc = ((conv.get("calm") or {}).get("queda_bits_ultimos_30pct_por_k"))
        decisao["calm_subtreino_possivel"] = None if qc is None else any(q > 0.10 for q in qc)
        decisao["ressalva_limite_superior"] = bool(decisao["calm_subtreino_possivel"]) and v in ("B", "intermediario")
        qp = ((conv.get("pythia") or {}).get("queda_bits_ultimos_30pct_por_k"))
        decisao["pythia_subtreino_possivel_k2a4"] = None if qp is None else any(q > 0.10 for q in qp[1:])
        decisao["ressalva_pythia_subtreino"] = bool(decisao["pythia_subtreino_possivel_k2a4"]) and v in ("A", "intermediario")
    comp = None
    if args.comparar_com and Path(args.comparar_com).exists():
        comp = comparar_com(segs, json.loads(Path(args.comparar_com).read_text()), args.n_bootstrap)
        if decisao is not None:
            decisao["comparacao_v5"] = (comp.get("ineditos_2026") or {}).get("resumo")
    saida = {"versao": "v6_sonda_linear_E_treinavel",
             "meta": C.metadados("dec_aval_v6 (Adendo 8): sondas lineares por posição k=1..4 com E treinável, CALM-M × Pythia-410m"),
             "comparacao_v5": comp,
             "config": {**vars(args), "dispositivo": dev}, "conferencia_ineditos": ined["conferencia"],
             "guarda_4_datas_ok": ined["conferencia"]["datas_ok"], "decisao": decisao, "por_conjunto": res, **extra,
             "guarda_mesmo_trecho": {k: {"segmentos": len(segs[k]), "divergencias_decode": sum(
                 1 for x in segs[k] for m in modelos if x[m]["bytes_decode"] != x["bytes_trecho"])} for k in segs},
             "por_segmento": segs, "segundos": time.time() - t0}
    C.salvar_json(args.saida, saida)
    C.log(f"ok em {time.time() - t0:.0f}s: decisão {json.dumps(decisao, ensure_ascii=False)}")
    for k in res:
        C.log(k, {m: [round(x, 3) for x in v["bits_por_token_k"]] for m, v in res[k]["modelos"].items()})


if __name__ == "__main__":
    main()
