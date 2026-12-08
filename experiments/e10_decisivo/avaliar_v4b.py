"""v4b (Adendo 6): avaliação das sondas por CAMADA e das LINHAS DE BASE de embeddings, nos MESMOS trechos/bytes da
v3/v4 (inédito 2026 'bpb' e WikiText-103 teste; reusa avaliar_v3 e avaliar_v4 sem alterá-los).

Modelos ("{base}_{fonte}"):
  calm_c4, calm_c8, calm_c12 / pythia_c6, pythia_c12, pythia_c18   sondas v4b (melhor ponto de validação por k)
  calm_emb4, calm_emb8 / pythia_emb4, pythia_emb8                   linha de base: média dos embeddings de entrada
  calm_c16 / pythia_c24 (= calm_sonda / pythia_sonda da v4) e pythia410m: LIDOS de dec_aval_v4.json (por_segmento),
      com conferência segmento a segmento (doc e bytes); se o JSON não existir e houver o .pt da v4, pontua aqui.
MELHOR CAMADA por modelo e por k: a de menor bits de validação no Pile (melhor_por_fonte dos JSONs v4b +
melhor_por_k de dec_sonda_{base}_v4.json), NUNCA escolhida no teste.
Critério (Adendo 6 = critério do Adendo 5 com a melhor camada): Δ_k = bits_k(CALM, melhor) − bits_k(Pythia, melhor);
"A" se Δ_k ≤ +0,3 em k=1..4; "B" se Δ_k ≥ +1,0 em ≥ 2 posições; senão "intermediario" (pontual; "fronteira" se algum
IC cruza o limiar que decide). Controle positivo = o da v4 (pythia_c24 k=1 ≤ pythia410m k=1 + 0,05), senão INVALIDO.
Ganho sobre a linha de base (usable information, conditional probing): bits_k(base_emb) − bits_k(h), com IC pareado.
Uso: python3 avaliar_v4b.py --ineditos .../textos.jsonl --dir "$SAIDA" --saida "$SAIDA/dec_aval_v4b.json"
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
from avaliar_v3 import dividir_trecho, encolher_para_caber, ids_segmento, nats_ar  # noqa: E402
from avaliar_v4 import LIM_A, LIM_B, LIM_CONTROLE, por_doc, registro, veredito  # noqa: E402

LN2 = math.log(2)
BASES = ("calm", "pythia")
INICIO = {"calm": C.BOS_LLAMA, "pythia": C.EOT_NEOX}


def ler_json(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def bits_val(dirs: Path, base: str, v4_json: str | None) -> tuple[dict, dict]:
    """{fonte: [bits val por k]} (melhor ponto) e origem, para as camadas (v4b + última camada da v4)."""
    val, origem = {}, {}
    d = ler_json(dirs / f"dec_camadas_{base}_v4b.json")
    if d and d.get("completo"):
        for f, ms in d["melhor_por_fonte"].items():
            val[f] = [m["bits"] for m in ms]
            origem[f] = d.get("saida_pt", "v4b")
    d4 = ler_json(v4_json) if v4_json else None
    if d4 and d4.get("completo") and d4.get("melhor_por_k"):
        f = SB.nome_fonte_camada(SB.N_CAMADAS[base])
        val[f] = [m["bits"] for m in d4["melhor_por_k"]]
        origem[f] = Path(v4_json).name
    return val, origem


def agregar(segs, modelos, n_boot, escolha: dict, semente=0) -> dict:
    docs = sorted({s["doc"] for s in segs}, key=str)
    rng = np.random.default_rng(semente)
    idx = rng.integers(0, len(docs), size=(n_boot, len(docs)))
    pc = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]  # noqa: E731
    out = {"n_docs": len(docs), "n_segmentos": len(segs), "modelos": {}}
    rs = {}
    for m in modelos:
        a, bits, byt = por_doc(segs, docs, m)
        r_bpt = a["bits_k"][idx].sum(1) / a["n_k"][idx].sum(1)
        r_bpb_k = a["bits_k"][idx].sum(1) / np.maximum(a["bytes_k"][idx].sum(1), 1)
        rs[m] = {"bpt_k": r_bpt, "bpb_k": r_bpb_k}
        out["modelos"][m] = {"bits_por_token_k": (a["bits_k"].sum(0) / a["n_k"].sum(0)).tolist(),
                             "bits_por_token_k_ic95": [pc(r_bpt[:, k]) for k in range(C.K)],
                             "bits_por_byte_k": (a["bits_k"].sum(0) / np.maximum(a["bytes_k"].sum(0), 1)).tolist(),
                             "bytes_por_token_k": (a["bytes_k"].sum(0) / a["n_k"].sum(0)).tolist(),
                             "bpb_bloco": float(bits.sum() / byt.sum())}
    M = out["modelos"]

    def dif(m1, m2, k):        # bits_k(m1) − bits_k(m2), IC pareado por documento
        return M[m1]["bits_por_token_k"][k] - M[m2]["bits_por_token_k"][k], pc(rs[m1]["bpt_k"][:, k] - rs[m2]["bpt_k"][:, k])

    # tabela por camada (bits por k) de cada base, na ordem de profundidade
    out["por_camada"] = {}
    for b in BASES:
        cams = sorted((m for m in modelos if m.startswith(f"{b}_c")), key=lambda m: int(m.split("_c")[1]))
        out["por_camada"][b] = {m.split("_", 1)[1]: M[m]["bits_por_token_k"] for m in cams}
    tem = all(escolha.get(b) for b in BASES)
    if tem:
        mc = [f"calm_{escolha['calm'][k]}" for k in range(C.K)]
        mp = [f"pythia_{escolha['pythia'][k]}" for k in range(C.K)]
        tem = all(m in M for m in mc + mp)
    if tem:
        d, d_ic = zip(*(dif(mc[k], mp[k], k) for k in range(C.K)))
        d, d_ic = list(d), list(d_ic)
        db = [M[mc[k]]["bits_por_byte_k"][k] - M[mp[k]]["bits_por_byte_k"][k] for k in range(C.K)]
        dn = [M[mc[k]]["bits_por_byte_k"][k] * M[mp[k]]["bytes_por_token_k"][k] - M[mp[k]]["bits_por_token_k"][k]
              for k in range(C.K)]
        out["melhor_camada"] = {"criterio": "menor bits de validação no Pile por (modelo, k); escolhida ANTES do teste",
                                "calm": escolha["calm"], "pythia": escolha["pythia"],
                                "bits_calm_k": [M[mc[k]]["bits_por_token_k"][k] for k in range(C.K)],
                                "bits_pythia_k": [M[mp[k]]["bits_por_token_k"][k] for k in range(C.K)]}
        out["delta_k_melhor"] = {"bits_por_token": d, "ic95": d_ic, "bits_por_byte": db,
                                 "auxiliar_normalizado_por_bytes_da_pythia": dn}
        out["veredito_sem_controle"] = veredito(d, d_ic)
        out["veredito_auxiliar_normalizado"] = veredito(dn, None)
    # referência: última camada (= v4) e "oráculo" (melhor camada escolhida NO PRÓPRIO conjunto; só descritivo)
    ult = {b: f"{b}_c{SB.N_CAMADAS[b]}" for b in BASES}
    if all(m in M for m in ult.values()):
        d = [dif(ult["calm"], ult["pythia"], k)[0] for k in range(C.K)]
        out["delta_k_ultima_camada_v4"] = {"bits_por_token": d, "veredito": veredito(d, None)["veredito"]}
    orac = {}
    for b in BASES:
        cams = [m for m in modelos if m.startswith(f"{b}_c")]
        if cams:
            orac[b] = [min(cams, key=lambda m: M[m]["bits_por_token_k"][k]) for k in range(C.K)]
    if len(orac) == 2:
        d = [dif(orac["calm"][k], orac["pythia"][k], k)[0] for k in range(C.K)]
        out["oraculo_teste_so_descritivo"] = {"calm": orac["calm"], "pythia": orac["pythia"], "bits_por_token": d,
                                              "veredito": veredito(d, None)["veredito"]}
    # ganho sobre a linha de base (usable information): bits_k(emb) − bits_k(h)
    ganho = {}
    for b in BASES:
        for lb in (m for m in modelos if m.startswith(f"{b}_emb")):
            g = {}
            for m in (x for x in modelos if x.startswith(f"{b}_c")):
                v = [dif(lb, m, k) for k in range(C.K)]
                g[m.split("_", 1)[1]] = {"ganho_bits_k": [x[0] for x in v], "ic95": [x[1] for x in v]}
            if tem:
                mm = [f"{b}_{escolha[b][k]}" for k in range(C.K)]
                v = [dif(lb, mm[k], k) for k in range(C.K)]
                g["melhor"] = {"camadas": [x.split("_", 1)[1] for x in mm], "ganho_bits_k": [x[0] for x in v],
                               "ic95": [x[1] for x in v]}
            ganho.setdefault(b, {})[lb.split("_", 1)[1]] = g
    out["ganho_sobre_linha_de_base"] = ganho
    if tem:
        dg = {}
        for lb in ("emb4", "emb8"):
            if f"calm_{lb}" in M and f"pythia_{lb}" in M:
                v = []
                for k in range(C.K):
                    gc_ = rs[f"calm_{lb}"]["bpt_k"][:, k] - rs[mc[k]]["bpt_k"][:, k]
                    gp_ = rs[f"pythia_{lb}"]["bpt_k"][:, k] - rs[mp[k]]["bpt_k"][:, k]
                    pt = ganho["calm"][lb]["melhor"]["ganho_bits_k"][k] - ganho["pythia"][lb]["melhor"]["ganho_bits_k"][k]
                    v.append((pt, pc(gc_ - gp_)))
                dg[lb] = {"ganho_calm_menos_ganho_pythia_k": [x[0] for x in v], "ic95": [x[1] for x in v]}
        out["diferenca_de_ganhos_melhor_camada"] = dg
    if "pythia_c24" in M and "pythia410m" in M:
        dd, ic = dif("pythia_c24", "pythia410m", 0)
        out["controle_positivo"] = {"pythia_c24_k1": M["pythia_c24"]["bits_por_token_k"][0],
                                    "pythia410m_k1": M["pythia410m"]["bits_por_token_k"][0], "diferenca": dd, "ic95": ic,
                                    "limite": LIM_CONTROLE, "passa": dd <= LIM_CONTROLE}
        if tem:
            dm, icm = dif(mp[0], "pythia410m", 0)
            out["controle_positivo_melhor_camada_k1"] = {"camada": escolha["pythia"][0], "diferenca": dm, "ic95": icm,
                                                         "passa": dm <= LIM_CONTROLE}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ineditos", required=True)
    ap.add_argument("--manifesto", default=None)
    ap.add_argument("--dir", required=True, help="pasta com dec_camadas_*_v4b, dec_base_emb_*_v4b e as saídas da v4")
    ap.add_argument("--aval-v4", default=None, help="padrão: {dir}/dec_aval_v4.json")
    ap.add_argument("--saida", required=True)
    ap.add_argument("--n-bootstrap", type=int, default=5000)
    ap.add_argument("--max-bytes", type=int, default=6000)
    ap.add_argument("--rapido", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    dev = C.dispositivo()
    dd = Path(args.dir)
    aval_v4 = Path(args.aval_v4) if args.aval_v4 else dd / "dec_aval_v4.json"
    # --- mesmos conjuntos/trechos de avaliar_v4 (código idêntico)
    ined = C.carregar_ineditos(args.ineditos, args.manifesto, *((4, 1) if args.rapido else (64, 16)))
    conj = {"ineditos_2026": [(d["id"], C.truncar_bytes(d["texto"], args.max_bytes, "paragrafo")) for d in ined["bpb"]],
            "wikitext103_teste": C.segmentos_wikitext(C.wikitext_teste(), args.max_bytes)}
    if args.rapido:
        conj = {k: v[:3] for k, v in conj.items()}
        args.n_bootstrap = 200
    toks = [C.carregar_tokenizer_base("calm"), C.carregar_tokenizer_base("pythia")]
    conj = {k: list(zip([d for d, _ in v], encolher_para_caber([t for _, t in v], toks))) for k, v in conj.items()}
    segs = {k: [{"doc": d, "bytes_trecho": len(dividir_trecho(t)[1].encode("utf-8"))} for d, t in v] for k, v in conj.items()}
    modelos, extra, fontes_info = [], {"origem": {}}, {}

    # --- última camada e Pythia completa: da v4 (dec_aval_v4.json), conferindo trecho a trecho
    d4 = ler_json(aval_v4)
    v4_importado = False
    if d4 is not None:
        ps = d4["por_segmento"]
        ok = all(len(ps.get(k, [])) == len(segs[k]) and all(str(a["doc"]) == str(b["doc"]) and a["bytes_trecho"] == b["bytes_trecho"]
                                                            for a, b in zip(ps[k], segs[k])) for k in segs)
        extra["v4_trechos_conferem"] = ok
        if not ok:
            raise SystemExit(f"{aval_v4}: segmentos não batem com os da v4b (doc/bytes) — não misturar")
        mapa = {"calm_sonda": "calm_c16", "pythia_sonda": "pythia_c24", "pythia410m": "pythia410m"}
        for k in segs:
            for a, b in zip(ps[k], segs[k]):
                for m4, mb in mapa.items():
                    if m4 in a:
                        b[mb] = a[m4]
        modelos += [mb for m4, mb in mapa.items() if m4 in ps["ineditos_2026"][0]]
        extra["origem"].update({mb: f"{aval_v4.name}:{m4}" for m4, mb in mapa.items() if m4 in ps["ineditos_2026"][0]})
        extra["decisao_v4"] = d4.get("decisao")
        v4_importado = True
    C.log(f"v4 importada: {v4_importado} ({aval_v4})")

    def pontuar(nomes, tok, inicio, fn):
        tab = C.tabela_bytes(tok)
        for k, v in conj.items():
            for s, (_, texto) in zip(segs[k], v):
                ids, s0, n_real = ids_segmento(tok, texto, inicio)
                out = fn(ids)
                for nome in nomes:
                    s[nome] = registro(tok, ids, s0, n_real, out[nome], tab, s["bytes_trecho"])
        modelos.extend(nomes)
        C.log(f"[{time.time() - t0:.0f}s] pontuados {nomes}")

    for b in BASES:
        sondas, info = {}, {}
        for pref in ("dec_camadas", "dec_base_emb"):
            js = ler_json(dd / f"{pref}_{b}_v4b.json")
            pt = dd / f"{pref}_{b}_v4b.pt"
            if js and js.get("completo") and pt.exists():
                info[pref] = {"fontes": js["fontes"], "guarda_convergencia": js.get("guarda_convergencia"),
                              "paridade_ultima_camada": js.get("paridade_ultima_camada"),
                              "backbone_inalterado": js.get("backbone_inalterado"),
                              "norma_antes_da_sonda": js.get("norma_antes_da_sonda")}
                pendente = pt
            else:
                C.log(f"AVISO: {pref}_{b}_v4b ausente ou incompleto; fica de fora")
                pendente = None
            info[f"_{pref}_pt"] = pendente
        ult_v4 = f"{b}_c{SB.N_CAMADAS[b]}"
        pt_v4 = dd / f"dec_sonda_{b}_v4.pt"
        precisa_v4 = (ult_v4 not in modelos) and pt_v4.exists()
        if not any(info.get(f"_{p}_pt") for p in ("dec_camadas", "dec_base_emb")) and not precisa_v4:
            continue
        base = C.carregar_base(b, dev)
        base.descartar_cabeca()
        for p in ("dec_camadas", "dec_base_emb"):
            if info.get(f"_{p}_pt"):
                s_, _ = SB.carregar_pequeno(info[f"_{p}_pt"], dev, base)
                sondas.update(s_)
        sonda_ult = None
        if precisa_v4:          # sem dec_aval_v4.json: pontua a sonda v4 (melhor ponto) aqui, mesmo caminho da v4
            sonda_ult, _ = S4.carregar_pequeno(pt_v4, dev, base, "melhor")
            extra["origem"][ult_v4] = f"{pt_v4.name} (pontuado no dec_aval_v4b)"
        fontes = list(sondas)
        nomes = [f"{b}_{f}" for f in fontes] + ([ult_v4] if sonda_ult is not None else [])

        def fn(ids, base=base, sondas=sondas, fontes=fontes, sonda_ult=sonda_ult, ult_v4=ult_v4, b=b):
            x = torch.tensor([ids], device=dev)
            al = C.alvos_de(x).reshape(-1, C.K)
            fs = SB.feats(base, x, fontes)
            o = {f"{b}_{f}": sondas[f].nats(fs[f], al, exato=True).reshape(-1).double().cpu().numpy() for f in fontes}
            if sonda_ult is not None:
                with C.autocast(dev):
                    h = base.h(x).reshape(-1, base.d_h)
                o[ult_v4] = sonda_ult.nats(h, al, exato=True).reshape(-1).double().cpu().numpy()
            return o

        pontuar(nomes, base.tok, INICIO[b], fn)
        if b == "pythia" and "pythia410m" not in modelos:
            pontuar(["pythia410m"], base.tok, INICIO[b], lambda ids: {"pythia410m": nats_ar(base.modelo, ids, dev)})
        fontes_info[b] = {k: v for k, v in info.items() if not k.startswith("_")}
        del base, sondas, sonda_ult
        gc.collect()
        if dev == "cuda":
            torch.cuda.empty_cache()

    # --- escolha da melhor camada (validação do Pile)
    escolha, val_info = {}, {}
    for b in BASES:
        val, origem = bits_val(dd, b, str(dd / f"dec_sonda_{b}_v4.json"))
        val = {f: v for f, v in val.items() if f"{b}_{f}" in modelos}
        val_info[b] = {"bits_val_melhor_por_fonte": val, "origem": origem}
        if val:
            escolha[b] = [min(val, key=lambda f: val[f][k]) for k in range(C.K)]
    C.log(f"melhor camada (validação): {escolha}")

    res = {k: agregar(segs[k], modelos, args.n_bootstrap, escolha) for k in conj}
    fonte_de = {d["id"]: d["fonte"] for d in ined["bpb"]}
    ss = [s for s in segs["ineditos_2026"] if fonte_de.get(s["doc"]) != "wikipedia_2026"]
    if ss:
        res["ineditos_2026"]["sensibilidade_sem_wikipedia_2026"] = agregar(ss, modelos, args.n_bootstrap, escolha)
    pr = res["ineditos_2026"]
    decisao = None
    if "veredito_sem_controle" in pr:
        cp = pr.get("controle_positivo")
        ok = bool(cp and cp["passa"])
        v = pr["veredito_sem_controle"]["veredito"] if ok else "INVALIDO"
        decisao = {"conjunto": "ineditos_2026", "criterio": "Adendo 6: veredito do Adendo 5 com a melhor camada (validação)",
                   "controle_positivo_passa": ok, "veredito": v, "fronteira": pr["veredito_sem_controle"]["fronteira"],
                   "melhor_camada": pr["melhor_camada"], "delta_k": pr["delta_k_melhor"]["bits_por_token"],
                   "delta_k_ic95": pr["delta_k_melhor"]["ic95"],
                   "veredito_v4_ultima_camada": (pr.get("delta_k_ultima_camada_v4") or {}).get("veredito"),
                   "veredito_wikitext": res["wikitext103_teste"].get("veredito_sem_controle", {}).get("veredito"),
                   "veredito_sem_wikipedia_2026": (pr.get("sensibilidade_sem_wikipedia_2026") or {})
                   .get("veredito_sem_controle", {}).get("veredito"),
                   "veredito_auxiliar_normalizado": pr["veredito_auxiliar_normalizado"]["veredito"]}
        decisao["fragil"] = v != "INVALIDO" and any(x is not None and x != v for x in
                                                    (decisao["veredito_wikitext"], decisao["veredito_sem_wikipedia_2026"]))
        decisao["auxiliar_diverge"] = v != "INVALIDO" and decisao["veredito_auxiliar_normalizado"] != v
        decisao["muda_em_relacao_a_v4"] = decisao["veredito_v4_ultima_camada"] is not None and decisao["veredito_v4_ultima_camada"] != v
        # guarda de convergência (Adendo 5) aplicada às camadas escolhidas
        conv = {}
        for b in BASES:
            g = ((fontes_info.get(b) or {}).get("dec_camadas") or {}).get("guarda_convergencia") or {}
            g4 = (ler_json(dd / f"dec_sonda_{b}_v4.json") or {}).get("guarda_convergencia")
            if g4:
                g = {**g, f"c{SB.N_CAMADAS[b]}": g4}
            conv[b] = [((g.get(escolha[b][k]) or {}).get("queda_bits_ultimos_30pct_por_k") or [None] * C.K)[k] for k in range(C.K)]
        decisao["queda_ultimos_30pct_camada_escolhida"] = conv
        qc = [q for q in conv["calm"] if q is not None]
        qp = [q for q in conv["pythia"][1:] if q is not None]
        decisao["ressalva_limite_superior"] = any(q > 0.10 for q in qc) and v in ("B", "intermediario")
        decisao["ressalva_pythia_subtreino"] = any(q > 0.10 for q in qp) and v in ("A", "intermediario")
        decisao["ganho_sobre_linha_de_base_melhor_camada"] = {
            b: {lb: (pr["ganho_sobre_linha_de_base"].get(b, {}).get(lb, {}).get("melhor") or {}).get("ganho_bits_k")
                for lb in ("emb4", "emb8")} for b in BASES}
    saida = {"versao": "v4b",
             "meta": C.metadados("dec_aval_v4b (Adendo 6): sondas por camada + linha de base de embeddings, CALM-M × Pythia-410m"),
             "config": {**vars(args), "dispositivo": dev, "camadas": SB.CAMADAS, "n_camadas": SB.N_CAMADAS,
                        "norma_antes_da_sonda": SB.NORMA, "janelas_linha_de_base": SB.JANELAS},
             "conferencia_ineditos": ined["conferencia"], "guarda_4_datas_ok": ined["conferencia"]["datas_ok"],
             "decisao": decisao, "escolha_melhor_camada": escolha, "validacao": val_info, "fontes_info": fontes_info,
             "modelos": modelos, "por_conjunto": res, **extra,
             "guarda_mesmo_trecho": {k: {"segmentos": len(segs[k]), "divergencias_decode": sum(
                 1 for x in segs[k] for m in modelos if x[m]["bytes_decode"] != x["bytes_trecho"])} for k in segs},
             "por_segmento": segs, "segundos": time.time() - t0}
    C.salvar_json(args.saida, saida)
    C.log(f"ok em {time.time() - t0:.0f}s: decisão {json.dumps(decisao, ensure_ascii=False)}")
    for k in res:
        C.log(k, {m: [round(x, 3) for x in v["bits_por_token_k"]] for m, v in res[k]["modelos"].items()})


if __name__ == "__main__":
    main()
