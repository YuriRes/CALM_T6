"""C-quimeras-pmi (rodada 1, N1): dependência entre as 4 posições do bloco nas amostras da cabeça do CALM.

Teacher forcing no WikiText-103 (teste): 5 posições por documento (amostrador compartilhado com
F-dispersao-vs-margem), N = 2000 amostras da cabeça oficial por posição (ruído fixo por semente), decodificadas
por argmax. Por posição: correlação total (Miller-Madow) das amostras, do controle permutado (colunas
permutadas entre amostras) e com N = 500; PMI do bloco verdadeiro. Referência de texto real em
referencia.json (gerada no Linux por referencia_4gramas.py). Ver PLANO.md (inclusive os adendos).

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
from medidas import correlacao_total, permutar_colunas, pmi_bloco  # noqa: E402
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


def bootstrap(valores_por_doc: dict, estat, n=10000, semente=0):
    """valores_por_doc: {doc: array de linhas}; estat(array concatenado) -> escalar. IC95% reamostrando documentos."""
    docs = list(valores_por_doc)
    rng = np.random.default_rng(semente)
    est = []
    for _ in range(n):
        esc = rng.choice(len(docs), len(docs), replace=True)
        est.append(estat(np.concatenate([valores_por_doc[docs[i]] for i in esc])))
    return [float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", default="m")
    ap.add_argument("--saida", required=True)
    ap.add_argument("--rapido", action="store_true", help="teste: 2 documentos, 2 posições, N = 200, 1 semente")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--n-pequeno", type=int, default=500)
    ap.add_argument("--por-doc", type=int, default=5)
    ap.add_argument("--sementes", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--pedaco-dec", type=int, default=1000)
    ap.add_argument("--referencia", default=str(AQUI / "referencia.json"))
    args = ap.parse_args()
    if args.rapido:
        args.n, args.n_pequeno, args.por_doc, args.sementes, args.pedaco_dec = 200, 50, 2, [0], 100
    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = carregar_tokenizer(args.modelo)
    modelo = carregar_calm(args.modelo, device=dev)
    cab, ae = modelo.generative_head, modelo.ae_model
    itens = posicoes_wikitext(tok, por_doc=args.por_doc)
    if args.rapido:
        itens = itens[:2]
    t_carga = time.time() - t0

    ref = {}
    if Path(args.referencia).exists():
        r = json.loads(Path(args.referencia).read_text())
        ref = {(l["doc"], l["j"]): l for l in r["por_posicao"]}
        ref_resumo = r["resumo"]
    else:
        ref_resumo = None
        print("AVISO: referencia.json ausente", flush=True)

    linhas = []
    for item in itens:
        ids = torch.tensor([item["ids"]], device=dev)
        h = estados_ocultos(modelo, ids)[0]                                   # (nb-1, H)
        js = item["posicoes"]
        hsel = h[[j - 1 for j in js]]
        ys = np.asarray(item["ids"]).reshape(-1, 4)[js]
        for s in args.sementes:
            g = torch.Generator(device=dev).manual_seed(1000 * s + item["doc"])
            ruido = torch.rand((len(js), args.n, cab.noise_size), generator=g, device=dev) - 0.5
            z = amostrar_cabeca(cab, hsel, ruido)
            blocos = decodificar_argmax(ae, z.reshape(-1, z.shape[-1]), args.pedaco_dec)
            blocos = blocos.reshape(len(js), args.n, 4).cpu().numpy()
            rng = np.random.default_rng(10 * s + item["doc"])
            for i, j in enumerate(js):
                b, y = blocos[i], ys[i]
                tc = correlacao_total(b)
                tcp = correlacao_total(permutar_colunas(b, rng))
                bp = b[: args.n_pequeno]
                tc5 = correlacao_total(bp)
                tc5p = correlacao_total(permutar_colunas(bp, rng))
                _, cont = np.unique(b, axis=0, return_counts=True)
                rr = ref.get((item["doc"], j), {})
                linhas.append({
                    "doc": item["doc"], "j": j, "semente": s, "bloco_verdadeiro": y.tolist(),
                    "tc_mm": tc["tc_mm"], "tc_plugin": tc["tc_plugin"], "h_marg_mm": tc["h_marg_mm"],
                    "h_conj_mm": tc["h_conj_mm"], "tc_perm_mm": tcp["tc_mm"], "excesso_tc_mm": tc["tc_mm"] - tcp["tc_mm"],
                    "excesso_tc_normalizado": (tc["tc_mm"] - tcp["tc_mm"]) / max(tc["h_marg_soma_mm"], 1e-9),
                    "tc_mm_n_pequeno": tc5["tc_mm"], "excesso_tc_mm_n_pequeno": tc5["tc_mm"] - tc5p["tc_mm"],
                    "mi_pares_soma_mm": tc["mi_pares_soma_mm"], "mi_pares_mm": tc["mi_pares_mm"],
                    "excesso_mi_pares_mm": tc["mi_pares_soma_mm"] - tcp["mi_pares_soma_mm"],
                    "excesso_mi_pares_mm_n_pequeno": tc5["mi_pares_soma_mm"] - tc5p["mi_pares_soma_mm"],
                    "pmi_verdadeiro": pmi_bloco(b, y, 1 / (2 * args.n)) if (b == y).all(1).any() else None,
                    "verdadeiro_entre_amostras": bool((b == y).all(1).any()),
                    "frac_verdadeiro": float((b == y).all(1).mean()),
                    "frac_bloco_mais_votado": float(cont.max() / args.n), "blocos_distintos": int(len(cont)),
                    "tc_ref_mm": rr.get("tc_ref_mm"),
                    "excesso_tc_ref_mm": (rr.get("entropias_ref") or {}).get("excesso_tc_mm"),
                    "excesso_mi_pares_ref_mm": (rr.get("entropias_ref") or {}).get("excesso_mi_pares_mm"),
                    "pmi_ref": rr.get("pmi_ref")})
        print(f"doc {item['doc']:2d}: {len(js)} posições ({time.time() - t0:.0f}s)", flush=True)

    # resumo: média por posição (média das sementes), bootstrap por documento
    por_pos = {}
    for l in linhas:
        por_pos.setdefault((l["doc"], l["j"]), []).append(l)
    def med(chave, filtro=None):
        out = {}
        for (d, j), ls in por_pos.items():
            vals = [l[chave] for l in ls if l[chave] is not None]
            if vals and (filtro is None or filtro(ls[0])):
                out.setdefault(d, []).append(np.mean(vals))
        return {d: np.asarray(v) for d, v in out.items()}
    resumo = {}
    for chave in ("tc_mm", "tc_perm_mm", "excesso_tc_mm", "excesso_tc_normalizado", "tc_mm_n_pequeno",
                  "excesso_tc_mm_n_pequeno", "mi_pares_soma_mm", "excesso_mi_pares_mm",
                  "excesso_mi_pares_mm_n_pequeno", "pmi_verdadeiro", "frac_verdadeiro", "frac_bloco_mais_votado",
                  "blocos_distintos", "h_conj_mm"):
        v = med(chave)
        if not v:
            resumo[chave] = None
            continue
        tudo = np.concatenate(list(v.values()))
        resumo[chave] = {"media": float(tudo.mean()), "mediana": float(np.median(tudo)),
                         "ic95_media": bootstrap(v, np.mean, n=2000 if args.rapido else 10000)}
    resumo["frac_posicoes_verdadeiro_entre_amostras"] = float(np.mean(
        [any(l["verdadeiro_entre_amostras"] for l in ls) for ls in por_pos.values()]))
    # pareado com a referência (só posições com referência)
    pares = {}
    for (d, j), ls in por_pos.items():
        if ls[0]["excesso_tc_ref_mm"] is not None:
            pares.setdefault(d, []).append([np.mean([l["excesso_tc_mm"] for l in ls]), ls[0]["excesso_tc_ref_mm"],
                                            np.mean([l["tc_mm"] for l in ls]), ls[0]["tc_ref_mm"],
                                            np.mean([l["excesso_mi_pares_mm"] for l in ls]), ls[0]["excesso_mi_pares_ref_mm"]])
    pares = {d: np.asarray(v) for d, v in pares.items()}
    if pares:
        razao_exc = lambda a: a[:, 0].sum() / max(a[:, 1].sum(), 1e-12)
        razao_tc = lambda a: a[:, 2].sum() / max(a[:, 3].sum(), 1e-12)
        razao_mp = lambda a: a[:, 4].sum() / max(a[:, 5].sum(), 1e-12)
        tudo = np.concatenate(list(pares.values()))
        resumo["pareado_referencia"] = {
            "razao_excesso_mi_pares_calm_ref": float(razao_mp(tudo)), "ic95_razao_excesso_mi_pares": bootstrap(pares, razao_mp, 2000),
            "posicoes": int(len(tudo)),
            "razao_excesso_calm_ref": float(razao_exc(tudo)), "ic95_razao_excesso": bootstrap(pares, razao_exc, 2000),
            "razao_tc_bruta_calm_ref": float(razao_tc(tudo)), "ic95_razao_tc_bruta": bootstrap(pares, razao_tc, 2000),
            "nota": "ver Adendo 2 do PLANO: o excesso da referência com N = 2000 é quase só viés; razão não informativa"}
    pmis = [(np.mean([l["pmi_verdadeiro"] for l in ls if l["pmi_verdadeiro"] is not None]), ls[0]["pmi_ref"])
            for ls in por_pos.values()
            if ls[0]["pmi_ref"] is not None and any(l["pmi_verdadeiro"] is not None for l in ls)]
    if pmis:
        a = np.asarray(pmis)
        resumo["pmi_pareado"] = {"posicoes": len(a), "pmi_calm_media": float(a[:, 0].mean()),
                                 "pmi_ref_media": float(a[:, 1].mean()),
                                 "pmi_calm_mediana": float(np.median(a[:, 0])), "pmi_ref_mediana": float(np.median(a[:, 1]))}
    exc = med("excesso_tc_mm")
    resumo["guarda_excesso_acima_de_zero_ic95"] = resumo["excesso_tc_mm"]["ic95_media"]
    resumo["guarda_excesso_mi_pares_acima_de_zero_ic95"] = resumo["excesso_mi_pares_mm"]["ic95_media"]
    resumo["guarda_n500_mesmo_sinal"] = bool(np.sign(resumo["excesso_tc_mm"]["media"])
                                            == np.sign(resumo["excesso_tc_mm_n_pequeno"]["media"]))
    print(json.dumps(resumo, indent=1), flush=True)

    salvar_json(Path(args.saida), {
        "meta": metadados("r1 C-quimeras-pmi: dependência entre posições nas amostras da cabeça",
                          revisao_hf={"modelo": revisao_checkpoint(args.modelo), "autoencoder": revisao_checkpoint("autoencoder")},
                          dispositivo=dev, segundos_total=time.time() - t0, segundos_carga=t_carga,
                          pico_memoria_gpu_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2) if dev == "cuda" else None),
        "config": {**vars(args), "posicoes": "posicoes.posicoes_wikitext(por_doc), 1024 tokens por documento, com BOS",
                   "ruido": "torch.rand(P, N, 64) - 0.5 com gerador semeado em 1000*semente + doc (igual à cabeça oficial)",
                   "precisao": "fp32 (pesos e cálculo)", "estimador": "correlação total com Miller-Madow; controle = colunas permutadas",
                   "piso_pmi": "1/(2N)", "referencia_resumo": ref_resumo},
        "resumo": resumo, "por_posicao": linhas})
    print("salvo em", args.saida, f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
