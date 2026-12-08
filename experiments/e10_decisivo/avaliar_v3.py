"""v3 (Adendo 4): cópia de avaliar.py; a única diferença é carregar as leituras v3 (leitura_v3.carregar_pequeno, com E
do backbone já carregado). Pisos sem h não fazem parte da v3 (--semh-* recusados). Mesmos conjuntos, trechos, bootstrap.

dec_aval / dec_aval_semh (PLANO §2.5, guardas 1, 4, 6, 7): BPB no texto inédito 2026 (conjunto 'bpb', sem os 64
documentos de geração) e no WikiText-103 teste (60 docs, segmentos ≤ 6000 bytes), BrierLM da leitura no protocolo do
calm_t6 e recálculo do oficial.

Pontuação por segmento (REVISOR 07/12: mesmo trecho para todos os modelos): texto = prefixo (~64 bytes, contexto não
  pontuado) + trecho; ids = [início] + tok(prefixo) + tok(trecho) + enchimento até múltiplo de 4 (depois dos reais).
  bits = Σ −log2 p(token) nos tokens do trecho; bytes = len(trecho.encode('utf-8')) (idêntico entre modelos; conferido com o decode). BPB = Σ bits / Σ bytes (razão de somas), IC por bootstrap por
  documento (5000), comparações pareadas por documento. Pythias completas pontuadas nas MESMAS posições da Pythia+leitura,
  com contexto completo do segmento. Bits por posição k=1..4 do bloco; bytes/token; diagnóstico k=1 (leitura × unembedding).
Uso: python3 avaliar.py --ineditos .../docs.jsonl --leitura-calm "$SAIDA/dec_leitura_calm.pt"
       --leitura-pythia "$SAIDA/dec_leitura_pythia.pt" --saida "$SAIDA/dec_aval.json"
     python3 avaliar.py --ineditos ... --semh-calm X.pt --semh-pythia Y.pt --anterior "$SAIDA/dec_aval.json"
       --saida "$SAIDA/dec_aval_semh.json"           (só os pisos; calcula F com o dec_aval)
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
from transformers import set_seed

sys.path.insert(0, str(Path(__file__).resolve().parent))
import comum as C  # noqa: E402
import leitura_v3 as L3  # noqa: E402

LN2 = math.log(2)


PREFIXO_BYTES = 64     # (revisor) contexto comum, NÃO pontuado, igual para todos os modelos
MAX_TOKENS = 2048


def dividir_trecho(texto: str) -> tuple[str, str]:
    """(revisor) Mesmo trecho pontuado para todos os modelos: prefixo = primeiros ~64 bytes (corte antes de um espaço),
    pontuado = o resto (começa com espaço, fronteira natural do BPE). BPB = bits(pontuado) / bytes(pontuado)."""
    pre = C.truncar_bytes(texto, PREFIXO_BYTES)
    return pre, texto[len(pre):]


def ids_segmento(tok, texto: str, inicio: int, max_tokens: int = MAX_TOKENS):
    """ids = [início] + tok(prefixo) + tok(pontuado) + enchimento até múltiplo de 4 (o enchimento fica DEPOIS dos
    tokens reais: causalidade => não altera nenhuma NLL real). Devolve (ids, s0, n_real): pontuam-se ids[s0:n_real]."""
    pre, suf = dividir_trecho(texto)
    a = tok(pre, add_special_tokens=False)["input_ids"]
    b = tok(suf, add_special_tokens=False)["input_ids"]
    ids = [inicio] + a + b
    s0, n_real = 1 + len(a), len(ids)
    assert s0 >= C.K, f"prefixo curto demais ({len(a)} tokens)"
    ids = ids + [inicio] * ((-len(ids)) % C.K)
    assert len(ids) <= max_tokens, f"segmento com {len(ids)} tokens > {max_tokens} (encolher antes)"
    return ids, s0, n_real


def registro(tok, ids, s0: int, n_real: int, nats: np.ndarray, tab, bytes_trecho: int) -> dict:
    """nats: (len(ids)−4,) para ids[4:]; pontua só ids[s0:n_real] (o mesmo texto em todos os modelos)."""
    pont = ids[s0:n_real]
    nats = nats[s0 - C.K:n_real - C.K]
    b_dec = len(tok.decode(pont, clean_up_tokenization_spaces=False).encode("utf-8"))
    bits = nats / LN2
    k = np.arange(s0, n_real) % C.K
    return {"bits": float(bits.sum()), "bytes": bytes_trecho, "bytes_decode": b_dec, "tokens": len(pont),
            "bits_k": [float(bits[k == i].sum()) for i in range(C.K)], "n_k": [int((k == i).sum()) for i in range(C.K)],
            "bytes_tabela": int(tab[np.array(pont)].sum())}


def encolher_para_caber(textos: list[str], toks: list, margem: int = 8) -> list[str]:
    """(revisor) Corta (no mesmo ponto para todos os tokenizers) os segmentos que passariam de MAX_TOKENS em algum deles."""
    out = []
    for t in textos:
        while max(len(tk(t, add_special_tokens=False)["input_ids"]) for tk in toks) + margem > MAX_TOKENS:
            t = C.truncar_bytes(t, int(len(t.encode("utf-8")) * 0.9))
        out.append(t)
    return out


@torch.no_grad()
def nats_leitura(base, leitura, ids, dev):
    x = torch.tensor([ids], device=dev)
    alvos = C.alvos_de(x).reshape(-1, C.K)
    with C.autocast(dev):
        h = None if leitura.sem_h else base.h(x).reshape(-1, base.d_h if base else 1024)
        nt = leitura.nats(h, alvos)
    return nt.reshape(-1).double().cpu().numpy()


@torch.no_grad()
def nats_ar(modelo, ids, dev):
    x = torch.tensor([ids], device=dev)
    with C.fp32(dev):  # (v2) Pythia AR de referência também em fp32
        lg = modelo(x).logits[0, C.K - 1:-1].float()
    return torch.nn.functional.cross_entropy(lg, x[0, C.K:], reduction="none").double().cpu().numpy()


def agregar(segs: list[dict], modelos: list[str], n_boot: int) -> dict:
    """segs: [{'doc': d, modelo: registro}] -> BPB por modelo + razões, com bootstrap por documento."""
    docs = sorted({s["doc"] for s in segs}, key=str)
    pos = {d: i for i, d in enumerate(docs)}
    bits = {m: np.zeros(len(docs)) for m in modelos}
    byt = {m: np.zeros(len(docs)) for m in modelos}
    bk = {m: np.zeros(C.K) for m in modelos}
    nk = {m: np.zeros(C.K) for m in modelos}
    tok = {m: 0 for m in modelos}
    for s in segs:
        for m in modelos:
            r = s[m]
            bits[m][pos[s["doc"]]] += r["bits"]
            byt[m][pos[s["doc"]]] += r["bytes"]
            bk[m] += r["bits_k"]
            nk[m] += r["n_k"]
            tok[m] += r["tokens"]
    bpb, ic, reams = C.bootstrap_razoes(bits, byt, n_boot)
    out = {"n_docs": len(docs), "n_segmentos": len(segs),
           "modelos": {m: {"bpb": bpb[m], "ic95": ic[m], "bits": float(bits[m].sum()), "bytes": float(byt[m].sum()),
                           "tokens": tok[m], "bytes_por_token": float(byt[m].sum() / max(1, tok[m])),
                           "bits_por_token_k": (bk[m] / np.maximum(nk[m], 1)).tolist()} for m in modelos}}
    pares = [("calm_leitura", "pythia_leitura", "R"), ("pythia_leitura", "pythia410m", "C"),
             ("pythia160m", "pythia410m", "razao_160_410"), ("calm_leitura", "pythia410m", "calm_leitura_sobre_pythia410m"),
             ("semh_calm", "calm_leitura", "semh_sobre_leitura_calm"), ("semh_pythia", "pythia_leitura", "semh_sobre_leitura_pythia")]
    out["razoes"] = {nome: C.ic_razao(reams, a, b, bpb) for a, b, nome in pares if a in bpb and b in bpb}
    if all(x in bpb for x in ("semh_calm", "calm_leitura", "semh_pythia", "pythia_leitura")):
        g_c, g_p = bpb["semh_calm"] - bpb["calm_leitura"], bpb["semh_pythia"] - bpb["pythia_leitura"]
        f = (reams["semh_calm"] - reams["calm_leitura"]) / (reams["semh_pythia"] - reams["pythia_leitura"])
        out["F"] = {"ganho_calm": g_c, "ganho_pythia": g_p, "F": g_c / g_p,
                    "ic95": [float(np.percentile(f, 2.5)), float(np.percentile(f, 97.5))],
                    "piso_melhor_que_leitura_pythia_ic": [float(np.percentile(reams["semh_pythia"] - reams["pythia_leitura"], 2.5)),
                                                          float(np.percentile(reams["semh_pythia"] - reams["pythia_leitura"], 97.5))]}
    return out, (bits, byt, docs)


@torch.no_grad()
def brier_leitura(base, leitura, dev, semente=1, max_blocos=None, pedaco=4096):
    """BrierLM da leitura no protocolo do calm_t6 (WikiText teste, blocos de 8192, 2 amostras exatas por posição)."""
    from calm_t6.brier import brierlm, bootstrap_brierlm
    from calm_t6.data import blocos_wikitext
    blocos = blocos_wikitext(base.tok, 8192)
    if max_blocos:
        blocos = blocos[:max_blocos]
    set_seed(semente)
    por = []
    for i in range(blocos.shape[0]):
        ids = blocos[i:i + 1].to(dev)
        alvo = C.alvos_de(ids)[0]
        with C.autocast(dev):
            h = base.h(ids)[0]
            xs = []
            for _ in range(2):
                xs.append(torch.cat([leitura.amostrar(h[j:j + pedaco]) for j in range(0, h.shape[0], pedaco)]))
        a1 = torch.cumprod((xs[0] == alvo).float(), -1)
        a2 = torch.cumprod((xs[1] == alvo).float(), -1)
        co = torch.cumprod((xs[0] == xs[1]).float(), -1)
        por.append((a1 + a2 - co).mean(0).cpu().numpy())
    por = np.stack(por)
    med = por.mean(0)
    return {"brierlm": brierlm(med), "brier_n": med.tolist(), "n_blocos": int(len(por)), "semente": semente,
            "bootstrap_blocos": bootstrap_brierlm(por, 5000, 0)}


@torch.no_grad()
def brier_oficial(base, dev, semente=1, max_blocos=None):
    from calm_t6.brier import brier_bloco, brierlm, bootstrap_brierlm
    from calm_t6.data import blocos_wikitext
    blocos = blocos_wikitext(base.tok, 8192)
    if max_blocos:
        blocos = blocos[:max_blocos]
    set_seed(semente)
    por = []
    for i in range(blocos.shape[0]):
        with C.autocast(dev):
            por.append(brier_bloco(base.modelo, blocos[i:i + 1].to(dev)).float().cpu().numpy())
    por = np.stack(por)
    med = por.mean(0)
    return {"brierlm": brierlm(med), "brier_n": med.tolist(), "n_blocos": int(len(por)), "semente": semente,
            "bootstrap_blocos": bootstrap_brierlm(por, 5000, 0), "guarda_5_70_mais_menos_0_3": abs(brierlm(med) - 5.70) <= 0.3}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ineditos", required=True)
    ap.add_argument("--manifesto", default=None)
    ap.add_argument("--leitura-calm", default=None)
    ap.add_argument("--leitura-pythia", default=None)
    ap.add_argument("--semh-calm", default=None)
    ap.add_argument("--semh-pythia", default=None)
    ap.add_argument("--sem-completas", action="store_true", help="não pontua as Pythias completas (dec_aval_semh)")
    ap.add_argument("--sem-brier", action="store_true")
    ap.add_argument("--anterior", default=None, help="dec_aval.json (para F no dec_aval_semh)")
    ap.add_argument("--saida", required=True)
    ap.add_argument("--n-bootstrap", type=int, default=5000)
    ap.add_argument("--max-bytes", type=int, default=6000)
    ap.add_argument("--rapido", action="store_true")
    args = ap.parse_args()
    if args.semh_calm or args.semh_pythia:
        raise SystemExit("v3: pisos sem h não fazem parte do Adendo 4")
    t0 = time.time()
    dev = C.dispositivo()
    ined = C.carregar_ineditos(args.ineditos, args.manifesto, *((4, 1) if args.rapido else (64, 16)))
    conj = {"ineditos_2026": [(d["id"], C.truncar_bytes(d["texto"], args.max_bytes, "paragrafo")) for d in ined["bpb"]],
            "wikitext103_teste": C.segmentos_wikitext(C.wikitext_teste(), args.max_bytes)}
    if args.rapido:
        conj = {k: v[:3] for k, v in conj.items()}
        args.n_bootstrap = 200
    toks_todos = [C.carregar_tokenizer_base("calm"), C.carregar_tokenizer_base("pythia")]
    conj = {k: list(zip([d for d, _ in v], encolher_para_caber([t for _, t in v], toks_todos))) for k, v in conj.items()}
    segs = {k: [{"doc": d, "bytes_trecho": len(dividir_trecho(t)[1].encode("utf-8"))} for d, t in v]
            for k, v in conj.items()}
    modelos, extra = [], {}

    def pontuar(nome, tok, inicio, fn):
        tab = C.tabela_bytes(tok)
        for k, v in conj.items():
            for s, (_, texto) in zip(segs[k], v):
                ids, s0, n_real = ids_segmento(tok, texto, inicio)
                s[nome] = registro(tok, ids, s0, n_real, fn(ids), tab, s["bytes_trecho"])
        modelos.append(nome)
        C.log(f"[{time.time() - t0:.0f}s] {nome} pontuado")

    # ---------------- CALM: leitura (+ piso) e BrierLM
    if args.leitura_calm or args.semh_calm:
        base = C.BaseCALM(dev)
        if args.leitura_calm:
            lc, info_lc = L3.carregar_pequeno(args.leitura_calm, dev, base)
            extra["leitura_calm_config"] = lc.config
            pontuar("calm_leitura", base.tok, C.BOS_LLAMA, lambda ids: nats_leitura(base, lc, ids, dev))
            if not args.sem_brier:
                mb = 1 if args.rapido else None
                extra["brierlm"] = {"calm_leitura": brier_leitura(base, lc, dev, max_blocos=mb),
                                    "calm_oficial_recalculado": brier_oficial(base, dev, max_blocos=mb),
                                    "oficial_registrado": {"brierlm": 5.699, "ic": "±0,055 (840 sementes)"}}
                C.log("BrierLM:", {k: v.get("brierlm") for k, v in extra["brierlm"].items()})
        if args.semh_calm:
            sc, _ = carregar_pequeno(args.semh_calm, dev)
            pontuar("semh_calm", base.tok, C.BOS_LLAMA, lambda ids: nats_leitura(None, sc, ids, dev))
        del base
        gc.collect()
        if dev == "cuda":
            torch.cuda.empty_cache()
    # ---------------- Pythia: leitura (+ piso), 410m e 160m completas
    if args.leitura_pythia or args.semh_pythia or not args.sem_completas:
        base = C.BasePythia(dev)
        if args.leitura_pythia:
            lp, _ = L3.carregar_pequeno(args.leitura_pythia, dev, base)
            extra["leitura_pythia_config"] = lp.config
            pontuar("pythia_leitura", base.tok, C.EOT_NEOX, lambda ids: nats_leitura(base, lp, ids, dev))
        if args.semh_pythia:
            sp, _ = carregar_pequeno(args.semh_pythia, dev)
            pontuar("semh_pythia", base.tok, C.EOT_NEOX, lambda ids: nats_leitura(None, sp, ids, dev))
        if not args.sem_completas:
            pontuar("pythia410m", base.tok, C.EOT_NEOX, lambda ids: nats_ar(base.modelo, ids, dev))
            tok160, m160 = C.carregar_pythia(C.PYTHIA_160, dev)
            pontuar("pythia160m", tok160, C.EOT_NEOX, lambda ids: nats_ar(m160, ids, dev))
            extra["sanidade_tokenizers_pythia_iguais"] = tok160.get_vocab() == base.tok.get_vocab()
        del base
        gc.collect()

    if args.anterior:   # junta os registros do dec_aval (mesmos segmentos, mesma ordem) para razões e F conjuntos
        ant = json.loads(Path(args.anterior).read_text())
        for k in conj:
            for s, sa in zip(segs[k], ant["por_segmento"][k]):
                assert s["doc"] == sa["doc"], "segmentos do dec_aval não casam"
                assert s["bytes_trecho"] == sa.get("bytes_trecho"), "trecho pontuado difere do dec_aval"
                for m, r in sa.items():
                    if isinstance(r, dict) and m not in s:
                        s[m] = r
        modelos += [m for m, r in ant["por_segmento"]["ineditos_2026"][0].items() if isinstance(r, dict) and m not in modelos]
    res = {}
    for k in conj:
        res[k], (bits, byt, docs) = agregar(segs[k], modelos, args.n_bootstrap)
        if "pythia_leitura" in modelos and "pythia410m" in modelos:
            m = res[k]["modelos"]
            res[k]["diagnostico_k1"] = {"pythia_leitura_bits_k1": m["pythia_leitura"]["bits_por_token_k"][0],
                                        "pythia410m_bits_k1": m["pythia410m"]["bits_por_token_k"][0],
                                        "razao": m["pythia_leitura"]["bits_por_token_k"][0] / max(1e-12, m["pythia410m"]["bits_por_token_k"][0]),
                                        "guarda_le_1_05": m["pythia_leitura"]["bits_por_token_k"][0]
                                        <= 1.05 * m["pythia410m"]["bits_por_token_k"][0]}
    # (revisor, adendo 2) sensibilidade por fonte do inédito e sem a Wikipedia-criada-em-2026 (risco de split/tradução
    # de artigo antigo que os dois backbones viram); o veredito precisa sobreviver a "sem_wikipedia_2026".
    fonte_de = {d["id"]: d["fonte"] for d in ined["bpb"]}
    filtros = [("sem_wikipedia_2026", lambda f: f != "wikipedia_2026")]
    filtros += [(f"so_{g}", (lambda g_: (lambda f: f == g_))(g)) for g in sorted(set(fonte_de.values()))]
    por_fonte = {}
    for nome_sub, filtro in filtros:
        ss = [s for s in segs["ineditos_2026"] if filtro(fonte_de.get(s["doc"]))]
        if ss:
            por_fonte[nome_sub] = agregar(ss, modelos, args.n_bootstrap)[0]
    res["ineditos_2026"]["sensibilidade_fonte"] = por_fonte
    saida = {"versao": "v3_ancora_vocab", "meta": C.metadados("dec_aval_v3 (âncora no vocabulário, Adendo 4): BPB inédito 2026 + WikiText-103 teste, BrierLM da leitura (experimento decisivo)"),
             "config": {**vars(args), "dispositivo": dev}, "conferencia_ineditos": ined["conferencia"],
             "guarda_4_datas_ok": ined["conferencia"]["datas_ok"], "por_conjunto": res, **extra,
             "guarda_mesmo_trecho": {k: {"segmentos": len(segs[k]), "divergencias_decode": sum(
                 1 for x in segs[k] for m in modelos if x[m].get("bytes_decode", x["bytes_trecho"]) != x["bytes_trecho"])}
                 for k in segs},
             "por_segmento": {k: segs[k] for k in segs}, "segundos": time.time() - t0}
    if "pythia410m" in modelos and "wikitext103_teste" in res:
        m = res["wikitext103_teste"]["modelos"]
        saida["guarda_6_sanidade"] = {"bpb_pythia410m_wikitext_em_0_75_1_05": 0.75 <= m["pythia410m"]["bpb"] <= 1.05,
                                      "pythia160m_pior": m["pythia160m"]["bpb"] > m["pythia410m"]["bpb"]}
    if "R" in res["ineditos_2026"].get("razoes", {}):
        saida["resumo"] = {k: res["ineditos_2026"]["razoes"][k] for k in res["ineditos_2026"]["razoes"]}
    C.salvar_json(args.saida, saida)
    C.log(f"ok em {time.time() - t0:.0f}s:", json.dumps({k: res[k].get("razoes") for k in res})[:1500])


if __name__ == "__main__":
    main()
