"""r5_G-pontuador-nativo — vazamento reverso (XL − Pythia-410m) sob um LM com o tokenizer do CALM (Llama-3.2-1B, espelho aberto),
pontuando os ids diretamente, e, como réplica, sob a Pythia-1b (retokenização da R4). Ver PLANO.md (registrado antes da fila).

Uso: python3 rodar.py --calm "$SAIDA/r4_C-vazamento-reverso_calm.json" --saida "$SAIDA/r5_G-pontuador-nativo.json"
       [--modelo unsloth/Llama-3.2-1B] [--revisao <sha>] [--dispositivo cuda|cpu] [--rapido]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

AQUI = Path(__file__).resolve().parent
if not os.environ.get("HF_HOME"):
    os.environ["HF_HOME"] = str(AQUI.parents[3] / "_dados" / "hf")
sys.path.insert(0, str(AQUI))

import numpy as np  # noqa: E402
import torch  # noqa: E402

NATIVO = "unsloth/Llama-3.2-1B"
REV_NATIVO = "9535bd9b1d1dea6acafbdc4813b728796aeb28da"
AMOSTRADOR = ("EleutherAI/pythia-410m", 64, 512)
SEMENTE_LM = 4243
GERS = ("xl", "m", "pythia410m", "verdadeiro")


def baixar(repos, rev_nativo):
    from huggingface_hub import snapshot_download
    out = {}
    for r in repos:
        try:
            kw = {"revision": rev_nativo} if r == NATIVO or r.endswith("Llama-3.2-1B") else {}
            p = snapshot_download(r, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"], **kw)
            out[r] = {"ok": True, "caminho": p}
        except Exception as e:  # noqa: BLE001
            out[r] = {"ok": False, "erro": repr(e)[:400]}
    return out


class Nativo:
    def __init__(self, repo, rev, dev, dtype):
        from transformers import AutoConfig, LlamaForCausalLM
        cfg = AutoConfig.from_pretrained(repo, revision=rev)
        rs = getattr(cfg, "rope_scaling", None)
        if isinstance(rs, dict) and "type" not in rs and "rope_type" in rs:
            rs["type"] = rs["rope_type"]          # transformers 4.43.0 lê rope_scaling["type"] (bug corrigido em 4.43.x)
            cfg.rope_scaling = rs
        self.m = LlamaForCausalLM.from_pretrained(repo, revision=rev, config=cfg, torch_dtype=dtype).to(dev).eval()
        self.dev = dev

    @torch.no_grad()
    def prefixo(self, ids):
        out = self.m(input_ids=torch.tensor([ids], device=self.dev), use_cache=True)
        pkv = out.past_key_values
        if hasattr(pkv, "to_legacy_cache"):
            pkv = pkv.to_legacy_cache()
        return pkv, torch.log_softmax(out.logits[0, -1].float(), -1)

    @torch.no_grad()
    def pontuar(self, ids_ctx, blocos, pedaco=64):
        """log p (nats) de cada bloco (tupla de 4 ids) dado ids_ctx, com o cache do prefixo replicado."""
        if not blocos:
            return []
        pkv, lp0 = self.prefixo(ids_ctx)
        L = len(ids_ctx)
        res = []
        for i in range(0, len(blocos), pedaco):
            B = torch.tensor(blocos[i:i + pedaco], device=self.dev)
            c = B.shape[0]
            past = tuple((k.expand(c, *k.shape[1:]), v.expand(c, *v.shape[1:])) for k, v in pkv)
            out = self.m(input_ids=B, past_key_values=past, use_cache=True,
                         attention_mask=torch.ones((c, L + 4), dtype=torch.long, device=self.dev),
                         position_ids=torch.arange(L, L + 4, device=self.dev)[None].expand(c, -1))
            lps = torch.log_softmax(out.logits.float(), -1)
            s = lp0[B[:, 0]] + sum(lps[:, k - 1].gather(1, B[:, k:k + 1])[:, 0] for k in range(1, 4))
            res += s.tolist()
        return res

    @torch.no_grad()
    def validar(self, ids_ctx, blocos):
        """max |Δ log p| entre o caminho com cache replicado e o forward completo, em alguns blocos."""
        meu = self.pontuar(ids_ctx, blocos)
        dif = 0.0
        for b, v in zip(blocos, meu):
            x = torch.tensor([list(ids_ctx) + list(b)], device=self.dev)
            lp = torch.log_softmax(self.m(input_ids=x).logits[0].float(), -1)
            L = len(ids_ctx)
            ref = sum(float(lp[L - 1 + k, b[k]]) for k in range(4))
            dif = max(dif, abs(ref - v))
        return dif


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calm", required=True, help="r4_C-vazamento-reverso_calm.json (amostras salvas do CALM)")
    ap.add_argument("--saida", required=True)
    ap.add_argument("--modelo", default=NATIVO)
    ap.add_argument("--revisao", default=REV_NATIVO)
    ap.add_argument("--pontuador-ref", default="EleutherAI/pythia-1b")
    ap.add_argument("--dispositivo", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--B", type=int, default=5000)
    ap.add_argument("--B-pos", type=int, default=1000)
    ap.add_argument("--sem-bos", action="store_true", help="não prefixar BOS 128000 ao contexto do nativo (os ids do CALM não têm BOS)")
    ap.add_argument("--rapido", action="store_true", help="6 posições (4 abertas), n=16, B=200")
    args = ap.parse_args()
    if args.rapido:
        args.n, args.B, args.B_pos = 16, 200, 200
    t0 = time.time()
    dev = args.dispositivo
    from calm_t6.registro import metadados, salvar_json
    from calm_t6.upstream import carregar_tokenizer
    from amostrador_lm import AmostradorLM, preparar_cauda, retokenizar
    from posicoes_c import carregar_conferido
    from pontuar import pontuar_blocos, MIN_VALIDAS

    # 0. downloads no nó de computação (aborta cedo)
    dl = baixar([args.modelo, args.pontuador_ref, AMOSTRADOR[0]], args.revisao)
    print("downloads:", {k: v["ok"] for k, v in dl.items()}, flush=True)
    if not all(v["ok"] for v in dl.values()):
        salvar_json(Path(args.saida), {"meta": metadados("r5 G-pontuador-nativo: FALHA NO DOWNLOAD", segundos_total=time.time() - t0),
                                       "downloads": dl, "veredito": {"leitura": "INVALIDO (checkpoint não baixou no nó)"}})
        raise SystemExit(f"download falhou: {dl}")
    C = json.load(open(args.calm))
    tl = carregar_tokenizer("m")
    itens, h_pos = carregar_conferido(tl)
    if C["config"]["sha256_posicoes"] != h_pos:
        raise SystemExit("hash das posições difere do JSON do CALM")
    calm = {g: {(l["doc"], l["j"]): l["blocos"] for l in C["resultado"][g]} for g in ("xl", "m")}
    pos = []
    for it in itens:
        ids = it["ids"]
        dec = lambda k, ids=ids: tl.decode(ids[:k], skip_special_tokens=True, clean_up_tokenization_spaces=False)
        for j, est in zip(it["posicoes"], it["estratos"]):
            cauda, ids_cauda = preparar_cauda(tl, ids[:4 * j], dec)
            ctx_nat = list(ids[:4 * j]) if (args.sem_bos or ids[0] == 128000) else [128000] + list(ids[:4 * j])
            pos.append({"doc": it["doc"], "j": j, "estrato": est, "ctx": dec(4 * j), "ids_ctx": ctx_nat,
                        "cauda": cauda, "ids_cauda": ids_cauda, "verdadeiro": [list(ids[4 * j:4 * j + 4])],
                        "xl": [list(b)[:4] for b in calm["xl"][(it["doc"], j)]][:args.n],
                        "m": [list(b)[:4] for b in calm["m"][(it["doc"], j)]][:args.n]})
    if args.rapido:
        ab = [p for p in pos if p["estrato"] == "aberta"][:4]
        pos = ab + [p for p in pos if p["estrato"] == "topo"][:2]
    print(f"{len(pos)} posições ({time.time() - t0:.0f}s)", flush=True)
    tempos = {}
    # 1. amostras da Pythia-410m
    t1 = time.time()
    hf, pedaco, ctx_max = AMOSTRADOR
    lm = AmostradorLM(hf, dev, dtype=torch.float16 if dev == "cuda" else torch.float32)
    g = torch.Generator(device=dev).manual_seed(SEMENTE_LM)
    for p in pos:
        if p["cauda"] is None:
            p["pythia410m"], p["pythia410m_invalidas"] = [], args.n
            continue
        conts = lm.amostrar(p["ctx"], args.n, 8, ctx_max, pedaco, g)[None]
        bl = retokenizar(tl, p["cauda"], p["ids_cauda"], conts)
        p["pythia410m"] = [list(b) for b in bl if b is not None]
        p["pythia410m_invalidas"] = sum(b is None for b in bl)
    del lm
    if dev == "cuda":
        torch.cuda.empty_cache()
    tempos["amostras_pythia410m"] = time.time() - t1
    print(f"pythia410m: {tempos['amostras_pythia410m']:.0f}s", flush=True)
    # textos e filtros comuns
    contagem = {gn: {"total": 0, "especiais_ou_vazios": 0, "fffd": 0, "canonicos": 0} for gn in GERS}
    for p in pos:
        for gn in GERS:
            ok_b, ok_t = [], []
            for b in p[gn]:
                contagem[gn]["total"] += 1
                b = tuple(int(t) for t in b)
                if any(t >= 128000 for t in b):
                    contagem[gn]["especiais_ou_vazios"] += 1
                    continue
                s = tl.decode(list(b), clean_up_tokenization_spaces=False)
                if not s.strip():
                    contagem[gn]["especiais_ou_vazios"] += 1
                    continue
                contagem[gn]["fffd"] += "�" in s
                contagem[gn]["canonicos"] += tl(s, add_special_tokens=False)["input_ids"] == list(b)
                ok_b.append(b)
                ok_t.append(s)
            p[f"{gn}_b"], p[f"{gn}_t"] = ok_b, ok_t
    # 2. Pythia-1b (réplica da R4)
    t2 = time.time()
    sc = AmostradorLM(args.pontuador_ref, dev, dtype=torch.float16 if dev == "cuda" else torch.float32)
    val_neox = sc.validar_neox("The quick brown fox jumps over the lazy dog. It was", [257, 1077, 285, 13])
    for p in pos:
        uniq = list(dict.fromkeys(s for gn in GERS for s in p[f"{gn}_t"]))
        lps, _ = pontuar_blocos(sc, p["ctx"], uniq) if uniq else ([], [])
        mp = dict(zip(uniq, lps))
        for gn in GERS:
            p[f"{gn}_lp_ref"] = [mp[s] for s in p[f"{gn}_t"]]
    del sc
    if dev == "cuda":
        torch.cuda.empty_cache()
    tempos["pontuacao_pythia1b"] = time.time() - t2
    print(f"pythia-1b: {tempos['pontuacao_pythia1b']:.0f}s (passo NeoX {val_neox:.4f})", flush=True)
    # 3. nativo
    t3 = time.time()
    nat = Nativo(args.modelo, args.revisao, dev, torch.float32)
    p0 = next(p for p in pos if p["xl_b"])
    val_nat = nat.validar(p0["ids_ctx"], (p0["xl_b"] + p0["verdadeiro_b"])[:8])
    for p in pos:
        uniq = list(dict.fromkeys(b for gn in GERS for b in p[f"{gn}_b"]))
        lps = nat.pontuar(p["ids_ctx"], uniq)
        mp = dict(zip(uniq, lps))
        for gn in GERS:
            p[f"{gn}_lp_nat"] = [mp[b] for b in p[f"{gn}_b"]]
    del nat
    tempos["pontuacao_nativo"] = time.time() - t3
    print(f"nativo: {tempos['pontuacao_nativo']:.0f}s (validação max|Δ| {val_nat:.4g})", flush=True)

    # 4. análise
    docs = np.array([p["doc"] for p in pos])
    est = np.array([p["estrato"] for p in pos])

    def med(gn, esc):
        return np.array([np.median(p[f"{gn}_lp_{esc}"]) if len(p[f"{gn}_lp_{esc}"]) >= (1 if gn == "verdadeiro" else MIN_VALIDAS)
                         else np.nan for p in pos])
    M = {(gn, esc): med(gn, esc) for gn in GERS for esc in ("nat", "ref")}
    ud = np.unique(docs)
    idx = {d: np.where(docs == d)[0] for d in ud}
    brng = np.random.default_rng(0)
    W = np.zeros((args.B, len(pos)))
    for b in range(args.B):
        for d, c in zip(*np.unique(brng.choice(ud, len(ud)), return_counts=True)):
            W[b, idx[d]] = c

    def media_boot(v, m):
        ok = (m & np.isfinite(v)).astype(float)
        vv = np.nan_to_num(v)
        reps = (W * ok * vv).sum(1) / np.maximum((W * ok).sum(1), 1e-12)
        return {"ponto": float((ok * vv).sum() / max(ok.sum(), 1)), "n": int(ok.sum()),
                "ic95": [float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5))]}
    prng = np.random.default_rng(1)

    def ic_posicao(a, b):
        a, b = np.asarray(a), np.asarray(b)
        if len(a) < MIN_VALIDAS or len(b) < MIN_VALIDAS:
            return None
        ra = np.median(a[prng.integers(0, len(a), (args.B_pos, len(a)))], 1)
        rb = np.median(b[prng.integers(0, len(b), (args.B_pos, len(b)))], 1)
        d = ra - rb
        return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
    analise = {}
    for e in ("aberta", "intermediaria", "topo"):
        m = est == e
        r = {"n_posicoes": int(m.sum())}
        for esc in ("nat", "ref"):
            rr = {"mediana_logp_por_gerador": {gn: (float(np.nanmedian(M[(gn, esc)][m])) if np.isfinite(M[(gn, esc)][m]).any() else None)
                                               for gn in GERS}}
            for a, b in (("xl", "pythia410m"), ("m", "xl"), ("m", "pythia410m"), ("xl", "verdadeiro"), ("pythia410m", "verdadeiro")):
                d = M[(a, esc)] - M[(b, esc)]
                rr[f"{a}-{b}"] = {"media": media_boot(d, m), "mediana_das_dif": float(np.nanmedian(d[m])) if np.isfinite(d[m]).any() else None,
                                  "por_token_llama": media_boot(d / 4, m)}
            ics = [ic_posicao(pos[i][f"xl_lp_{esc}"], pos[i][f"pythia410m_lp_{esc}"]) for i in np.where(m)[0]]
            ics = [x for x in ics if x is not None]
            rr["frac_posicoes_ic_xl-pythia_abaixo_de_0"] = float(np.mean([x[1] < 0 for x in ics])) if ics else None
            dd = (M[("xl", esc)] - M[("pythia410m", esc)])[m]
            rr["frac_posicoes_xl_pior"] = float(np.mean(dd[np.isfinite(dd)] < 0)) if np.isfinite(dd).any() else None
            r[esc] = rr
        dv = (M[("verdadeiro", "nat")] - M[("verdadeiro", "ref")])[m]
        r["sanidade_verdadeiro_nat_menos_ref"] = {"mediana": float(np.nanmedian(dv)), "media": float(np.nanmean(dv)),
                                                  "frac_dentro_3_nats": float(np.nanmean(np.abs(dv) <= 3))}
        dxl = (M[("xl", "nat")] - M[("xl", "ref")])[m]
        dpy = (M[("pythia410m", "nat")] - M[("pythia410m", "ref")])[m]
        r["nat_menos_ref_por_gerador_mediana"] = {"xl": float(np.nanmedian(dxl)), "pythia410m": float(np.nanmedian(dpy))}
        analise[e] = r
    frac = {gn: {k: (v / max(contagem[gn]["total"], 1) if k != "total" else v) for k, v in contagem[gn].items()} for gn in GERS}
    ab = analise["aberta"]
    gn_, gr_ = ab["nat"]["xl-pythia410m"]["media"], ab["ref"]["xl-pythia410m"]["media"]
    v = {"prev_gap_nat_le_-15_ic_lt_0": bool(gn_["ponto"] <= -15 and gn_["ic95"][1] < 0),
         "prev_ic_por_posicao_ge_95pc": bool((ab["nat"]["frac_posicoes_ic_xl-pythia_abaixo_de_0"] or 0) >= 0.95),
         "falsifica_abs_gap_nat_lt_10": bool(abs(gn_["ponto"]) < 10),
         "guarda_sanidade_verdadeiro_3_nats": bool(abs(ab["sanidade_verdadeiro_nat_menos_ref"]["mediana"]) <= 3),
         "guarda_replica_ref_dentro_2_nats_de_-20_4": bool(abs(gr_["ponto"] + 20.36) <= 2),
         "guarda_validacao_nativo_lt_1e-2": bool(val_nat < 1e-2)}
    if v["falsifica_abs_gap_nat_lt_10"]:
        v["leitura"] = "artefato_de_retokenizacao (slide com ressalva obrigatória)"
    elif v["prev_gap_nat_le_-15_ic_lt_0"]:
        v["leitura"] = "segundo_pontuador_confirma" + ("" if v["guarda_sanidade_verdadeiro_3_nats"] else " (guarda de escala violada)")
    else:
        v["leitura"] = "intermediario (−15 < gap ≤ −10: citar os dois números)"
    por_posicao = [{"doc": p["doc"], "j": p["j"], "estrato": p["estrato"],
                    **{f"med_{gn}_{esc}": (None if not np.isfinite(M[(gn, esc)][i]) else float(M[(gn, esc)][i]))
                       for gn in GERS for esc in ("nat", "ref")},
                    **{f"n_{gn}": len(p[f"{gn}_b"]) for gn in GERS},
                    "pythia410m_invalidas": p["pythia410m_invalidas"],
                    "lp_pythia1b_por_amostra": {gn: [round(x, 4) for x in p[f"{gn}_lp_ref"]] for gn in ("xl", "pythia410m")},
                    "lp_nativo_por_amostra": {gn: [round(x, 4) for x in p[f"{gn}_lp_nat"]] for gn in ("xl", "pythia410m")},
                    "blocos_pythia410m": [list(b) for b in p["pythia410m_b"]]} for i, p in enumerate(pos)]
    exemplos = [{"doc": p["doc"], "j": p["j"], "estrato": p["estrato"], "ctx_cauda": p["ctx"][-100:],
                 **{f"{gn}_txt": p[f"{gn}_t"][:5] for gn in GERS},
                 **{f"{gn}_nat": [round(x, 2) for x in p[f"{gn}_lp_nat"][:5]] for gn in GERS},
                 **{f"{gn}_ref": [round(x, 2) for x in p[f"{gn}_lp_ref"][:5]] for gn in GERS}} for p in pos[::25]]
    salvar_json(Path(args.saida), {
        "meta": metadados("r5 G-pontuador-nativo: vazamento reverso sob LM nativo Llama-3 (ids do CALM) e sob Pythia-1b",
                          dispositivo=dev, segundos_total=time.time() - t0, segundos=tempos,
                          pico_memoria_gpu_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2) if dev == "cuda" else None),
        "config": {**vars(args), "sha256_posicoes": h_pos, "amostrador": AMOSTRADOR, "semente_lm": SEMENTE_LM,
                   "min_validas": MIN_VALIDAS, "precisao_nativo": "fp32", "tokenizer": "do CALM (vocab/merges idênticos ao espelho)",
                   "contexto_nativo": "BOS 128000 + ids Llama do documento até o bloco (os ids do CALM não começam com BOS; --sem-bos desliga)",
                   "contexto_ref": "texto do prefixo → Pythia com BOS, últimos 256 tokens (R4)"},
        "downloads": dl,
        "guardas": {"validacao_nativo_max_dlogp": val_nat, "validacao_passo_neox_max_dlogit": val_neox,
                    "blocos_por_gerador": frac, "pythia410m_invalidas": int(sum(p["pythia410m_invalidas"] for p in pos))},
        "analise": analise, "veredito": v, "exemplos": exemplos, "por_posicao": por_posicao})
    print(json.dumps({"veredito": v, "aberta_nat": ab["nat"]["xl-pythia410m"], "aberta_ref": ab["ref"]["xl-pythia410m"],
                      "sanidade": ab["sanidade_verdadeiro_nat_menos_ref"], "frac_ic": ab["nat"]["frac_posicoes_ic_xl-pythia_abaixo_de_0"]},
                     ensure_ascii=False, indent=1))
    print("salvo em", args.saida, f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
