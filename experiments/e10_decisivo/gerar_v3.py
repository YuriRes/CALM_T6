"""v3 (Adendo 4): cópia de gerar.py; a única diferença é carregar as leituras v3 (leitura_v3.carregar_pequeno, com E
do backbone já carregado). Mesmos prompts, sementes, braços e truncamentos.

dec_geracao (PLANO §2.6 + adendo 5): textos para juízes cegos, nos 64 prompts reservados do inédito 2026.

Prompt = primeiros ~240 bytes do documento, cortado em fronteira de palavra. Cada modelo tokeniza com o próprio tokenizer;
ids = [início] + texto, e os r = len mod 4 primeiros tokens de TEXTO depois do início são removidos (adendo 5).
Braços (uma semente por prompt e braço: semente = índice do prompt):
  calm_leitura_T1 / calm_leitura_p09  backbone CALM (KV cache) + leitura, x1..x4 AR a T=1 / top-p 0,9; o bloco volta pelo
                                      caminho oficial (embed_tokens + embed_proj)
  calm_oficial_T1                      cabeça oficial + decoder do AE, amostra exata a T=1 (1 amostra, argmax do decoder)
  pythia_leitura_T1 / _p09             Pythia-410m (KV cache) + leitura; o bloco volta como 4 tokens normais
  pythia_T1 / pythia_p09               Pythia-410m AR comum, mesmos ids de prompt
96 tokens novos no CALM, 104 na Pythia. Texto para o juiz: normalizado (espaços, "@-@") e truncado em 400 bytes na fronteira
de palavra. Saída: geracoes (com braço), cego (ids sorteados) e "_chave" separada.
Uso: python3 gerar.py --ineditos .../docs.jsonl --leitura-calm "$SAIDA/dec_leitura_calm.pt"
       --leitura-pythia "$SAIDA/dec_leitura_pythia.pt" --saida "$SAIDA/dec_geracao.json"
"""
from __future__ import annotations

import argparse
import gc
import random
import sys
import time
from pathlib import Path

import torch
from transformers import set_seed

sys.path.insert(0, str(Path(__file__).resolve().parent))
import comum as C  # noqa: E402
from leitura import amostrar_logits  # noqa: E402
import leitura_v3 as L3  # noqa: E402



def ids_prompt(tok, texto: str, inicio: int) -> list[int]:
    t = tok(texto, add_special_tokens=False)["input_ids"]
    r = (len(t) + 1) % C.K
    return [inicio] + t[r:]


def metricas(tok, toks: list[int], texto: str) -> dict:
    import re
    vistos, rep, tot = set(), 0, 0
    for i in range(len(toks) - 3):
        g = tuple(toks[i:i + 4])
        rep += g in vistos
        vistos.add(g)
        tot += 1
    return {"repeticao_4gramas": rep / max(tot, 1),
            "the_the_por_100_palavras": 100 * len(re.findall(r"\bthe the\b", texto, re.I)) / max(len(texto.split()), 1)}


@torch.no_grad()
def gerar_blocos(base, ids, n_blocos, passo_fn, dev):
    x = torch.tensor([ids], device=dev)
    novos = []
    with C.autocast(dev):
        h, cache = base.iniciar(x)
        for _ in range(n_blocos):
            bloco = passo_fn(h).to(dev).long().view(1, C.K)
            novos += bloco[0].tolist()
            h, cache = base.avancar(bloco, cache)
    return novos


@torch.no_grad()
def gerar_ar(modelo, ids, n, top_p, dev):
    x = torch.tensor([ids], device=dev)
    novos = []
    with C.fp32(dev):  # (v2) Pythia AR de referência também em fp32
        out = modelo(input_ids=x, use_cache=True)
        for _ in range(n):
            t = amostrar_logits(out.logits[:, -1].float(), top_p)
            novos.append(int(t[0]))
            out = modelo(input_ids=t.view(1, 1), past_key_values=out.past_key_values, use_cache=True)
    return novos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ineditos", required=True)
    ap.add_argument("--manifesto", default=None)
    ap.add_argument("--prompts", default=None, help="prompts.json do dec_ineditos (padrão: ao lado do --ineditos, se existir)")
    ap.add_argument("--leitura-calm", required=True)
    ap.add_argument("--leitura-pythia", required=True)
    ap.add_argument("--saida", required=True)
    ap.add_argument("--bytes-prompt", type=int, default=240)
    ap.add_argument("--tokens-calm", type=int, default=96)
    ap.add_argument("--tokens-pythia", type=int, default=104)
    ap.add_argument("--bytes-juiz", type=int, default=400)
    ap.add_argument("--rapido", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    dev = C.dispositivo()
    ined = C.carregar_ineditos(args.ineditos, args.manifesto, *((4, 1) if args.rapido else (64, 16)))
    arq_p = Path(args.prompts) if args.prompts else Path(args.ineditos).parent / "prompts.json"
    info_prompts = None
    if arq_p.exists():   # prompts congelados pelo dec_ineditos (semente = int(prompt_id[1:]))
        import json
        pj = json.loads(arq_p.read_text(encoding="utf-8"))
        man = Path(args.manifesto) if args.manifesto else Path(args.ineditos).parent / "manifesto.json"
        sha_p = C.sha256_arquivo(arq_p)
        info_prompts = {"arquivo": arq_p.name, "sha256": sha_p,
                        "confere_manifesto": (json.loads(man.read_text()).get("sha256_prompts_json") == sha_p) if man.exists() else None}
        prompts = [{"prompt_id": int(str(q["prompt_id"]).lstrip("p")), "prompt_rotulo": q["prompt_id"], "doc_id": q["doc_id"],
                    "fonte": q["fonte"], "prompt_texto": q["prompt"]} for q in pj["prompts"]]
    else:
        docs = sorted(ined["geracao"], key=lambda d: d["id"])
        prompts = [{"prompt_id": i, "doc_id": d["id"], "fonte": d["fonte"],
                    "prompt_texto": C.truncar_bytes(" ".join(d["texto"].split()), args.bytes_prompt)} for i, d in enumerate(docs)]
    if args.rapido:
        prompts = prompts[:2]
        args.tokens_calm, args.tokens_pythia = 16, 16
    geracoes = []

    def registrar(braco, p, tok, ids, novos, seg):
        bruto = tok.decode(novos, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        juiz = C.truncar_bytes(C.normalizar_texto(bruto), args.bytes_juiz)
        geracoes.append({"braco": braco, **p, "prompt_tokens": len(ids), "tokens": novos, "texto_bruto": bruto,
                         "texto": juiz, "bytes_texto_bruto": len(bruto.encode("utf-8")), "segundos": seg,
                         **metricas(tok, novos, bruto)})

    # ---------------- CALM
    base = C.BaseCALM(dev)
    lc, _ = L3.carregar_pequeno(args.leitura_calm, dev, base)
    import g3_comum as G
    bracos_calm = {
        "calm_leitura_T1": lambda h: lc.amostrar(h.float() if dev == "cpu" else h),
        "calm_leitura_p09": lambda h: lc.amostrar(h.float() if dev == "cpu" else h, top_p=0.9),
        "calm_oficial_T1": lambda h: G.decodificar(base.modelo.ae_model, G.amostrar_z(base.modelo, h, 1)[:, 0])["argmax"],
    }
    for braco, fn in bracos_calm.items():
        for p in prompts:
            ids = ids_prompt(base.tok, p["prompt_texto"], C.BOS_LLAMA)
            set_seed(p["prompt_id"])
            t1 = time.time()
            novos = gerar_blocos(base, ids, args.tokens_calm // C.K, fn, dev)
            registrar(braco, p, base.tok, ids, novos, time.time() - t1)
        C.log(f"[{time.time() - t0:.0f}s] {braco}: {geracoes[-1]['texto'][:100]!r}")
    del base, lc
    gc.collect()
    if dev == "cuda":
        torch.cuda.empty_cache()
    # ---------------- Pythia
    base = C.BasePythia(dev)
    lp, _ = L3.carregar_pequeno(args.leitura_pythia, dev, base)
    for braco, tp in (("pythia_leitura_T1", None), ("pythia_leitura_p09", 0.9)):
        for p in prompts:
            ids = ids_prompt(base.tok, p["prompt_texto"], C.EOT_NEOX)
            set_seed(p["prompt_id"])
            t1 = time.time()
            novos = gerar_blocos(base, ids, args.tokens_pythia // C.K, lambda h: lp.amostrar(h, top_p=tp), dev)
            registrar(braco, p, base.tok, ids, novos, time.time() - t1)
        C.log(f"[{time.time() - t0:.0f}s] {braco}: {geracoes[-1]['texto'][:100]!r}")
    for braco, tp in (("pythia_T1", None), ("pythia_p09", 0.9)):
        for p in prompts:
            ids = ids_prompt(base.tok, p["prompt_texto"], C.EOT_NEOX)
            set_seed(p["prompt_id"])
            t1 = time.time()
            novos = gerar_ar(base.modelo, ids, args.tokens_pythia, tp, dev)
            registrar(braco, p, base.tok, ids, novos, time.time() - t1)
        C.log(f"[{time.time() - t0:.0f}s] {braco}: {geracoes[-1]['texto'][:100]!r}")

    # ---------------- cego + chave separada
    bracos = sorted({g["braco"] for g in geracoes})
    rng = random.Random(20261207)
    codigos = [f"B{i}" for i in range(1, len(bracos) + 1)]
    rng.shuffle(codigos)
    chave = dict(zip(codigos, bracos))
    inv = {v: k for k, v in chave.items()}
    cego = [{"prompt_id": g["prompt_id"], "prompt_texto": g["prompt_texto"], "codigo": inv[g["braco"]], "texto": g["texto"]}
            for g in geracoes]
    resumo = {}
    for b in bracos:
        gs = [g for g in geracoes if g["braco"] == b]
        resumo[b] = {k: sum(g[k] for g in gs) / len(gs) for k in ("repeticao_4gramas", "the_the_por_100_palavras",
                                                                     "bytes_texto_bruto", "segundos")}
    C.salvar_json(args.saida, {"versao": "v3_ancora_vocab", "meta": C.metadados("dec_geracao_v3 (âncora no vocabulário, Adendo 4): CALM+leitura, CALM oficial, Pythia+leitura, Pythia T=1 "
                                                   "(experimento decisivo)"),
                               "config": {**vars(args), "dispositivo": dev}, "conferencia_ineditos": ined["conferencia"],
                               "conferencia_prompts": info_prompts, "prompts": prompts, "resumo_por_braco": resumo, "geracoes": geracoes, "cego": cego,
                               "_chave": chave, "segundos": time.time() - t0})
    C.log(f"ok em {time.time() - t0:.0f}s; resumo {resumo}")


if __name__ == "__main__":
    main()
