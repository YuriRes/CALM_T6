"""v7 (Adendo 9): geração com a leitura de decoder pré-treinado sobre o h do CALM-M, para o juiz cego.

Mesmos 64 prompts (prompts.json congelado), mesmas sementes (semente = prompt_id), mesmo corte do prompt, mesmo número de
tokens (96 = 24 blocos) e mesma truncagem (400 bytes, fronteira de palavra) do gerar_v3. Funções `ids_prompt`, `metricas`
e `gerar_blocos` importadas de gerar_v3.py sem alteração. Braços novos:
  calm_leitura7_T1   backbone do CALM-M (KV cache) + leitura v7 amostrando x1..x4 a T=1; o bloco volta pelo caminho oficial
  calm_leitura7_p09  o mesmo, com top-p 0,9 por token
Os braços calm_oficial_T1 e pythia_T1 são reaproveitados de dec_geracao_v3.json pelo orquestrador (mesmo prompt_id).
Saída: geracoes (com braço), cego (códigos sorteados) e "_chave" separada.
Uso: python3 gerar_v7.py --ineditos .../textos.jsonl --leitura-calm "$SAIDA/dec_leit7_calm.pt" --saida "$SAIDA/dec_geracao_v7.json"
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

from transformers import set_seed

sys.path.insert(0, str(Path(__file__).resolve().parent))
import comum as C  # noqa: E402
import gerar_v3 as G3  # noqa: E402  (ids_prompt, metricas, gerar_blocos)
import leitura_v7 as L7  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ineditos", required=True)
    ap.add_argument("--manifesto", default=None)
    ap.add_argument("--prompts", default=None, help="prompts.json do dec_ineditos (padrão: ao lado do --ineditos, se existir)")
    ap.add_argument("--leitura-calm", required=True)
    ap.add_argument("--qual", default="melhor", choices=["melhor", "final"])
    ap.add_argument("--modelo-calm", default="m", choices=["m", "l", "xl"], help="(complemento 6) checkpoint do CALM (backbone)")
    ap.add_argument("--saida", required=True)
    ap.add_argument("--bytes-prompt", type=int, default=240)
    ap.add_argument("--tokens-calm", type=int, default=96)
    ap.add_argument("--bytes-juiz", type=int, default=400)
    ap.add_argument("--rapido", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    dev = C.dispositivo()
    ined = C.carregar_ineditos(args.ineditos, args.manifesto, *((4, 1) if args.rapido else (64, 16)))
    arq_p = Path(args.prompts) if args.prompts else Path(args.ineditos).parent / "prompts.json"
    info_prompts = None
    if arq_p.exists():   # prompts congelados pelo dec_ineditos (semente = int(prompt_id[1:])), como no gerar_v3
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
        args.tokens_calm = 16
    geracoes = []

    def registrar(braco, p, tok, ids, novos, seg):
        bruto = tok.decode(novos, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        juiz = C.truncar_bytes(C.normalizar_texto(bruto), args.bytes_juiz)
        geracoes.append({"braco": braco, **p, "prompt_tokens": len(ids), "tokens": novos, "texto_bruto": bruto,
                         "texto": juiz, "bytes_texto_bruto": len(bruto.encode("utf-8")), "segundos": seg,
                         **G3.metricas(tok, novos, bruto)})

    base = C.BaseCALM(dev, args.modelo_calm)
    base.descartar_cabeca()
    lc, d_lc = L7.carregar_pequeno(args.leitura_calm, dev, args.qual)
    assert d_lc.get("braco") == L7.BRACO_DO_MODELO[args.modelo_calm], (d_lc.get("braco"), args.modelo_calm)
    bracos_calm = {"calm_leitura7_T1": lambda h: lc.amostrar(h),
                   "calm_leitura7_p09": lambda h: lc.amostrar(h, top_p=0.9)}
    for braco, fn in bracos_calm.items():
        for p in prompts:
            ids = G3.ids_prompt(base.tok, p["prompt_texto"], C.BOS_LLAMA)
            set_seed(p["prompt_id"])
            t1 = time.time()
            novos = G3.gerar_blocos(base, ids, args.tokens_calm // C.K, fn, dev)
            registrar(braco, p, base.tok, ids, novos, time.time() - t1)
        C.log(f"[{time.time() - t0:.0f}s] {braco}: {geracoes[-1]['texto'][:100]!r}")

    # ---------------- cego + chave separada (códigos próprios da v7: não colidem com os B1..B7 da v3)
    bracos = sorted({g["braco"] for g in geracoes})
    rng = random.Random(20261208)
    codigos = [f"V{i}" for i in range(1, len(bracos) + 1)]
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
    C.salvar_json(args.saida, {"versao": "v7_decoder_pretreinado",
                               "meta": C.metadados("dec_geracao_v7 (Adendo 9): CALM-M + leitura v7 (Llama-3.2-1B + LoRA + prefixo de h), T=1 e top-p 0,9"),
                               "config": {**vars(args), "dispositivo": dev}, "conferencia_ineditos": ined["conferencia"],
                               "conferencia_prompts": info_prompts,
                               "leitura": {"arquivo": Path(args.leitura_calm).name, "config": d_lc["config"], "parada": d_lc.get("parada"),
                                           "ponto": {k: d_lc[args.qual][k] for k in ("passo", "bits_media", "bits_por_posicao")}},
                               "reaproveitar_da_v3": ["calm_oficial_T1", "pythia_T1"],
                               "prompts": prompts, "resumo_por_braco": resumo, "geracoes": geracoes, "cego": cego,
                               "_chave": chave, "segundos": time.time() - t0})
    C.log(f"ok em {time.time() - t0:.0f}s; resumo {resumo}")


if __name__ == "__main__":
    main()
