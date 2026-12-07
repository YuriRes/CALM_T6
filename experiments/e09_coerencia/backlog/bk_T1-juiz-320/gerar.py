"""[backlog bk_T1-juiz-320] Cópia de rodada3/r3_G-T1-exato-referencia/gerar.py: --fonte (JSON do rodar.py --so-t1, campo
`prompt`), só T=1 puro, --sementes (na fila: 0 1 2 3), --so-puro, --dispositivo cuda, saída em --saida. Sem essas opções o protocolo é o mesmo.

r3_G-T1-exato-referencia (N0, CPU do Linux): Pythia-410m T=1 puro e top-p 0,9 nos 32 prompts do G-busca-x-modelo-v2.

top_k=0; T=1; top_p ∈ {1,0 (puro), 0,9}; 200 tokens novos (min=max, sem EOS precoce); sementes 0 e 1.
Entrada = campo `prompt` do r2_G-busca-x-modelo-v2_xl.json (128 tokens do CALM decodificados, sem BOS).
Saída: geracoes_pythia.json nesta pasta (ou _saida_teste com --rapido). Ver PLANO.md.
Uso: CALM_T6/.venv/bin/python gerar.py [--rapido] [--threads 6]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

AQUI = Path(__file__).resolve().parent
EXP = AQUI.parents[2]
os.environ.setdefault("HF_HOME", str(EXP.parent / "_dados" / "hf"))

import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from calm_t6.registro import metadados, salvar_json  # noqa: E402
from calm_t6.upstream import carregar_tokenizer  # noqa: E402

PYTHIA = "EleutherAI/pythia-410m"
FONTE = EXP / "_spark/calm-fila/r2_G-busca-x-modelo-v2_xl.json"
CONFIGS = {"pythia_T1_puro": {"temperature": 1.0, "top_p": 1.0}, "pythia_p09": {"temperature": 1.0, "top_p": 0.9}}


@torch.no_grad()
def gerar(m, tp, textos, cfg, semente, novos, dispositivo="cpu", lote=8):
    tp.padding_side = "left"
    tp.pad_token = tp.eos_token
    out_txt = []
    for i in range(0, len(textos), lote):
        enc = tp(textos[i:i + lote], return_tensors="pt", padding=True).to(dispositivo)
        torch.manual_seed(semente * 100003 + i)
        out = m.generate(**enc, do_sample=True, temperature=cfg["temperature"], top_p=cfg["top_p"], top_k=0,
                         max_new_tokens=novos, min_new_tokens=novos, pad_token_id=tp.eos_token_id)
        for j in range(out.shape[0]):
            out_txt.append(tp.decode(out[j, enc["input_ids"].shape[1]:], skip_special_tokens=True))
        print(f"  lote {i // lote + 1}: {out_txt[-1][:70]!r}", flush=True)
    return out_txt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rapido", action="store_true")
    ap.add_argument("--novos", type=int, default=200)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--dispositivo", default="cpu")
    ap.add_argument("--p09-so-semente-hash", action="store_true", help="top-p 0,9 só na semente sorteada por hash do prompt (a usada no par)")
    ap.add_argument("--saida", default=None)
    ap.add_argument("--fonte", default=str(FONTE), help="JSON com 'textos'[{prompt_id, documento, prompt}]")
    ap.add_argument("--sementes", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--so-puro", action="store_true", help="só pythia_T1_puro (sem top-p 0,9)")
    ap.add_argument("--lote", type=int, default=8)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    t0 = time.time()
    d = json.loads(Path(args.fonte).read_text())
    textos = d["textos"][:2] if args.rapido else d["textos"]
    novos = 16 if args.rapido else args.novos
    tc = carregar_tokenizer("m")
    tp = AutoTokenizer.from_pretrained(PYTHIA)
    m = AutoModelForCausalLM.from_pretrained(PYTHIA, torch_dtype=torch.float32).eval().to(args.dispositivo)
    gens = []
    import hashlib
    s_hash = lambda pid: int(hashlib.sha256(("calm-r3-julgamento-20261207|s-p09|" + str(pid)).encode()).hexdigest(), 16) % 2
    configs = {k: v for k, v in CONFIGS.items() if not (args.so_puro and k != "pythia_T1_puro")}
    for nome, cfg in configs.items():
        for s in args.sementes:
            print(f"{nome} semente {s}", flush=True)
            sel = [t for t in textos if not (nome == "pythia_p09" and args.p09_so_semente_hash and s_hash(t["prompt_id"]) != s)]
            if not sel:
                continue
            txt = gerar(m, tp, [t["prompt"] for t in sel], cfg, s + (20 if nome == "pythia_p09" else 0), novos, args.dispositivo, args.lote)
            for t, x in zip(sel, txt):
                ids = tc(x, add_special_tokens=False).input_ids
                gens.append({"prompt_id": t["prompt_id"], "documento": t["documento"], "condicao": nome, "semente": s,
                             "modelo": PYTHIA, "temperatura": cfg["temperature"], "top_p": cfg["top_p"], "top_k": 0,
                             "novos_tokens": novos, "texto": x, "n_palavras": len(x.split()),
                             "ids_calm_64": ids[:64], "texto_64_calm": tc.decode(ids[:64]), "valida": len(ids) >= 64})
    out_dir = AQUI / ("_saida_teste" if args.rapido else ".")
    out_dir.mkdir(exist_ok=True)
    salvar_json(Path(args.saida) if args.saida else out_dir / "geracoes_pythia.json", {
        "meta": metadados("r3 G-T1-exato-referencia: Pythia-410m T=1 puro e top-p 0,9 nos prompts do G-busca-v2",
                          id="bk_T1-juiz-320_pythia", modelo=PYTHIA, commit_hf=getattr(m.config, "_commit_hash", None),
                          segundos=time.time() - t0),
        "config": {"fonte_prompts": str(args.fonte), "configs": configs, "top_k": 0, "sementes": args.sementes,
                   "semente_torch": "manual_seed(s' * 100003 + i_lote), s' = s (puro) ou s + 20 (p09)", "novos_tokens": novos,
                   "min_new_tokens": novos, "dispositivo": args.dispositivo + " fp32", "lote": args.lote,
                   "sha256_lista_fonte": d.get("config", {}).get("sha256_lista"),
                   "p09_so_semente_hash": args.p09_so_semente_hash,
                   "retokenizacao": "tokenizador do CALM, add_special_tokens=False; ids_calm_64 = 64 primeiros"},
        "geracoes": gens})
    print(f"pronto ({time.time() - t0:.0f}s); válidas {sum(g['valida'] for g in gens)}/{len(gens)}")


if __name__ == "__main__":
    main()
