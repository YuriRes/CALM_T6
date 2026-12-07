"""r5_D-busca-vs-pythia — Pythia-410m T=1 puro nos 5 prompts do E8 (N0, CPU do Linux).

Mesmos prompts (campo `prompt_efetivo` do E8, idêntico em M/L/XL), as mesmas unidades (semente ∈ {0,1} × continuação ∈ {0..3}):
40 continuações de 96 tokens Pythia, T=1, top_p=1, top_k=0, min=max (sem EOS precoce), fp32 na CPU. Semente torch por unidade:
manual_seed(1000 + índice do prompt) e as 8 unidades saem de um só generate (linha r → semente r//4, continuação r%4). Configuração igual à do r3_G-T1-exato-referencia.
Uso: CALM_T6/.venv/bin/python gerar_pythia.py [--rapido] [--threads 8]
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

AQUI = Path(__file__).resolve().parent
EXP = AQUI.parents[2]
os.environ.setdefault("HF_HOME", str(EXP.parent / "_dados" / "hf"))

import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from calm_t6.registro import metadados, salvar_json  # noqa: E402

PYTHIA = "EleutherAI/pythia-410m"
E8 = EXP / "_spark/calm-fila/e8_xl_fp32.json"


def prompts_e8():
    vistos = []
    for g in json.loads(E8.read_text())["geracoes"]:
        if g["prompt_efetivo"] not in [p for p, _ in vistos]:
            vistos.append((g["prompt_efetivo"], g["origem"]))
    return vistos


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rapido", action="store_true")
    ap.add_argument("--novos", type=int, default=96)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--saida", default=str(AQUI / "geracoes_pythia_e8.json"))
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    t0 = time.time()
    tp = AutoTokenizer.from_pretrained(PYTHIA)
    m = AutoModelForCausalLM.from_pretrained(PYTHIA, torch_dtype=torch.float32).eval()
    ps = prompts_e8()
    novos = 8 if a.rapido else a.novos
    gens = []
    for ip, (p, origem) in enumerate(ps[:2] if a.rapido else ps):
        enc = tp(p, return_tensors="pt")
        torch.manual_seed(1000 + ip)                    # (impl.) 8 amostras por prompt num só generate (CPU saturada)
        out = m.generate(**enc, do_sample=True, temperature=1.0, top_p=1.0, top_k=0, max_new_tokens=novos,
                         min_new_tokens=novos, pad_token_id=tp.eos_token_id, num_return_sequences=8)
        for r in range(8):
            s, c = divmod(r, 4)
            x = tp.decode(out[r, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            gens.append({"prompt_idx": ip, "prompt_efetivo": p, "origem": origem, "semente": s, "continuacao": c,
                         "condicao": "pythia410m_T1", "texto": x, "n_palavras": len(x.split())})
        print(f"[{time.time() - t0:5.0f}s] prompt {ip}: {gens[-1]['texto'][:80]!r}", flush=True)
    salvar_json(Path(a.saida), {
        "meta": metadados("r5 D-busca-vs-pythia: Pythia-410m T=1 puro nos prompts do E8", modelo=PYTHIA,
                          commit_hf=getattr(m.config, "_commit_hash", None), segundos_total=time.time() - t0, dispositivo="cpu"),
        "config": {"fonte_prompts": str(E8), "novos_tokens": novos, "temperatura": 1.0, "top_p": 1.0, "top_k": 0,
                   "semente_torch": "manual_seed(1000 + idx_prompt); 8 amostras por generate (num_return_sequences); linha r -> semente r//4, continuação r%4", "rapido": a.rapido},
        "geracoes": gens})
    print("salvo", a.saida, len(gens))


if __name__ == "__main__":
    main()
