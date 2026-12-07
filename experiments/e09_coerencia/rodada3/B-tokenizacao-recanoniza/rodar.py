"""r3_B-tokenizacao-recanoniza, estágio 2 (N1, Spark, CALM-M): recanonizar a continuação antes de realimentar.

Braços (todos com CRN de ger_comum, laço sem cache KV, oficial T=1/2 N=2000, pesos fp32 + autocast bf16 como no laço):
  oficial      sementes S          (contexto = ids gerados, como o generate oficial)
  recanoniza   sementes S          (após cada passo, continuação := encode(decode(continuação)) se o comprimento muda ≡ 0 mod 4)
  oficial_nulo sementes S+100      (controle nulo semente×semente, pareado com oficial pela 'par_semente')
Pares para o juiz cego: recanoniza×oficial e oficial_nulo×oficial (A/B por hash do par_id). Ver PLANO.md.
Uso: python3 rodar.py --modelo m --saida X.json [--rapido] [--sem-ppl]
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import torch

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import g3_comum as G  # noqa: E402
import ger_comum as C  # noqa: E402
from analisar import blocos_nc, nao_canonicos  # noqa: E402
from prompts_r3 import prompts_r3  # noqa: E402

from calm_t6.registro import metadados, salvar_json  # noqa: E402
from calm_t6.upstream import carregar_calm, carregar_tokenizer, revisao_checkpoint  # noqa: E402

K = 4


def pares_hash(geracoes, a, b):
    idx = {(g["condicao"], g["prompt_id"], g["par_semente"]): g for g in geracoes}
    out = []
    for (c, pid, ps), g in sorted(idx.items()):
        if c != a or (b, pid, ps) not in idx:
            continue
        o = idx[(b, pid, ps)]
        pid_par = f"{a}|{b}|{pid}|{ps}"
        trocar = hashlib.sha256(pid_par.encode()).digest()[0] % 2 == 1
        x, y = (o, g) if trocar else (g, o)
        out.append({"par_id": pid_par, "prompt": g["prompt_texto"], "texto_A": x["texto"], "texto_B": y["texto"],
                    "identicos": x["texto"] == y["texto"], "gabarito": {"A": x["condicao"], "B": y["condicao"]}})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", default="m")
    ap.add_argument("--saida", required=True)
    ap.add_argument("--sementes", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--prompts", type=int, default=30)
    ap.add_argument("--novos-tokens", type=int, default=128)
    ap.add_argument("--n-amostras", type=int, default=2000)
    ap.add_argument("--inv-temp", type=int, default=2)
    ap.add_argument("--sem-autocast", action="store_true")
    ap.add_argument("--rapido", action="store_true", help="3 prompts, 1 semente, 16 tokens, N=200")
    ap.add_argument("--sem-ppl", action="store_true")
    a = ap.parse_args()
    if a.rapido:
        a.prompts, a.sementes, a.novos_tokens, a.n_amostras = 3, [0], 16, 200
    t0 = time.time()
    dev = G.dispositivo()
    tok = carregar_tokenizer(a.modelo)
    modelo = carregar_calm(a.modelo, dtype=torch.float32, device=dev)
    prompts = prompts_r3(tok, a.prompts)
    nb = a.novos_tokens // K
    bracos = [("oficial", s, s, False) for s in a.sementes] + [("recanoniza", s, s, True) for s in a.sementes] + \
             [("oficial_nulo", s + 100, s, False) for s in a.sementes]
    geracoes, passos, tempos = [], [], {}
    for cond, sem, par_sem, rec in bracos:
        fonte = C.Fonte(True, sem)
        fonte.iniciar()
        conts, regs, trocas, seg = C.gerar(modelo, prompts, nb, C.fazer_passo(modelo, a.inv_temp, a.n_amostras, fonte), dev,
                                          not a.sem_autocast, tok=tok, recanoniza=rec)
        tempos[f"{cond}_s{sem}"] = seg
        for i, (p, toks) in enumerate(zip(prompts, conts)):
            txt = G.texto_de(tok, toks)
            m, _, _ = nao_canonicos(tok, toks)
            tr = [t[i] for t in trocas] if rec else []
            geracoes.append({"condicao": cond, "prompt_id": p["prompt_id"], "documento": p["documento"], "semente": sem,
                             "par_semente": par_sem, "continuacao": 0, "prompt_texto": p["prompt_texto"], "tokens": toks,
                             "texto": txt, "repeticao_4gramas": G.repeticao_4gramas(toks),
                             "the_the_por_100_palavras": G.the_the_por_100(txt),
                             "nc_por_100_blocos_final": 100 * float(blocos_nc(m).mean()) if len(toks) >= K else None,
                             "passos_precisa_troca": sum(t["precisa"] for t in tr), "passos_troca_aplicada": sum(t["aplicada"] for t in tr)})
            for pi, info in enumerate(regs):
                passos.append({"condicao": cond, "prompt_id": p["prompt_id"], "semente": sem, "passo": pi, **regs[pi][i],
                               **({"troca": trocas[pi][i]} if rec else {})})
        print(f"{cond:12s} s{sem}: {seg:6.1f}s | {geracoes[-1]['texto'][:70]!r}", flush=True)
    t_calm = time.time() - t0
    pico = round(torch.cuda.max_memory_allocated() / 1e9, 2) if dev == "cuda" else None
    del modelo
    if dev == "cuda":
        torch.cuda.empty_cache()
    juiz = None if a.sem_ppl else G.preencher_ppl(geracoes, dev)
    for g in geracoes:
        if g.get("ppl_gpt2") and g["ppl_gpt2"] == g["ppl_gpt2"]:
            g["log_ppl_gpt2"] = float(np.log(g["ppl_gpt2"]))
    ch = ("prompt_id", "par_semente", "continuacao")
    rec = [g for g in geracoes if g["condicao"] == "recanoniza"]
    precisa = sum(g["passos_precisa_troca"] for g in rec)
    aplic = sum(g["passos_troca_aplicada"] for g in rec)
    resumo = {"por_condicao": {}, "pareado": {}, "troca": {
        "passos_total": len(rec) * nb, "passos_que_precisam": precisa, "passos_aplicados": aplic,
        "fracao_aplicavel_entre_os_que_precisam": aplic / precisa if precisa else None,
        "fracao_passos_que_precisam": precisa / max(len(rec) * nb, 1),
        "guarda_aplicavel_ge_70pc": (aplic / precisa >= 0.70) if precisa else None}}
    for c in ("oficial", "recanoniza", "oficial_nulo"):
        gs = [g for g in geracoes if g["condicao"] == c]
        ps = [p for p in passos if p["condicao"] == c]
        resumo["por_condicao"][c] = {
            "n": len(gs), "rep4": float(np.mean([g["repeticao_4gramas"] for g in gs])),
            "nc_por_100_final": float(np.mean([g["nc_por_100_blocos_final"] for g in gs])),
            "ppl_gpt2_geo": float(np.exp(np.nanmean([g["log_ppl_gpt2"] for g in gs]))) if not a.sem_ppl else None,
            "fallback": float(np.mean([p["fallback_total"] for p in ps])),
            "fracao_bloco_mais_votado_mediana": float(np.median([p["fracao_bloco_mais_votado"] for p in ps]))}
    for c in ("recanoniza", "oficial_nulo"):
        par = {m: G.diferencas_pareadas(geracoes, m, c, "oficial", chave=ch)
               for m in ("repeticao_4gramas", "the_the_por_100_palavras", "nc_por_100_blocos_final") + (() if a.sem_ppl else ("log_ppl_gpt2",))}
        if not a.sem_ppl:
            cl = par["log_ppl_gpt2"]["por_prompt_cluster"]
            par["razao_ppl_pareada"] = {"razao": float(np.exp(cl["media"])), "ic95": [float(np.exp(x)) for x in cl["ic95"]]} if cl["media"] is not None else None
            par["guarda_ppl_le_1_3x"] = par["razao_ppl_pareada"] is not None and par["razao_ppl_pareada"]["razao"] <= 1.3
        par["textos_identicos"] = int(sum(1 for g in geracoes if g["condicao"] == c and any(
            o["condicao"] == "oficial" and o["prompt_id"] == g["prompt_id"] and o["par_semente"] == g["par_semente"] and o["texto"] == g["texto"] for o in geracoes)))
        resumo["pareado"][f"{c}-oficial"] = par
    resumo["previsao_registrada"] = ("juiz: preferência pela recanonização 50–58% em pares com coerência ≥2 (sintoma); causal só se ≥60% "
                                     "com Wilson excluindo 50%. Guardas: troca aplicável ≥70% dos passos que precisam; ppl GPT-2 ≤1,3×.")
    pares = {"recanoniza_vs_oficial": pares_hash(geracoes, "recanoniza", "oficial"),
             "oficial_nulo_vs_oficial": pares_hash(geracoes, "oficial_nulo", "oficial")}
    cfg = {**vars(a), "n_blocos": nb, "prompts": [{k: p[k] for k in ("prompt_id", "documento", "prompt_texto")} for p in prompts],
           "ruido": "CRN: torch.Generator CPU por sha256(semente, prompt, passo); escolha random.Random(sha256(..., 'escolha'))",
           "laco": "sem cache KV (forward completo por passo, agrupado por comprimento)",
           "calculo": "pesos fp32" + ("" if a.sem_autocast else " + autocast bf16"),
           "recanonizacao": "encode(decode(cont, clean_up_tokenization_spaces=False), sem especiais); troca só se Δlen ≡ 0 mod 4"}
    meta = metadados("r3_B-tokenizacao-recanoniza estágio 2 (N1)", id="r3_B-tokenizacao-recanoniza",
                     revisao_hf={"modelo": revisao_checkpoint(a.modelo), "autoencoder": revisao_checkpoint("autoencoder")},
                     juiz_ppl=juiz, dispositivo=dev, segundos_calm=t_calm, segundos_por_braco=tempos,
                     segundos_total=time.time() - t0, pico_memoria_gpu_gb=pico)
    salvar_json(Path(a.saida), {"meta": meta, "config": cfg, "resumo": resumo, "geracoes": geracoes,
                                "humanos": [{"prompt_id": p["prompt_id"], "texto": p["humano_texto"]} for p in prompts],
                                "passos": passos, "pares_juiz": pares})
    print({c: {k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()} for c, r in resumo["por_condicao"].items()})
    print("troca:", resumo["troca"])
    print("salvo em", a.saida, f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
