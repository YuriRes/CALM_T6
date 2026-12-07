"""E-kvcache-vs-forward (rodada 1, N1): o h do generate() (KV cache) é o mesmo do forward completo (BrierLM)?

5 prompts do E8 × 4 continuações, 64 tokens pelo generate() OFICIAL com T = 1/2, N = 2000 (calm_t6.temperatura,
semente 0, autocast bf16, como o E8). O h que a cabeça recebeu dentro do generate() (caminho com cache) é
capturado por um gancho em temperature_sampling. Ele é comparado com o h do forward completo
(calm_t6.brier.estados_ocultos) sobre prompt + 64 tokens. Segundo eixo: fp32 puro (generate oficial refeito em
fp32 forçando os mesmos blocos; forward completo em fp32). Depois, com o MESMO ruído da cabeça (N = 2000 por
passo), decodifica as amostras dos dois caminhos e mede a concordância dos blocos.
Se o erro relativo passar de 5e-2 (ou com --forcar-sem-cache), refaz a geração SEM cache (5 prompts × 2
sementes) e compara a fração do bloco mais votado com a geração oficial. Ver PLANO.md.
Uso: python3 rodar.py --saida X.json [--modelo m] [--rapido]
"""
from __future__ import annotations

import argparse
import json
import time
import types
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from transformers import set_seed

from calm_t6.brier import decodificar_argmax, estados_ocultos
from calm_t6.paths import WIKITEXT_TESTE
from calm_t6.registro import metadados, salvar_json
from calm_t6.temperatura import temperatura_em_lote
from calm_t6.upstream import carregar_calm, carregar_tokenizer, revisao_checkpoint

K = 4
PROMPTS_LIVRES = ["Supervised learning is the machine learning task of",
                  "The city of Goiânia, in central Brazil, is known for"]   # os mesmos do E1c/E8


def prompts_wikitext(n=3, palavras=60):
    """Igual ao E8 (experiments/e08_n_extremo/gerar.py)."""
    documentos = [json.loads(l)["text"] for l in WIKITEXT_TESTE.read_text(encoding="utf-8").splitlines()]
    escolhidos = documentos[:: max(1, len(documentos) // n)][:n]
    return [" ".join(doc.split()[:palavras]) for doc in escolhidos]


@torch.no_grad()
def amostrar_cabeca(cabeca, h, ruido):
    ne = cabeca.norm_noise(cabeca.noise_embd(ruido))
    hs = cabeca.norm_hidden(cabeca.hidden_embd(h)).unsqueeze(1).expand(-1, ruido.shape[1], -1)
    for bloco in cabeca.mlp_blocks:
        ne = bloco(ne, hs)
    return cabeca.final_layer(ne)


SEM_AUTOCAST = False   # --sem-autocast: só para teste em CPU (bf16 em CPU é lentíssimo); nunca na Spark


def ctx(dev, bf16):
    if SEM_AUTOCAST:
        return torch.autocast(device_type=dev, enabled=False)
    return torch.autocast(device_type=dev, dtype=torch.bfloat16) if bf16 else torch.autocast(device_type=dev, enabled=False)


@torch.no_grad()
def generate_com_gancho(modelo, ids, novos, escolher, bf16, dev):
    """generate() oficial; `escolher(h, passo)` devolve os blocos. Devolve (saída, lista de h por passo)."""
    hs = []

    def amostragem(self, h, temperature=None, num_samples=None):
        hs.append(h.detach().float().clone())
        return escolher(h, len(hs) - 1)

    original = modelo.temperature_sampling
    modelo.temperature_sampling = types.MethodType(amostragem, modelo)
    try:
        with ctx(dev, bf16):
            saida = modelo.generate(ids, max_length=ids.shape[1] + novos, temperature=0.5)
    finally:
        modelo.temperature_sampling = original
    return saida, torch.stack(hs)                     # (passos, B, H)


@torch.no_grad()
def gerar_sem_cache(modelo, ids, novos, n_amostras, inv_temp, semente, bf16, dev, pc, pd):
    """Mesma regra, mas cada passo refaz o forward completo da sequência inteira (sem KV cache)."""
    set_seed(semente)
    diag = []
    seq = ids
    for _ in range(novos // K):
        with ctx(dev, bf16):
            nb = seq.shape[1] // K
            emb = modelo.embed_proj(modelo.transformer.embed_tokens(seq).reshape(seq.shape[0], nb, -1))
            h = modelo.transformer(inputs_embeds=emb, use_cache=False)[0][:, -1]
            blocos, infos = temperatura_em_lote(modelo, h, inv_temp, n_amostras, pc, pd)
        diag.extend(infos)
        seq = torch.cat([seq, blocos], 1)
    return seq, diag


def bootstrap_media(x, n=10000, semente=0):
    x = np.asarray(x, dtype=float)
    m = x[np.random.default_rng(semente).integers(0, len(x), size=(n, len(x)))].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", default="m")
    ap.add_argument("--saida", required=True)
    ap.add_argument("--rapido", action="store_true", help="teste: 1 prompt, 2 continuações, N = 100, 16 tokens")
    ap.add_argument("--continuacoes", type=int, default=4)
    ap.add_argument("--novos", type=int, default=64)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--inv-temp", type=int, default=2)
    ap.add_argument("--semente", type=int, default=0)
    ap.add_argument("--pedaco-cabeca", type=int, default=1000)
    ap.add_argument("--pedaco-dec", type=int, default=1024)
    ap.add_argument("--forcar-sem-cache", action="store_true")
    ap.add_argument("--sem-autocast", action="store_true", help="só teste em CPU: desliga o autocast bf16")
    args = ap.parse_args()
    global SEM_AUTOCAST
    SEM_AUTOCAST = args.sem_autocast
    if args.rapido:
        args.continuacoes, args.n, args.novos, args.pedaco_dec, args.pedaco_cabeca = 2, 100, 16, 128, 100
    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = carregar_tokenizer(args.modelo)
    modelo = carregar_calm(args.modelo, device=dev)
    cab, ae = modelo.generative_head, modelo.ae_model
    prompts = prompts_wikitext() + PROMPTS_LIVRES
    if args.rapido:
        prompts = prompts[3:4]
    passos = args.novos // K
    g_ruido = torch.Generator(device=dev).manual_seed(4242)
    ruido = torch.rand((passos, args.n, cab.noise_size), generator=g_ruido, device=dev) - 0.5

    linhas, textos, diag_oficial = [], [], []
    for ip, texto in enumerate(prompts):
        ids = tok(texto, return_tensors="pt").input_ids
        Lp = ids.shape[1] - ids.shape[1] % K
        ids = ids[:, :Lp].repeat(args.continuacoes, 1).to(dev)
        diag = []

        def escolher_oficial(h, passo):
            blocos, infos = temperatura_em_lote(modelo, h, args.inv_temp, args.n, args.pedaco_cabeca, args.pedaco_dec)
            diag.extend(infos)
            return blocos

        set_seed(args.semente)
        seq, h_cache = {}, {}
        seq_bf16, h_cache["bf16"] = generate_com_gancho(modelo, ids, args.novos, escolher_oficial, True, dev)
        diag_oficial += [dict(x, prompt=ip) for x in diag]
        gerado = seq_bf16[:, Lp:Lp + args.novos]
        completo = gerado.shape[1] == args.novos and bool((gerado != modelo.padding_idx).all())
        seq_tf = torch.cat([ids, gerado], 1)
        forcar = lambda h, passo: gerado[:, K * passo:K * passo + K]
        _, h_cache["fp32"] = generate_com_gancho(modelo, ids, args.novos, forcar, False, dev)
        h_full = {}
        for prec, bf in (("bf16", True), ("fp32", False)):
            with torch.no_grad(), ctx(dev, bf):
                hf = estados_ocultos(modelo, seq_tf).float()                     # (B, nb-1, H)
            h_full[prec] = hf[:, Lp // K - 1: Lp // K - 1 + passos].transpose(0, 1)   # (passos, B, H)
        for c in range(args.continuacoes):
            tokens = gerado[c].tolist()
            textos.append({"prompt_id": ip, "prompt": tok.decode(ids[0], skip_special_tokens=True), "continuacao": c,
                           "texto": tok.decode([t for t in tokens if t != modelo.padding_idx], skip_special_tokens=True),
                           "tokens": tokens, "completa": completo})
        for prec, bf in (("bf16", True), ("fp32", False)):
            hc, hf = h_cache[prec], h_full[prec]
            n_passos = min(hc.shape[0], hf.shape[0])
            rel = ((hc[:n_passos] - hf[:n_passos]).norm(dim=-1) / hf[:n_passos].norm(dim=-1))      # (passos, B)
            outro = "fp32" if prec == "bf16" else "bf16"
            rel_prec = ((h_full[prec][:n_passos] - h_full[outro][:n_passos]).norm(dim=-1) / h_full["fp32"][:n_passos].norm(dim=-1))
            for c in range(args.continuacoes):
                for t in range(n_passos):
                    with torch.no_grad(), ctx(dev, bf):
                        zc = amostrar_cabeca(cab, hc[t, c][None], ruido[t][None])[0]
                        zf = amostrar_cabeca(cab, hf[t, c][None], ruido[t][None])[0]
                        bc = decodificar_argmax(ae, zc, args.pedaco_dec)
                        bfu = decodificar_argmax(ae, zf, args.pedaco_dec)
                    cc = Counter(map(tuple, bc.tolist()))
                    cf = Counter(map(tuple, bfu.tolist()))
                    topc, topf = cc.most_common(1)[0], cf.most_common(1)[0]
                    linhas.append({"prompt": ip, "continuacao": c, "passo": t + 1, "precisao": prec,
                                   "erro_rel_h": float(rel[t, c]), "erro_rel_bf16_vs_fp32_forward": float(rel_prec[t, c]),
                                   "frac_amostras_bloco_igual": float((bc == bfu).all(-1).float().mean()),
                                   "top1_igual": topc[0] == topf[0],
                                   "frac_top_cache": topc[1] / args.n, "frac_top_full": topf[1] / args.n})
        print(f"prompt {ip + 1}/{len(prompts)} ({time.time() - t0:.0f}s)", flush=True)

    # ---------------- análise ----------------
    resumo = {}
    for prec in ("bf16", "fp32"):
        ls = [l for l in linhas if l["precisao"] == prec]
        por_passo = []
        for t in range(1, passos + 1):
            lt = [l for l in ls if l["passo"] == t]
            if lt:
                por_passo.append({"passo": t, "erro_rel_max": max(l["erro_rel_h"] for l in lt),
                                  "erro_rel_media": float(np.mean([l["erro_rel_h"] for l in lt])),
                                  "frac_amostras_bloco_igual": float(np.mean([l["frac_amostras_bloco_igual"] for l in lt])),
                                  "top1_igual": float(np.mean([l["top1_igual"] for l in lt]))})
        err = np.array([p["erro_rel_media"] for p in por_passo])
        resumo[prec] = {"erro_rel_max_global": max(l["erro_rel_h"] for l in ls),
                        "erro_rel_mediana": float(np.median([l["erro_rel_h"] for l in ls])),
                        "inclinacao_erro_medio_por_passo": float(np.polyfit(np.arange(len(err)), err, 1)[0]) if len(err) > 1 else None,
                        "frac_amostras_bloco_igual": float(np.mean([l["frac_amostras_bloco_igual"] for l in ls])),
                        "top1_igual": float(np.mean([l["top1_igual"] for l in ls])),
                        "frac_top_cache_mediana": float(np.median([l["frac_top_cache"] for l in ls])),
                        "frac_top_full_mediana": float(np.median([l["frac_top_full"] for l in ls])),
                        "erro_rel_bf16_vs_fp32_forward_mediana": float(np.median([l["erro_rel_bf16_vs_fp32_forward"] for l in ls])),
                        "por_passo": por_passo}
    pior = max(resumo["bf16"]["erro_rel_max_global"], resumo["fp32"]["erro_rel_max_global"])
    resumo["veredito"] = ("bug (erro > 5e-2)" if pior > 5e-2 else
                          "nula confirmada (erro < 1e-2)" if pior < 1e-2 else "intermediário (1e-2 a 5e-2)")
    resumo["previsao_nula_top1_99"] = bool(min(resumo["bf16"]["top1_igual"], resumo["fp32"]["top1_igual"]) >= 0.99)

    sem_cache = None
    if pior > 5e-2 or args.forcar_sem_cache:
        pares = []
        for ip, texto in enumerate(prompts):
            ids = tok(texto, return_tensors="pt").input_ids
            Lp = ids.shape[1] - ids.shape[1] % K
            ids = ids[:, :Lp].to(dev)
            for s in (0, 1):
                d_com = []

                def esc(h, passo, _d=d_com):
                    b, inf = temperatura_em_lote(modelo, h, args.inv_temp, args.n, args.pedaco_cabeca, args.pedaco_dec)
                    _d.extend(inf)
                    return b
                set_seed(s)
                s_com, _ = generate_com_gancho(modelo, ids, args.novos, esc, True, dev)
                s_sem, d_sem = gerar_sem_cache(modelo, ids, args.novos, args.n, args.inv_temp, s, True, dev,
                                               args.pedaco_cabeca, args.pedaco_dec)
                fc = float(np.median([x["fracao_bloco_mais_votado"] for x in d_com]))
                fs = float(np.median([x["fracao_bloco_mais_votado"] for x in d_sem]))
                pares.append({"prompt": ip, "semente": s, "frac_top_com_cache": fc, "frac_top_sem_cache": fs,
                              "texto_com_cache": tok.decode(s_com[0, Lp:], skip_special_tokens=True),
                              "texto_sem_cache": tok.decode(s_sem[0, Lp:], skip_special_tokens=True)})
        dif = [p["frac_top_sem_cache"] - p["frac_top_com_cache"] for p in pares]
        sem_cache = {"pares": pares, "dif_media": float(np.mean(dif)), "ic95": bootstrap_media(dif),
                     "razao_media": float(np.mean([p["frac_top_sem_cache"] for p in pares]) /
                                          max(np.mean([p["frac_top_com_cache"] for p in pares]), 1e-12))}
        resumo["sem_cache"] = {k: v for k, v in sem_cache.items() if k != "pares"}
    resumo["diag_geracao_oficial"] = {
        "fracao_bloco_mais_votado_mediana": float(np.median([x["fracao_bloco_mais_votado"] for x in diag_oficial if x])) if any(diag_oficial) else None,
        "fallback_total": float(np.mean([x["fallback_total"] for x in diag_oficial if x])) if any(diag_oficial) else None}
    resumo["segundos_total"] = time.time() - t0
    print(json.dumps({k: (v if k not in ("bf16", "fp32") else {a: b for a, b in v.items() if a != "por_passo"})
                      for k, v in resumo.items()}, indent=1), flush=True)
    salvar_json(Path(args.saida), {
        "meta": metadados("r1 E-kvcache-vs-forward: h do generate() com cache vs forward completo",
                          revisao_hf={"modelo": revisao_checkpoint(args.modelo), "autoencoder": revisao_checkpoint("autoencoder")},
                          dispositivo=dev, segundos_total=time.time() - t0,
                          pico_memoria_gpu_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2) if dev == "cuda" else None),
        "config": {**vars(args), "prompts": prompts,
                   "caminho_cache": "h capturado dentro do generate() oficial (gancho em temperature_sampling)",
                   "caminho_full": "calm_t6.brier.estados_ocultos(prompt + 64 tokens gerados)",
                   "fp32": "generate oficial refeito sem autocast, forçando os mesmos blocos; forward completo sem autocast",
                   "ruido": "torch.rand(16, N, 64) − 0.5, semente 4242, o mesmo nos dois caminhos",
                   "erro_rel": "||h_cache − h_full|| / ||h_full|| por linha e passo"},
        "resumo": resumo, "por_passo_continuacao": linhas, "textos": textos,
        "sem_cache_pares": sem_cache["pares"] if sem_cache else None})
    print("salvo em", args.saida, f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
