"""[backlog bk_T1-juiz-320] Cópia de rodada2/G-busca-x-modelo-v2/rodar.py com o modo --so-t1 (ver main_so_t1 e LEIAME.md).
Sem --so-t1 o comportamento é o do original.

G-busca-x-modelo-v2 (rodada 2, N2): humano − T=1 com estimador Rao-Blackwell, em M/L/XL.

Prompts: documentos 0, 3, ..., 57 do WikiText-103 teste (os 20 da rodada 1), depois 1, 4, 7, ... e 2, 5, ...
(o teste tem só 60 documentos), todos com >= 192 tokens; 128 tokens
de contexto SEM BOS (como a rodada 1: o tokenizador do CALM não põe BOS; a rodada 1 dizia 'com BOS' por engano). Continuações de 64 tokens (16 blocos) no MESMO contexto:
  humano, T1_s0, T1_s1, T1_s2 (T=1 da própria escala, generate() oficial, sementes 0/1/2), embaralhado
  (blocos humanos permutados, permutação fixa), pythia_T05 (Pythia-410m T=0,5, de G-ancora-pythia,
  retokenizado no tokenizador do CALM e cortado em 64 tokens) e humano_S2 (humano com outra semente de ruído).
Pontuação: estimador RB (rb_comum.py) com N=2000 amostras da cabeça por posição e ruído comum por passo;
também o estimador de frequência com piso (rodada 1) nas mesmas amostras.
Sensibilidade (só quando --sens-prompts > 0; padrão 10 em M): humano e T1_s0 com N=20000 nos primeiros prompts.
A referência GPT-2/Pythia roda depois, em CPU no Linux (rodar_lm.py), sobre o JSON gravado aqui.
Uso: python3 rodar.py --modelo m --saida X.json [--rapido]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
from transformers import set_seed

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import rb_comum as RB  # noqa: E402

from calm_t6.paths import WIKITEXT_TESTE  # noqa: E402
from calm_t6.registro import metadados, salvar_json  # noqa: E402
from calm_t6.temperatura import temperatura_em_lote  # noqa: E402
from calm_t6.upstream import carregar_calm, carregar_tokenizer, revisao_checkpoint  # noqa: E402

K = 4
PYTHIA_PADRAO = AQUI.parent / "G-ancora-pythia" / "pythia_T05_gv2.json"


@torch.no_grad()
def gerar(modelo, ids, inv_temp, n_amostras, novos, semente, pedaco_cabeca, pedaco_dec, autocast):
    """generate() oficial com a temperatura de calm_t6.temperatura (igual à rodada 1 / E8)."""
    def amostragem(self, h, temperature=None, num_samples=None):
        blocos, _ = temperatura_em_lote(self, h, inv_temp, n_amostras, pedaco_cabeca, pedaco_dec)
        return blocos
    original = modelo.temperature_sampling
    modelo.temperature_sampling = types.MethodType(amostragem, modelo)
    set_seed(semente)
    with autocast:
        saida = modelo.generate(ids, max_length=ids.shape[1] + novos, temperature=0.5)
    modelo.temperature_sampling = original
    return saida[:, ids.shape[1]:]


def escolher_prompts(tok, n, Lp, L):
    docs = [json.loads(l)["text"] for l in WIKITEXT_TESTE.read_text(encoding="utf-8").splitlines()]
    out = []
    for d in sorted(range(len(docs)), key=lambda i: (i % 3, i)):   # 0, 3, ..., 57 (rodada 1), depois 1, 4, ...
        ids = tok(docs[d])["input_ids"]
        if len(ids) >= Lp + L:
            out.append((d, ids[:Lp], ids[Lp:Lp + L]))
        if len(out) == n:
            break
    return out


def main_so_t1(args):
    """Modo --so-t1 (backlog): só gera T=1 exato (generate() oficial, inv_temp=1, 1 amostra, fp32) nos prompts de
    prompts_320.json, para vários modelos num processo; sem pontuação RB, sem sensibilidade, sem candidatas extras.
    Grava JSON parcial após cada modelo (mesmo caminho), com prompt, sha256 da lista e textos por modelo/semente."""
    import hashlib
    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    autocast = (torch.autocast(device_type=dev, dtype=torch.bfloat16) if args.calculo == "bf16"
                else torch.autocast(device_type=dev, enabled=False))
    lista = json.loads(Path(args.prompts_arquivo).read_text(encoding="utf-8"))
    itens = lista["itens"]
    canon = [[x["origem"], x["documento"], x["offset_tokens"], x["prompt_ids"]] for x in itens]
    sha = hashlib.sha256(json.dumps(canon, separators=(",", ":")).encode()).hexdigest()
    assert sha == lista["sha256_lista"], ("sha256 da lista não confere", sha, lista["sha256_lista"])
    if args.rapido:
        itens, args.novos = itens[:2] + itens[32:34], 16
    Lp, L = args.comprimento_prompt, args.novos
    assert all(len(x["prompt_ids"]) == Lp for x in itens) and L % K == 0
    sem = {}
    for spec in args.sementes_por_modelo:
        m, ss = spec.split(":")
        sem[m] = [int(v) for v in ss.split(",")]
    textos = [{"prompt_id": x["prompt_id"], "origem": x["origem"], "documento": x["documento"],
               "offset_tokens": x["offset_tokens"], "prompt_ids": x["prompt_ids"], "prompt": x["prompt"],
               "continuacoes": {"humano": {"texto": x["humano"], "tokens": x["humano_ids"][:L], "valida": True}}}
              for x in itens]
    tempos, diag = {}, {}
    for nome in args.modelos:
        t1 = time.time()
        tok = carregar_tokenizer(nome)
        modelo = carregar_calm(nome, device=dev)
        pad = modelo.padding_idx
        t_carga = time.time() - t1
        for s in sem.get(nome, [0]):
            t2 = time.time()
            for a in range(0, len(itens), args.lote_geracao):
                P = torch.tensor([x["prompt_ids"] for x in itens[a:a + args.lote_geracao]], device=dev)
                g = gerar(modelo, P, 1, 1, L, s, args.pedaco_cabeca, 256, autocast)[:, :L]
                if g.shape[1] < L:
                    g = torch.cat([g, torch.full((P.shape[0], L - g.shape[1]), pad, device=dev)], 1)
                for j in range(P.shape[0]):
                    ids_c = [v for v in g[j].tolist() if v != pad]
                    textos[a + j]["continuacoes"][f"calm_{nome}_T1_s{s}"] = {
                        "texto": tok.decode(ids_c, skip_special_tokens=True), "tokens": ids_c,
                        "valida": bool((g[j] != pad).all()), "modelo": nome, "semente": s}
                print(f"{nome} s{s}: {min(a + args.lote_geracao, len(itens))}/{len(itens)} ({time.time() - t0:.0f}s)", flush=True)
            tempos[f"{nome}_s{s}"] = time.time() - t2
        tempos[f"{nome}_carga"] = t_carga
        diag[nome] = {"revisao": revisao_checkpoint(nome), "sementes": sem.get(nome, [0])}
        del modelo
        if dev == "cuda":
            torch.cuda.empty_cache()
        salvar_json(Path(args.saida), {
            "meta": metadados("bk_T1-juiz-320: CALM T=1 exato em 320 prompts (M/L/XL)", id="bk_T1-juiz-320",
                              revisao_hf={**{m: d["revisao"] for m, d in diag.items()},
                                          "autoencoder": revisao_checkpoint("autoencoder")},
                              dispositivo=dev, segundos_total=time.time() - t0, parcial=nome != args.modelos[-1],
                              modelos_feitos=list(diag),
                              pico_memoria_gpu_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2) if dev == "cuda" else None),
            "config": {"modelos": args.modelos, "sementes_por_modelo": sem, "novos": L, "Lp": Lp, "calculo": args.calculo,
                       "lote_geracao": args.lote_geracao, "rapido": args.rapido,
                       "prompts_arquivo": str(args.prompts_arquivo), "sha256_lista": sha, "n_prompts": len(itens),
                       "geracao_T1": "generate() oficial, temperature_sampling = calm_t6.temperatura (inv_temp=1, 1 amostra), set_seed(s); prompts em lotes de lote_geracao (set_seed por lote)",
                       "pesos": "fp32"},
            "tempos_s": tempos, "textos": textos})
        print(f"parcial salvo após {nome} ({time.time() - t0:.0f}s)", flush=True)
    print("salvo em", args.saida, f"({time.time() - t0:.0f}s)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", default="m")
    ap.add_argument("--saida", required=True)
    ap.add_argument("--rapido", action="store_true", help="teste: 2 prompts, N=64, 16 tokens, sens. 2 prompts N=256")
    ap.add_argument("--prompts", type=int, default=32)
    ap.add_argument("--comprimento-prompt", type=int, default=128)
    ap.add_argument("--novos", type=int, default=64)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--sementes-t1", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--sementes-ruido", type=int, nargs=2, default=[0, 1])
    ap.add_argument("--sens-prompts", type=int, default=None, help="padrão: 10 em M, 0 em L/XL")
    ap.add_argument("--n-sens", type=int, default=20000)
    ap.add_argument("--pythia", default=str(PYTHIA_PADRAO))
    ap.add_argument("--pedaco-dec", type=int, default=1024)
    ap.add_argument("--pedaco-n", type=int, default=2000)
    ap.add_argument("--pedaco-cabeca", type=int, default=1250)
    ap.add_argument("--calculo", choices=["bf16", "fp32"], default="bf16")
    ap.add_argument("--so-t1", action="store_true", help="backlog: só gera T=1 (sem pontuação), ver main_so_t1")
    ap.add_argument("--modelos", nargs="+", default=["xl", "l", "m"])
    ap.add_argument("--sementes-por-modelo", nargs="+", default=["xl:0,1,2", "l:0", "m:0"])
    ap.add_argument("--prompts-arquivo", default=str(AQUI / "prompts_320.json"))
    ap.add_argument("--lote-geracao", type=int, default=32, help="32 = o 1º lote é idêntico ao do r2 (mesmo set_seed)")
    args = ap.parse_args()
    if args.so_t1:
        args.calculo = "fp32" if args.calculo == "bf16" and "--calculo" not in sys.argv else args.calculo
        return main_so_t1(args)
    if args.sens_prompts is None:
        args.sens_prompts = 10 if args.modelo == "m" else 0
    if args.rapido:
        args.prompts, args.n, args.novos, args.pedaco_dec, args.pedaco_n = 2, 64, 16, 128, 64
        args.sens_prompts, args.n_sens = min(args.sens_prompts, 2), 256
    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    autocast = (torch.autocast(device_type=dev, dtype=torch.bfloat16) if args.calculo == "bf16"
                else torch.autocast(device_type=dev, enabled=False))
    tok = carregar_tokenizer(args.modelo)
    modelo = carregar_calm(args.modelo, device=dev)
    cab = modelo.generative_head
    t_carga = time.time() - t0
    Lp, L = args.comprimento_prompt, args.novos
    assert Lp % K == 0 and L % K == 0
    nbl = L // K
    blocos_cont = list(range(Lp // K, Lp // K + nbl))

    escolhidos = escolher_prompts(tok, args.prompts, Lp, L)
    B = len(escolhidos)
    P = torch.tensor([e[1] for e in escolhidos], device=dev)
    humano = torch.tensor([e[2] for e in escolhidos], device=dev)
    pad = modelo.padding_idx

    # ---- candidatas
    t1 = time.time()
    cand, valido = {"humano": humano}, {"humano": [True] * B}
    for s in args.sementes_t1:
        g = gerar(modelo, P, 1, 1, L, s, args.pedaco_cabeca, 256, autocast)[:, :L]
        if g.shape[1] < L:
            g = torch.cat([g, torch.full((B, L - g.shape[1]), pad, device=dev)], 1)
        cand[f"T1_s{s}"] = g
        valido[f"T1_s{s}"] = [bool((g[b] != pad).all()) for b in range(B)]
    t_gerar = time.time() - t1
    rng = np.random.default_rng(0)
    perm = rng.permutation(nbl)
    while (perm == np.arange(nbl)).all():
        perm = rng.permutation(nbl)
    cand["embaralhado"] = humano.reshape(B, nbl, K)[:, torch.tensor(perm, device=dev)].reshape(B, L)
    valido["embaralhado"] = [True] * B
    pythia_info = None
    caminho_py = Path(args.pythia)
    if caminho_py.exists():
        py = json.loads(caminho_py.read_text(encoding="utf-8"))
        por_doc = {x["documento"]: x for x in py["itens"]}
        linhas, ok = [], []
        for d, ip, _ in escolhidos:
            x = por_doc.get(d)
            bom = x is not None and x["prompt_ids_calm"] == ip and len(x["cont_ids_calm"]) >= L
            linhas.append(x["cont_ids_calm"][:L] if bom else [pad] * L)
            ok.append(bool(bom))
        cand["pythia_T05"] = torch.tensor(linhas, device=dev)
        valido["pythia_T05"] = ok
        pythia_info = {"arquivo": str(caminho_py), "config": py.get("config"), "prompts_validos": int(sum(ok))}
    else:
        print("AVISO: arquivo Pythia ausente; sem a candidata pythia_T05:", caminho_py, flush=True)
    VARS = list(cand)

    # ---- pontuação RB (ruído comum por passo)
    t2 = time.time()
    S, S2 = args.sementes_ruido
    rS = RB.ruido_comum(nbl, args.n, cab.noise_size, S, dev)
    rS2 = RB.ruido_comum(nbl, args.n, cab.noise_size, S2, dev)
    pont = {v: [] for v in VARS + ["humano_S2"]}
    for b in range(B):
        for v in VARS:
            seq = torch.cat([P[b], cand[v][b]])
            if v != "humano" and not valido[v][b]:
                pont[v].append(None)
                continue
            pont[v].append(RB.pontuar_blocos(modelo, seq, blocos_cont, rS, autocast, args.pedaco_dec, args.pedaco_n))
        pont["humano_S2"].append(RB.pontuar_blocos(modelo, torch.cat([P[b], humano[b]]), blocos_cont, rS2, autocast,
                                                   args.pedaco_dec, args.pedaco_n))
        print(f"prompt {b + 1}/{B} pontuado ({time.time() - t0:.0f}s)", flush=True)
    t_pontuar = time.time() - t2
    valido["humano_S2"] = [True] * B

    # ---- sensibilidade N grande (humano e T1_s0)
    sens = None
    t3 = time.time()
    if args.sens_prompts > 0:
        rG = RB.ruido_comum(nbl, args.n_sens, cab.noise_size, S, dev, base=2000)
        sens = {"n": args.n_sens, "prompts": [], "humano": [], "T1_s0": []}
        for b in range(min(args.sens_prompts, B)):
            if not valido["T1_s0"][b]:
                continue
            sens["prompts"].append(b)
            for v in ("humano", "T1_s0"):
                r = RB.pontuar_blocos(modelo, torch.cat([P[b], cand[v][b]]), blocos_cont, rG, autocast,
                                      args.pedaco_dec, args.pedaco_n)
                sens[v].append({"pll_rb": float(r["logp_rb"].mean()), "soma_rb": float(r["logp_rb"].sum()),
                                "frac_piso_rb": float((r["logp_rb"] < np.log(1 / (2 * args.n_sens))).mean())})
            print(f"sensibilidade prompt {b} ({time.time() - t0:.0f}s)", flush=True)
    t_sens = time.time() - t3

    # ---- análise
    piso = np.log(1 / (2 * args.n))
    textos_dec = {v: [tok.decode([x for x in cand[v][b].tolist() if x != pad], skip_special_tokens=True)
                      for b in range(B)] for v in VARS}
    textos_dec["humano_S2"] = textos_dec["humano"]
    nb_boot = 2000 if args.rapido else 10000

    def serie(v, campo, por="tok"):
        out = []
        for b in range(B):
            p = pont[v][b]
            if p is None:
                out.append(np.nan)
            elif por == "tok":
                out.append(float(p[campo].mean()))
            else:   # por caractere: soma dos 64 log p / nº de caracteres do texto decodificado
                out.append(float(p[campo].sum()) / max(len(textos_dec[v][b]), 1))
        return np.array(out)

    resumo = {"prompts": B, "por_candidata": {}, "comparacoes": {}, "comparacoes_freq": {}}
    for v in pont:
        tem = [p for p in pont[v] if p is not None]
        rb = np.concatenate([p["logp_rb"].ravel() for p in tem]) if tem else np.array([])
        fq = np.concatenate([p["logp_freq"].ravel() for p in tem]) if tem else np.array([])
        resumo["por_candidata"][v] = {
            "prompts_validos": len(tem), "pll_rb_media": float(np.nanmean(serie(v, "logp_rb"))),
            "pll_freq_media": float(np.nanmean(serie(v, "logp_freq"))),
            "frac_tokens_rb_abaixo_1_2N": float((rb < piso).mean()) if len(rb) else None,
            "frac_tokens_freq_no_piso": float((fq <= piso + 1e-9).mean()) if len(fq) else None,
            "quantis_logp_rb_5_25_50_75_95": np.percentile(rb, [5, 25, 50, 75, 95]).tolist() if len(rb) else None,
            "frac_tokens_rb_abaixo_1e-6": float((rb < np.log(1e-6)).mean()) if len(rb) else None}
    t1s = [f"T1_s{s}" for s in args.sementes_t1]
    pll_rb = {v: serie(v, "logp_rb") for v in pont}
    pll_fq = {v: serie(v, "logp_freq") for v in pont}
    pll_rb_c = {v: serie(v, "logp_rb", "car") for v in pont}
    pll_rb["T1_media"] = np.nanmean(np.stack([pll_rb[v] for v in t1s]), 0)
    pll_fq["T1_media"] = np.nanmean(np.stack([pll_fq[v] for v in t1s]), 0)
    pll_rb_c["T1_media"] = np.nanmean(np.stack([pll_rb_c[v] for v in t1s]), 0)
    for v in ["T1_media"] + t1s + ["embaralhado", "pythia_T05", "humano_S2"]:
        if v not in pll_rb:
            continue
        ok = ~np.isnan(pll_rb[v]) & ~np.isnan(pll_rb["humano"])
        if ok.sum() == 0:
            continue
        resumo["comparacoes"][v] = {"humano_menos_var_nat_tok": RB.resumo_dif((pll_rb["humano"] - pll_rb[v])[ok], nb_boot),
                                    "humano_menos_var_nat_car": RB.resumo_dif((pll_rb_c["humano"] - pll_rb_c[v])[ok], nb_boot)}
        resumo["comparacoes_freq"][v] = RB.resumo_dif((pll_fq["humano"] - pll_fq[v])[ok], nb_boot)
    cg = resumo["comparacoes"]
    resumo["guardas_calm"] = {
        "piso_rb_max_por_candidata": max(c["frac_tokens_rb_abaixo_1_2N"] for c in resumo["por_candidata"].values()
                                         if c["frac_tokens_rb_abaixo_1_2N"] is not None),
        "piso_rb_ok_10pct": all(c["frac_tokens_rb_abaixo_1_2N"] <= 0.10 for c in resumo["por_candidata"].values()
                                if c["frac_tokens_rb_abaixo_1_2N"] is not None),
        "sementes_humano_ic_contem_0": not RB.exclui0(cg["humano_S2"]["humano_menos_var_nat_tok"]["ic95"]),
        "embaralhado_abaixo_ic_exclui_0": bool(cg["embaralhado"]["humano_menos_var_nat_tok"]["ic95"][0] > 0)}
    if sens and sens["prompts"]:
        bs = sens["prompts"]
        d2k = (pll_rb["humano"] - pll_rb["T1_s0"])[bs]
        d20k = np.array([h["pll_rb"] - t["pll_rb"] for h, t in zip(sens["humano"], sens["T1_s0"])])
        sens["dif_humano_T1s0_N2000"] = d2k.tolist()
        sens["dif_humano_T1s0_Ngrande"] = d20k.tolist()
        sens["spearman_N2000_Ngrande"] = RB.spearman(d2k, d20k) if len(bs) > 2 else None
        sens["media_N2000"], sens["media_Ngrande"] = float(d2k.mean()), float(d20k.mean())
        resumo["sensibilidade"] = {k: v for k, v in sens.items() if k not in ("humano", "T1_s0")}
    resumo["tempos_s"] = {"carga": t_carga, "geracao_T1": t_gerar, "pontuacao": t_pontuar, "sensibilidade": t_sens,
                          "por_pontuacao": t_pontuar / max(1, sum(p is not None for v in pont for p in pont[v])),
                          "total": time.time() - t0}
    print(json.dumps(resumo, indent=1, ensure_ascii=False), flush=True)

    textos = []
    for b, (d, ip, ih) in enumerate(escolhidos):
        item = {"prompt_id": b, "documento": d, "prompt_ids": ip,
                "prompt": tok.decode(ip, skip_special_tokens=True), "continuacoes": {}}
        for v in VARS + ["humano_S2"]:
            p = pont[v][b]
            base = cand["humano" if v == "humano_S2" else v][b]
            ids_c = [x for x in base.tolist() if x != pad]
            item["continuacoes"][v] = {
                "texto": textos_dec[v][b], "tokens": ids_c, "valida": valido[v][b],
                "n_caracteres": len(textos_dec[v][b]),
                "pll_rb": None if p is None else float(p["logp_rb"].mean()),
                "pll_freq": None if p is None else float(p["logp_freq"].mean()),
                "soma_logp_rb": None if p is None else float(p["logp_rb"].sum()),
                "logp_rb_por_token": None if p is None else p["logp_rb"].ravel().tolist(),
                "logp_freq_por_token": None if p is None else p["logp_freq"].ravel().tolist()}
        textos.append(item)
    if sens:
        sens_out = sens
    else:
        sens_out = None
    salvar_json(Path(args.saida), {
        "meta": metadados("r2 G-busca-x-modelo-v2: humano − T=1 com estimador Rao-Blackwell",
                          id=f"r2_G-busca-x-modelo-v2_{args.modelo}",
                          revisao_hf={"modelo": revisao_checkpoint(args.modelo),
                                      "autoencoder": revisao_checkpoint("autoencoder")},
                          dispositivo=dev, segundos_total=time.time() - t0,
                          pico_memoria_gpu_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2) if dev == "cuda" else None),
        "config": {**vars(args), "variantes": VARS + ["humano_S2"], "permutacao_embaralhado": perm.tolist(),
                   "prompts": "documentos na ordem (d % 3, d) do WikiText-103 teste (0, 3, ..., 57, 1, 4, ...) com >= Lp+L tokens; Lp primeiros, sem BOS (tokenizador não põe BOS)",
                   "geracao_T1": "generate() oficial, temperature_sampling = calm_t6.temperatura (inv_temp=1, 1 amostra), set_seed(s)",
                   "estimador": "RB: log mean_i softmax(decoder(z_i))[k, t_k], z_i = cabeça(h, u_i); freq: fração argmax = t_k, piso 1/(2N)",
                   "ruido": "torch.rand(16, N, 64) − 0.5, gerador semeado em 1000 + semente (sens.: 2000 + S)",
                   "pythia": pythia_info, "pesos": "fp32", "calculo": args.calculo},
        "resumo": resumo, "sensibilidade": sens_out, "textos": textos})
    print("salvo em", args.saida, f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
