"""G-busca-x-modelo (rodada 1, N1): o CALM dá mais probabilidade ao texto humano ou ao degenerado?

20 prompts do WikiText-103 (teste) (128 tokens com BOS). Para cada prompt, 6 continuações de 64 tokens:
humano, geração T=1/2 N=20.000 (generate() oficial + calm_t6.temperatura, como o E8), geração T=1, humano com
blocos embaralhados, humano com " the the" nas posições 3–4, loop (2 primeiros blocos humanos repetidos).
Pontuação em teacher forcing com N=2000 amostras da cabeça por posição (o MESMO ruído para todas as candidatas):
  * PLL por token: média de log p̂_tok, p̂_tok = fração das amostras que acertam o token k (piso 1/(2N));
  * frequência do bloco exato (piso 1/(2N));
  * energy score S = E||z − z_c|| − ½E||z − z'|| (z_c = média do encoder no bloco da candidata).
Controle do estimador: humano com uma segunda semente de ruído. Ver PLANO.md.
Uso: python3 rodar.py --saida X.json [--modelo m] [--rapido]
"""
from __future__ import annotations

import argparse
import json
import re
import time
import types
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
VARIANTES = ["humano", "geracao_N20000", "geracao_T1", "embaralhado", "the_the", "loop"]


@torch.no_grad()
def amostrar_cabeca(cabeca, h, ruido):
    """Igual a MLPGenerator.sample, mas com o ruído dado. h (P, H), ruido (P, N, ruido) -> z (P, N, latente)."""
    ne = cabeca.norm_noise(cabeca.noise_embd(ruido))
    hs = cabeca.norm_hidden(cabeca.hidden_embd(h)).unsqueeze(1).expand(-1, ruido.shape[1], -1)
    for bloco in cabeca.mlp_blocks:
        ne = bloco(ne, hs)
    return cabeca.final_layer(ne)


def bootstrap_media(x, n=10000, semente=0):
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(semente)
    m = x[rng.integers(0, len(x), size=(n, len(x)))].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def repeticao_4gramas(t):
    vistos, rep, tot = set(), 0, 0
    for i in range(len(t) - 3):
        g = tuple(t[i:i + 4]); rep += g in vistos; vistos.add(g); tot += 1
    return rep / max(tot, 1)


@torch.no_grad()
def gerar(modelo, ids, inv_temp, n_amostras, novos, semente, pedaco_cabeca, pedaco_dec, autocast):
    """generate() oficial com a temperatura de calm_t6.temperatura (igual ao E8). Devolve (tokens novos, diag)."""
    diag = []

    def amostragem(self, h, temperature=None, num_samples=None):
        blocos, infos = temperatura_em_lote(self, h, inv_temp, n_amostras, pedaco_cabeca, pedaco_dec)
        diag.extend(infos)
        return blocos

    original = modelo.temperature_sampling
    modelo.temperature_sampling = types.MethodType(amostragem, modelo)
    set_seed(semente)
    with autocast:
        saida = modelo.generate(ids, max_length=ids.shape[1] + novos, temperature=0.5)
    modelo.temperature_sampling = original
    return saida[:, ids.shape[1]:], diag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", default="m")
    ap.add_argument("--saida", required=True)
    ap.add_argument("--rapido", action="store_true", help="teste: 2 prompts, N = 64, geração com N = 200, 16 tokens")
    ap.add_argument("--prompts", type=int, default=20)
    ap.add_argument("--comprimento-prompt", type=int, default=128)
    ap.add_argument("--novos", type=int, default=64)
    ap.add_argument("--n", type=int, default=2000, help="amostras da cabeça por posição na pontuação")
    ap.add_argument("--n-geracao", type=int, default=20000)
    ap.add_argument("--inv-temp-geracao", type=int, default=2)
    ap.add_argument("--semente-geracao", type=int, default=0)
    ap.add_argument("--sementes-ruido", type=int, nargs=2, default=[0, 1], help="S (todas) e S' (só humano)")
    ap.add_argument("--pedaco-cabeca", type=int, default=1250)
    ap.add_argument("--pedaco-dec", type=int, default=1024)
    ap.add_argument("--calculo", choices=["bf16", "fp32"], default="bf16")
    args = ap.parse_args()
    if args.rapido:
        args.prompts, args.n, args.n_geracao, args.novos, args.pedaco_dec, args.pedaco_cabeca = 2, 64, 200, 16, 128, 200
    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    autocast = (torch.autocast(device_type=dev, dtype=torch.bfloat16) if args.calculo == "bf16"
                else torch.autocast(device_type=dev, enabled=False))
    tok = carregar_tokenizer(args.modelo)
    modelo = carregar_calm(args.modelo, device=dev)
    cab, ae = modelo.generative_head, modelo.ae_model
    t_carga = time.time() - t0
    Lp, L = args.comprimento_prompt, args.novos
    assert Lp % K == 0 and L % K == 0
    nbl = L // K

    # prompts: documentos 0, 3, 6, ... com >= Lp + L tokens
    docs = [json.loads(l)["text"] for l in WIKITEXT_TESTE.read_text(encoding="utf-8").splitlines()]
    escolhidos = []
    for d in range(0, len(docs), 3):
        ids = tok(docs[d])["input_ids"]
        if len(ids) >= Lp + L:
            escolhidos.append((d, ids[:Lp], ids[Lp:Lp + L]))
        if len(escolhidos) == args.prompts:
            break
    B = len(escolhidos)
    P = torch.tensor([e[1] for e in escolhidos], device=dev)
    humano = torch.tensor([e[2] for e in escolhidos], device=dev)

    # gerações (lote com os B prompts; todos têm o mesmo comprimento, sem padding)
    t1 = time.time()
    g20k, diag20k = gerar(modelo, P, args.inv_temp_geracao, args.n_geracao, L, args.semente_geracao,
                          args.pedaco_cabeca, args.pedaco_dec, autocast)
    t_g20k = time.time() - t1
    gT1, _ = gerar(modelo, P, 1, 1, L, args.semente_geracao, args.pedaco_cabeca, args.pedaco_dec, autocast)
    t_gerar = time.time() - t1
    pad = modelo.padding_idx

    id_the = tok(" the", add_special_tokens=False)["input_ids"]
    assert len(id_the) == 1, id_the
    rng = np.random.default_rng(0)
    perm = rng.permutation(nbl)
    while (perm == np.arange(nbl)).all():
        perm = rng.permutation(nbl)
    the_the = humano.clone()
    the_the[:, 2:4] = id_the[0]
    emb = humano.reshape(B, nbl, K)[:, torch.tensor(perm, device=dev)].reshape(B, L)
    loop = humano[:, :8].repeat(1, L // 8)[:, :L]
    cand = {"humano": humano, "geracao_N20000": g20k[:, :L], "geracao_T1": gT1[:, :L], "embaralhado": emb,
            "the_the": the_the, "loop": loop}
    valido = {v: [bool((c[b] != pad).all()) and c.shape[1] == L for b in range(B)] for v, c in cand.items()}
    for v in ("geracao_N20000", "geracao_T1"):           # completa com pad se o generate parou antes (EOS)
        if cand[v].shape[1] < L:
            cand[v] = torch.cat([cand[v], torch.full((B, L - cand[v].shape[1]), pad, device=dev)], 1)

    # ruído comum: um tensor por passo, compartilhado entre prompts e candidatas
    def ruido_de(semente):
        g = torch.Generator(device=dev).manual_seed(1000 + semente)
        return torch.rand((nbl, args.n, cab.noise_size), generator=g, device=dev) - 0.5

    @torch.no_grad()
    def pontuar(cont, ruido):
        """cont (L,) tokens -> dict com logp_tok (16, 4), logp_bloco (16,), es (16,)."""
        seq = torch.cat([P[b_atual[0]], cont])[None]
        with autocast:
            h = estados_ocultos(modelo, seq)[0][Lp // K - 1: Lp // K - 1 + nbl]               # (16, H)
            alvo = cont.reshape(nbl, K)
            z = amostrar_cabeca(cab, h, ruido)                                                 # (16, N, D)
            t = decodificar_argmax(ae, z.reshape(-1, z.shape[-1]), args.pedaco_dec).reshape(nbl, args.n, K)
            seguro = alvo.clamp(max=ae.encoder.embed_tokens.num_embeddings - 1)
            zc = torch.chunk(ae.encoder(input_ids=seguro.reshape(1, -1))[0], 2, dim=-1)[0]     # (16, D)
        z, zc = z.float(), zc.float()
        piso = 1 / (2 * args.n)
        p_tok = (t == alvo[:, None]).float().mean(1).clamp(min=piso)
        p_bloco = (t == alvo[:, None]).all(-1).float().mean(1).clamp(min=piso)
        termo_c = (z - zc[:, None]).norm(dim=-1).mean(1)
        termo_x = torch.cdist(z, z).sum((1, 2)) / (args.n * (args.n - 1))
        return {"logp_tok": p_tok.log().cpu().numpy(), "logp_bloco": p_bloco.log().cpu().numpy(),
                "es": (termo_c - 0.5 * termo_x).cpu().numpy()}

    t2 = time.time()
    S, S2 = args.sementes_ruido
    rS, rS2 = ruido_de(S), ruido_de(S2)
    pont = {v: [] for v in VARIANTES}
    pont["humano_S2"] = []
    b_atual = [0]
    for b in range(B):
        b_atual[0] = b
        for v in VARIANTES:
            pont[v].append(pontuar(cand[v][b], rS))
        pont["humano_S2"].append(pontuar(cand["humano"][b], rS2))
        print(f"prompt {b + 1}/{B} pontuado ({time.time() - t0:.0f}s)", flush=True)
    t_pontuar = time.time() - t2

    # ---------------- análise ----------------
    pll = {v: np.array([p["logp_tok"].mean() for p in pont[v]]) for v in pont}
    pll_b1 = {v: np.array([p["logp_tok"][0].mean() for p in pont[v]]) for v in pont}   # 1.º bloco (onde está o "the the")
    lpb = {v: np.array([p["logp_bloco"].mean() for p in pont[v]]) for v in pont}
    es = {v: np.array([p["es"].mean() for p in pont[v]]) for v in pont}
    nb = 2000 if args.rapido else 10000
    resumo = {"prompts": B, "pll_media": {v: float(pll[v].mean()) for v in pll},
              "es_media": {v: float(es[v].mean()) for v in es},
              "logp_bloco_media": {v: float(lpb[v].mean()) for v in lpb}, "comparacoes": {}}
    concord = []
    for v in VARIANTES[1:] + ["humano_S2"]:
        ok = np.array([valido["humano"][b] and valido.get(v, valido["humano"])[b] for b in range(B)])
        d = (pll["humano"] - pll[v])[ok]
        des = (es[v] - es["humano"])[ok]            # ES menor = melhor; positivo = humano melhor
        dlb = (lpb["humano"] - lpb[v])[ok]
        c = {"prompts_validos": int(ok.sum()),
             "dif_pll_humano_menos_variante": float(d.mean()), "ic95": bootstrap_media(d, nb),
             "frac_humano_maior": float((d > 0).mean()),
             "dif_pll_1o_bloco": float((pll_b1["humano"] - pll_b1[v])[ok].mean()),
             "ic95_1o_bloco": bootstrap_media((pll_b1["humano"] - pll_b1[v])[ok], nb),
             "dif_logp_bloco": float(dlb.mean()), "ic95_logp_bloco": bootstrap_media(dlb, nb),
             "dif_es_variante_menos_humano": float(des.mean()), "ic95_es": bootstrap_media(des, nb),
             "frac_humano_melhor_es": float((des > 0).mean())}
        if v != "humano_S2":
            concord += list(np.sign(d) == np.sign(des))
        resumo["comparacoes"][v] = c
    resumo["concordancia_sinal_es_pll"] = float(np.mean(concord)) if concord else None
    cg = resumo["comparacoes"]
    exclui0 = lambda ic: ic[0] > 0 or ic[1] < 0
    resumo["guardas"] = {"embaralhado_abaixo_ic_exclui_0": bool(cg["embaralhado"]["ic95"][0] > 0),
                         "the_the_abaixo_ic_exclui_0": bool(cg["the_the"]["ic95"][0] > 0),
                         "sementes_humano_ic_contem_0": bool(not exclui0(cg["humano_S2"]["ic95"]))}
    resumo["promove"] = bool(exclui0(cg["geracao_N20000"]["ic95"]) and all(resumo["guardas"].values()))
    f = cg["geracao_N20000"]["frac_humano_maior"]
    resumo["leitura_previsao"] = ("busca" if f >= 0.8 else "modelo" if (1 - f) >= 0.6 and
                                  cg["loop"]["frac_humano_maior"] <= 0.5 else "inconclusivo")
    resumo["diag_geracao_N20000"] = {
        "fallback_total": float(np.mean([x["fallback_total"] for x in diag20k if x])) if any(diag20k) else None,
        "fracao_bloco_mais_votado_mediana": float(np.median([x["fracao_bloco_mais_votado"] for x in diag20k if x])) if any(diag20k) else None}
    resumo["tempos_s"] = {"carga": t_carga, "geracao_N20000": t_g20k, "geracoes": t_gerar, "pontuacao": t_pontuar,
                          "total": time.time() - t0}
    print(json.dumps(resumo, indent=1), flush=True)

    textos = []
    for b, (d, ip, ih) in enumerate(escolhidos):
        item = {"prompt_id": b, "documento": d, "prompt": tok.decode(ip, skip_special_tokens=True), "continuacoes": {}}
        for v in VARIANTES:
            ids_c = [x for x in cand[v][b].tolist() if x != pad]
            item["continuacoes"][v] = {"texto": tok.decode(ids_c, skip_special_tokens=True), "tokens": ids_c,
                                       "valida": valido[v][b], "pll": float(pll[v][b]), "es": float(es[v][b]),
                                       "logp_bloco_media": float(lpb[v][b]),
                                       "logp_tok_por_posicao": pont[v][b]["logp_tok"].tolist(),
                                       "es_por_posicao": pont[v][b]["es"].tolist(),
                                       "repeticao_4gramas": repeticao_4gramas(ids_c),
                                       "the_the": len(re.findall(r"\bthe the\b", tok.decode(ids_c), re.I))}
        item["humano_S2"] = {"pll": float(pll["humano_S2"][b]), "es": float(es["humano_S2"][b])}
        textos.append(item)
    salvar_json(Path(args.saida), {
        "meta": metadados("r1 G-busca-x-modelo: p(texto humano) vs p(texto degenerado) em teacher forcing",
                          revisao_hf={"modelo": revisao_checkpoint(args.modelo), "autoencoder": revisao_checkpoint("autoencoder")},
                          dispositivo=dev, segundos_total=time.time() - t0,
                          pico_memoria_gpu_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2) if dev == "cuda" else None),
        "config": {**vars(args), "variantes": VARIANTES, "permutacao_embaralhado": perm.tolist(),
                   "id_the": id_the[0], "loop": "humano[:8] repetido até 64 tokens",
                   "prompts": "documentos 0, 3, 6, ... do WikiText-103 teste com >= 192 tokens; 128 primeiros tokens (com BOS)",
                   "geracao": "generate() oficial, temperature_sampling trocado por calm_t6.temperatura.temperatura_em_lote, set_seed(semente)",
                   "ruido_pontuacao": "torch.rand(16, N, 64) − 0.5, gerador semeado em 1000 + semente; o mesmo para todos os prompts e candidatas",
                   "pll": "média dos 64 log p̂_tok, p̂_tok = fração das N amostras decodificadas que acertam o token (piso 1/(2N))",
                   "es": "E||z − z_c|| − ½E_{i≠j}||z_i − z_j||, z_c = média do encoder; menor = melhor",
                   "pesos": "fp32", "calculo": args.calculo},
        "resumo": resumo, "textos": textos})
    print("salvo em", args.saida, f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
