"""r2 E-cascata-controle: a concentração da cabeça no contexto gerado vem de cópia ou de autoconsistência?

CALM-M, os mesmos 10 prompts do r1 E-cascata (documentos 0, 3, 6, ... do WikiText-103 teste; 128 tokens com BOS; humano =
64 tokens seguintes). Para cada prompt, contextos de 64 tokens (16 blocos) depois do prompt:
  humano         continuação humana real;
  humano_rep2    humano com 2 blocos repetidos inseridos (cópia do bloco 3 na posição 6 e do bloco 9 na posição 12;
                 o resto desliza e é cortado em 16 blocos);
  humano_loop    controle positivo auxiliar de cópia: blocos 1–8 humanos, blocos 9–16 = cópia dos blocos 1–8;
  calm_t1_semloop  gerado pelo CALM a T = 1 (uma amostra), filtrado sem loop: em cada passo, o 1º de 64 candidatos que
                 não cria 4-grama já visto (nem duplicação adjacente no bloco) — amostragem por rejeição, sementes 0/1;
  pythia_t05     gerado pelo Pythia-410m a T = 0,5 (amostragem pura, sem top-k/top-p) a partir do texto do prompt,
                 retokenizado com o tokenizer do CALM (64 primeiros tokens), sementes 0/1;
  calm_t05       gerado pelo CALM a T = 1/2, N = 2000, regra oficial (réplica do r1, com loops), sementes 0/1.
Em cada passo t = 1..16 mede, com N = 2000 amostras da cabeça e o MESMO ruído (semente 777) em todos os contextos:
colisão sem viés Σ c(c−1)/(N(N−1)) (e nas primeiras 1000 amostras, para comparar com o r1), entropia plug-in dos
blocos decodificados e número de blocos distintos. Ver PLANO.md.

Uso: python3 rodar.py --saida X.json [--modelo m] [--rapido]
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from transformers import set_seed

import d_comum as D
import g3_comum as G
from calm_t6.brier import decodificar_argmax, estados_ocultos
from calm_t6.paths import WIKITEXT_TESTE
from calm_t6.registro import metadados, salvar_json
from calm_t6.upstream import carregar_calm, carregar_tokenizer, revisao_checkpoint

K = 4
LIMIAR_LOOP = 0.25
CONTEXTOS = ["humano", "humano_rep2", "humano_loop", "calm_t1_semloop", "pythia_t05", "calm_t05"]
POR_SEMENTE = {"calm_t1_semloop", "pythia_t05", "calm_t05"}


@torch.no_grad()
def amostrar_cabeca(cabeca, h, ruido):
    """h (B, H), ruido (B, N, ns) -> z (B, N, D). Igual ao r1 E-cascata (o ruído entra explícito)."""
    ne = cabeca.norm_noise(cabeca.noise_embd(ruido))
    hs = cabeca.norm_hidden(cabeca.hidden_embd(h)).unsqueeze(1).expand(-1, ruido.shape[1], -1)
    for bloco in cabeca.mlp_blocks:
        ne = bloco(ne, hs)
    return cabeca.final_layer(ne)


def medidas(blocos: torch.Tensor, n_sub: int) -> dict:
    """blocos (N, K) -> colisão sem viés (N e n_sub primeiras), entropia plug-in (nats), distintos."""
    out = {}
    for rot, bl in (("", blocos), (f"_{n_sub}", blocos[:n_sub])):
        _, c = torch.unique(bl, dim=0, return_counts=True)
        n = bl.shape[0]
        c = c.double()
        out["colisao" + rot] = float((c * (c - 1)).sum() / (n * (n - 1)))
        p = c / n
        out["entropia" + rot] = float(-(p * p.log()).sum())
        out["distintos" + rot] = int(len(c))
    return out


def inserir_repeticoes(blocos: list[list[int]], copias=((3, 6), (9, 12))) -> list[list[int]]:
    """Insere a cópia do bloco o (1-indexado) na posição d (1-indexada, na sequência final); corta em 16 blocos."""
    seq = [list(b) for b in blocos]
    for o, d in copias:
        seq.insert(d - 1, list(seq[o - 1]))
    return seq[:len(blocos)]


def rejeita(bloco: tuple, ultimos3: tuple, quatro_gramas: set) -> bool:
    if any(bloco[j] == bloco[j - 1] for j in range(1, len(bloco))):
        return True
    seq = ultimos3 + bloco
    novos = [seq[i:i + 4] for i in range(len(seq) - 3)]
    return any(g in quatro_gramas for g in novos) or len(set(novos)) < len(novos)


def passo_t1_semloop(modelo, n_cand, pedaco_dec):
    def passo(h, ids, p):
        z = G.amostrar_z(modelo, h, n_cand, n_cand)
        b = z.shape[0]
        cand = G.decodificar(modelo.ae_model, z.reshape(b * n_cand, -1), pedaco_dec)["argmax"].reshape(b, n_cand, K).tolist()
        escolhidos, infos = [], []
        for i in range(b):
            ctx = ids[i].tolist()
            quatro = {tuple(ctx[j:j + 4]) for j in range(len(ctx) - 3)}
            ult = tuple(ctx[-3:])
            pos = next((j for j, x in enumerate(cand[i]) if not rejeita(tuple(x), ult, quatro)), None)
            escolhidos.append(tuple(cand[i][0 if pos is None else pos]))
            infos.append({"rejeitados_antes": n_cand if pos is None else pos, "esgotado": pos is None})
        return torch.tensor(escolhidos), infos
    return passo


@torch.no_grad()
def gerar_pythia(textos_prompt, tok_calm, sementes, nome, temperatura, novos, device, cache_dir=None):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tp = AutoTokenizer.from_pretrained(nome, cache_dir=cache_dir)
    mp = AutoModelForCausalLM.from_pretrained(nome, torch_dtype=torch.float32, cache_dir=cache_dir).to(device).eval()
    saida = {}
    for s in sementes:
        for b, txt in enumerate(textos_prompt):
            ids = tp(txt, return_tensors="pt").input_ids.to(device)
            torch.manual_seed(1000 * s + b)
            out = mp.generate(ids, do_sample=True, temperature=temperatura, top_k=0, top_p=1.0, max_new_tokens=novos,
                              min_new_tokens=novos, pad_token_id=tp.eos_token_id)
            cont = tp.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
            saida[(s, b)] = {"texto": cont, "ids_calm": tok_calm(cont, add_special_tokens=False).input_ids}
    info = {"nome": nome, "commit_hf": getattr(mp.config, "_commit_hash", None)}
    del mp
    if device == "cuda":
        torch.cuda.empty_cache()
    return saida, info


def bootstrap_ic(x, n=10000, semente=0):
    x = np.asarray([v for v in x if v == v], dtype=float)
    if len(x) == 0:
        return [None, None]
    m = x[np.random.default_rng(semente).integers(0, len(x), size=(n, len(x)))].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modelo", default="m")
    ap.add_argument("--saida", required=True)
    ap.add_argument("--rapido", action="store_true", help="teste: 2 prompts, 1 semente, N pequeno, 16 tokens")
    ap.add_argument("--prompts", type=int, default=10)
    ap.add_argument("--comprimento-prompt", type=int, default=128)
    ap.add_argument("--novos", type=int, default=64)
    ap.add_argument("--n-geracao", type=int, default=2000)
    ap.add_argument("--n-candidatos-t1", type=int, default=64)
    ap.add_argument("--n-medida", type=int, default=2000)
    ap.add_argument("--n-sub", type=int, default=1000, help="colisão também nas primeiras n-sub amostras (comparação com r1)")
    ap.add_argument("--sementes", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--contextos", nargs="+", default=CONTEXTOS)
    ap.add_argument("--pythia", default="EleutherAI/pythia-410m")
    ap.add_argument("--pythia-temperatura", type=float, default=0.5)
    ap.add_argument("--pythia-novos", type=int, default=96, help="tokens Pythia gerados (retokenizados, corta em --novos)")
    ap.add_argument("--cache-dir", default=None, help="cache do HF para o Pythia (padrão: HF_HOME)")
    ap.add_argument("--pedaco-dec", type=int, default=4096)
    ap.add_argument("--passo-final", type=int, default=16)
    args = ap.parse_args()
    if args.rapido:
        args.prompts, args.sementes, args.n_geracao, args.n_medida, args.n_sub, args.novos = 2, [0], 100, 200, 100, 16
        args.pythia_novos, args.passo_final = 32, 4
    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    autocast = torch.autocast(device_type=dev, dtype=torch.bfloat16, enabled=(dev == "cuda"))
    Lp, L = args.comprimento_prompt, args.novos
    passos = L // K
    tok = carregar_tokenizer(args.modelo)
    docs = [json.loads(l)["text"] for l in WIKITEXT_TESTE.read_text(encoding="utf-8").splitlines()]
    escolhidos = []
    for d in range(0, len(docs), 3):           # idêntico ao r1 E-cascata
        ids = tok(docs[d])["input_ids"]
        if len(ids) >= Lp + L:
            escolhidos.append((d, ids[:Lp], ids[Lp:Lp + L]))
        if len(escolhidos) == args.prompts:
            break
    B = len(escolhidos)
    tempos = {}

    # 1) Pythia primeiro (libera a memória antes do CALM)
    ctx_tokens = {}            # (contexto, semente|None, b) -> 64 ids
    textos = []
    pythia_info = None
    if "pythia_t05" in args.contextos:
        t_p = time.time()
        prompts_txt = [tok.decode(e[1], skip_special_tokens=True) for e in escolhidos]
        pg, pythia_info = gerar_pythia(prompts_txt, tok, args.sementes, args.pythia, args.pythia_temperatura,
                                       args.pythia_novos, dev, args.cache_dir)
        for (s, b), v in pg.items():
            ids = v["ids_calm"][:L]
            valida = len(ids) == L
            ctx_tokens[("pythia_t05", s, b)] = ids if valida else None
            textos.append({"contexto": "pythia_t05", "semente": s, "prompt_id": b, "documento": escolhidos[b][0],
                           "texto": v["texto"], "tokens": ids, "valida": valida,
                           "repeticao_4gramas": G.repeticao_4gramas(ids)})
        tempos["pythia"] = time.time() - t_p

    # 2) contextos humanos
    for b, (_, _, hum) in enumerate(escolhidos):
        blocos = [hum[i:i + K] for i in range(0, L, K)]
        ctx_tokens[("humano", None, b)] = hum
        if "humano_rep2" in args.contextos:
            rep = sum(inserir_repeticoes(blocos, ((3, 6), (9, 12)) if passos >= 12 else ((1, 3),)), [])
            ctx_tokens[("humano_rep2", None, b)] = rep
        if "humano_loop" in args.contextos:
            meio = passos // 2
            ctx_tokens[("humano_loop", None, b)] = sum(blocos[:meio] + blocos[:meio], [])[:L]
    for (c, s, b), ids in list(ctx_tokens.items()):
        if c.startswith("humano"):
            textos.append({"contexto": c, "semente": None, "prompt_id": b, "documento": escolhidos[b][0],
                           "texto": tok.decode(ids), "tokens": ids, "valida": True, "repeticao_4gramas": G.repeticao_4gramas(ids)})

    # 3) CALM: gerações
    t_m = time.time()
    modelo = carregar_calm(args.modelo, device=dev)
    cab, ae = modelo.generative_head, modelo.ae_model
    tempos["carga_calm"] = time.time() - t_m
    linhas_prompt = [e[1] for e in escolhidos]
    diag_ger = []
    for c in ("calm_t1_semloop", "calm_t05"):
        if c not in args.contextos:
            continue
        for s in args.sementes:
            set_seed(s)
            t_g = time.time()
            fn = passo_t1_semloop(modelo, args.n_candidatos_t1, args.pedaco_dec) if c == "calm_t1_semloop" \
                else G.fazer_passo_oficial(modelo, 2, args.n_geracao, 1250, args.pedaco_dec)
            novos, regs, _ = D.gerar_lote_multi(modelo, linhas_prompt, L, fn, dev)
            tempos[f"geracao_{c}_s{s}"] = time.time() - t_g
            for b, toks in enumerate(novos):
                ctx_tokens[(c, s, b)] = toks
                rep = G.repeticao_4gramas(toks)
                textos.append({"contexto": c, "semente": s, "prompt_id": b, "documento": escolhidos[b][0],
                               "texto": tok.decode(toks), "tokens": toks, "valida": True, "repeticao_4gramas": rep,
                               "loop": rep >= LIMIAR_LOOP})
            for p, infos in enumerate(regs):
                for b, info in enumerate(infos):
                    if info:
                        diag_ger.append({"contexto": c, "semente": s, "prompt_id": b, "passo": p,
                                         **{k: v for k, v in info.items() if not isinstance(v, (list, tuple))}})
            print(f"{c} s{s}: {time.time() - t0:.0f}s | {textos[-1]['texto'][:70]!r}", flush=True)
    for t in textos:
        t.setdefault("loop", t["repeticao_4gramas"] >= LIMIAR_LOOP)

    # 4) medida: mesmo ruído em todos os contextos
    g = torch.Generator(device=dev).manual_seed(777)
    ruido = torch.rand((passos, args.n_medida, cab.noise_size), generator=g, device=dev) - 0.5
    P = torch.tensor(linhas_prompt, device=dev)
    linhas = []
    t_med = time.time()
    chaves = sorted({(c, s) for (c, s, _) in ctx_tokens}, key=lambda x: (CONTEXTOS.index(x[0]), -1 if x[1] is None else x[1]))
    for c, s in chaves:
        bs = [b for b in range(B) if ctx_tokens.get((c, s, b)) is not None]
        if not bs:
            continue
        C = torch.tensor([ctx_tokens[(c, s, b)] for b in bs], device=dev)
        with torch.no_grad(), autocast:
            hh = estados_ocultos(modelo, torch.cat([P[bs], C], 1))[:, Lp // K - 1: Lp // K - 1 + passos]   # (b, 16, H)
            for t in range(passos):
                z = amostrar_cabeca(cab, hh[:, t], ruido[t][None].expand(len(bs), -1, -1))            # (b, N, D)
                bl = decodificar_argmax(ae, z.reshape(-1, z.shape[-1]), args.pedaco_dec).reshape(len(bs), args.n_medida, K)
                for j, b in enumerate(bs):
                    linhas.append({"contexto": c, "semente": s, "prompt_id": b, "passo": t + 1, **medidas(bl[j], args.n_sub)})
        print(f"medida {c} s{s}: {time.time() - t0:.0f}s", flush=True)
    tempos["medida"] = time.time() - t_med
    pico = round(torch.cuda.max_memory_allocated() / 1e9, 2) if dev == "cuda" else None
    del modelo

    # 5) análise
    piso = 1 / (args.n_medida * (args.n_medida - 1))
    piso_sub = 1 / (args.n_sub * (args.n_sub - 1))
    idx = {(l["contexto"], l["semente"], l["prompt_id"], l["passo"]): l for l in linhas}
    loop_de = {(t["contexto"], t["semente"], t["prompt_id"]): t["loop"] for t in textos}

    def metr(l, m, sub=False):
        if m == "log_colisao":
            return math.log(max(l["colisao_" + str(args.n_sub) if sub else "colisao"], piso_sub if sub else piso))
        if m == "entropia":
            return l["entropia"]
        if m == "log_distintos":
            return math.log(l["distintos"])

    def dif_por_prompt(c, passos_alvo, m="log_colisao", excluir_loop=False, sub=False):
        por = {}
        for (cc, s, b, t), l in idx.items():
            if cc != c or t not in passos_alvo:
                continue
            if excluir_loop and loop_de.get((cc, s, b)):
                continue
            h = idx.get(("humano", None, b, t))
            if h is None:
                continue
            por.setdefault(b, []).append(metr(l, m, sub) - metr(h, m, sub))
        return {b: float(np.mean(v)) for b, v in por.items()}

    pf = args.passo_final
    resumo = {"contextos": {}, "piso_colisao": piso}
    for c in args.contextos:
        reg = {}
        lc = [l for l in linhas if l["contexto"] == c]
        if not lc:
            continue
        lf = [l for l in lc if l["passo"] == pf]
        reg["fracao_no_piso_passo_final"] = float(np.mean([l["colisao"] == 0 for l in lf]))
        reg["fracao_no_piso_todos_passos"] = float(np.mean([l["colisao"] == 0 for l in lc]))
        reg["fracao_no_piso_passo_final_sub"] = float(np.mean([l[f"colisao_{args.n_sub}"] == 0 for l in lf]))
        reg["log_colisao_media_passo_final"] = float(np.mean([metr(l, "log_colisao") for l in lf]))
        reg["entropia_media_passo_final"] = float(np.mean([l["entropia"] for l in lf]))
        reg["distintos_media_passo_final"] = float(np.mean([l["distintos"] for l in lf]))
        tc = [t for t in textos if t["contexto"] == c]
        reg["repeticao_4gramas_media"] = float(np.mean([t["repeticao_4gramas"] for t in tc])) if tc else None
        reg["fracao_loop"] = float(np.mean([t["loop"] for t in tc])) if tc else None
        reg["validos"] = int(sum(t["valida"] for t in tc))
        if c != "humano":
            for nome, alvo in (("passo_final", [pf]), ("passos_finais_4", list(range(pf - 3, pf + 1)))):
                for m in ("log_colisao", "entropia", "log_distintos"):
                    d = np.array(list(dif_por_prompt(c, alvo, m).values()))
                    reg[f"dif_{m}_{nome}"] = {"media": float(d.mean()) if len(d) else None, "ic95": bootstrap_ic(d),
                                              "prompts": int(len(d))}
            d = np.array(list(dif_por_prompt(c, [pf], excluir_loop=True).values()))
            reg["dif_log_colisao_passo_final_sem_loop"] = {"media": float(d.mean()) if len(d) else None,
                                                           "ic95": bootstrap_ic(d), "prompts": int(len(d))}
            d = np.array(list(dif_por_prompt(c, [pf], sub=True).values()))
            reg["dif_log_colisao_passo_final_N_sub"] = {"media": float(d.mean()) if len(d) else None,
                                                        "ic95": bootstrap_ic(d), "prompts": int(len(d)),
                                                        "nota": f"primeiras {args.n_sub} amostras; r1 (N=1000): M +7,84 [+4,06; +11,10]"}
            reg["curva_dif_log_colisao"] = [{"passo": t, "media": float(np.mean(list(dif_por_prompt(c, [t]).values())))}
                                            for t in range(1, passos + 1)]
            s1 = reg["dif_log_colisao_passo_final"]["media"]
            s2 = reg["dif_entropia_passo_final"]["media"]
            s3 = reg["dif_log_distintos_passo_final"]["media"]
            reg["tres_metricas_concordam"] = None if None in (s1, s2, s3) else bool(np.sign(s1) == -np.sign(s2) == -np.sign(s3))
        resumo["contextos"][c] = reg

    def get(c, k="dif_log_colisao_passo_final"):
        return resumo["contextos"].get(c, {}).get(k, {})
    t1, py, rp = get("calm_t1_semloop"), get("pythia_t05"), get("humano_rep2")
    ok = lambda r: r.get("media") is not None and r["ic95"][0] is not None

    autoc = ok(t1) and ok(py) and t1["media"] >= 2 and t1["ic95"][0] > 0 and abs(py["media"]) < 1
    copia = ok(rp) and ok(t1) and rp["media"] >= 3 and t1["ic95"][0] <= 0 <= t1["ic95"][1]
    pisos = {c: r["fracao_no_piso_passo_final"] for c, r in resumo["contextos"].items()}
    resumo["decisao"] = {
        "autoconsistencia": autoc, "copia": copia,
        "criterios": {"autoconsistencia": "T1 sem loop − humano ≥ +2 (IC exclui 0) e |Pythia − humano| < 1",
                      "copia": "humano_rep2 − humano ≥ +3 e T1 sem loop com IC contendo 0"},
        "guardas": {"piso_le_40pc_em_cada_contexto": all(v <= 0.40 for v in pisos.values()), "fracao_no_piso": pisos,
                    "tres_metricas_concordam": {c: r.get("tres_metricas_concordam") for c, r in resumo["contextos"].items()
                                                if c != "humano"}},
        "leitura": ("autoconsistência" if autoc and not copia else "cópia" if copia and not autoc else
                    "ambos os padrões (rever)" if autoc and copia else "nenhum padrão se cumpre com IC")}
    resumo["tempos_s"] = {**tempos, "total": time.time() - t0}
    print(json.dumps({c: {k: v for k, v in r.items() if k.startswith(("dif_log_colisao_passo_final", "fracao_no_piso_passo_final",
                                                                       "repeticao", "tres"))}
                      for c, r in resumo["contextos"].items()}, indent=1, ensure_ascii=False), flush=True)
    print(json.dumps(resumo["decisao"], indent=1, ensure_ascii=False))
    salvar_json(Path(args.saida), {
        "meta": metadados("r2 E-cascata-controle: concentração no contexto gerado, cópia × autoconsistência (CALM-M)",
                          id="r2_E-cascata-controle",
                          revisao_hf={args.modelo: revisao_checkpoint(args.modelo), "autoencoder": revisao_checkpoint("autoencoder")},
                          pythia=pythia_info, dispositivo=dev, segundos_total=time.time() - t0, pico_memoria_gpu_gb=pico),
        "config": {**vars(args), "prompts_desc": "documentos 0, 3, 6, ... do WikiText-103 teste; 128 primeiros tokens (com BOS); "
                                                 "humano = 64 seguintes (idêntico ao r1 E-cascata)",
                   "colisao": "Σ c_b(c_b − 1) / (N(N − 1)); piso 1/(N(N − 1)) antes do log",
                   "entropia": "plug-in −Σ p̂ log p̂ (nats) dos blocos decodificados",
                   "ruido_medida": "torch.rand(16, N, ns) − 0.5, semente 777, o mesmo em todos os contextos",
                   "humano_rep2": "cópia do bloco 3 inserida na posição 6 e do bloco 9 na posição 12 (16 blocos)",
                   "humano_loop": "blocos 1–8 humanos + cópia dos blocos 1–8",
                   "calm_t1_semloop": f"T=1 por rejeição: 1º de {args.n_candidatos_t1} candidatos sem 4-grama repetido nem duplicação no bloco",
                   "pythia_t05": f"{args.pythia}, T={args.pythia_temperatura}, top_k=0, top_p=1, {args.pythia_novos} tokens "
                                 "(min_new_tokens igual: EOS suprimido), retokenizado no CALM, 64 primeiros",
                   "loop": f"repetição de 4-gramas >= {LIMIAR_LOOP}",
                   "calculo": "pesos fp32, autocast bf16 na GPU"},
        "resumo": resumo, "por_passo": linhas, "textos": textos, "diag_geracao": diag_ger})
    print("salvo em", args.saida, f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
