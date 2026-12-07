"""bk_sensibilidade-ES-escala (backlog, N1/N2, Spark): o ES reage menos à destruição da conjunta do que à
distorção das marginais, por ponto de acc_tok perdido? Em ~900 posições e em M, L e XL.

Junta rodada4/r4_C-sensibilidade-ES-a-conjunta/rodar.py (permutação total) e o controle do validador
rodada4/r4_C-sensibilidade-ES-a-conjunta/_val_ctrl_marginal.py (marginais ×1,1 e ×1,2) num script só.
Teacher forcing nas posições do C-calibração (WikiText-103 teste, posicoes_wikitext(por_doc=15) ⊂ por_doc=32).
Para cada posição, N = 2000 amostras da cabeça oficial (fp32, ruído fixo por posição, mesmo gerador do r4).
Braços PAREADOS, construídos das MESMAS amostras X:
  original     X
  perm_total   cada coordenada de z permutada de forma independente entre as N amostras (marginais idênticas)
  marg_x1.1    m + 1,1·(X − m)  (m = média das amostras; distorce as marginais, conjunta preservada)
  marg_x1.2    m + 1,2·(X − m)
Métricas por posição: ES contra μ+σε (100 alvos fixos) e contra μ; variogram score p = 0,5; decodificação argmax das
primeiras n_dec amostras → acc_tok, acc_bloco, moda.
Métrica principal (registrada no PLANO.md): razão de custo em ES por ponto de acc_tok perdido,
  razao_a = [ΔES_rel(a) / q(a)] / [ΔES_rel(perm_total) / q(perm_total)],  q = 1 − Σacc_tok_a / Σacc_tok_orig,
com IC95 por bootstrap de DOCUMENTO (principal) e de posição (secundário).
Uso: python rodar.py --modelo m --saida X.json [--rapido] [--por-doc 15] [--n 2000] [--n-dec 1000]
     [--dispositivo cuda] [--dispositivo-backbone cuda|cpu]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
from posicoes import posicoes_wikitext  # noqa: E402

from calm_t6.brier import decodificar_argmax, estados_ocultos  # noqa: E402
from calm_t6.registro import metadados, salvar_json  # noqa: E402
from calm_t6.upstream import carregar_calm, carregar_tokenizer, revisao_checkpoint  # noqa: E402

K = 4
N_ALVOS = 100
BRACOS = ("original", "perm_total", "marg_x1.1", "marg_x1.2")
DISTORCOES = ("marg_x1.1", "marg_x1.2")
NOMES = ("es", "es_mu", "vs", "vs_mu", "acc_bloco", "acc_tok", "moda")


def amostrar(cab, h, ruido):
    ne = cab.norm_noise(cab.noise_embd(ruido))
    hs = cab.norm_hidden(cab.hidden_embd(h)).unsqueeze(1).expand(-1, ruido.shape[1], -1)
    for bloco in cab.mlp_blocks:
        ne = bloco(ne, hs)
    return cab.final_layer(ne)


def media_pares(x, pedaco=500):
    n, s = x.shape[0], 0.0
    for i in range(0, n, pedaco):
        s += float(torch.cdist(x[None, i:i + pedaco], x[None])[0].sum())
    return s / (n * (n - 1))


def variograma_esperado(x, p=0.5, pedaco=250):
    D = x.shape[1]
    acc = torch.zeros(D, D, device=x.device, dtype=torch.float64)
    for i in range(0, x.shape[0], pedaco):
        xx = x[i:i + pedaco]
        acc += (xx[:, :, None] - xx[:, None, :]).abs().pow(p).sum(0).double()
    return acc / x.shape[0]


def variogram_score(ex, y, p=0.5):
    D = y.shape[1]
    tri = torch.triu(torch.ones(D, D, dtype=torch.bool, device=y.device), 1)
    vy = (y[:, :, None] - y[:, None, :]).abs().pow(p).double()
    return float((((vy - ex[None]) ** 2) * tri).sum((1, 2)).mean())


def permutar(x, grupos, g):
    n, D = x.shape
    out = torch.empty_like(x)
    for ini in range(0, D, grupos):
        idx = torch.randperm(n, generator=g, device=x.device)
        out[:, ini:ini + grupos] = x[idx, ini:ini + grupos]
    return out


class Boot:
    def __init__(self, grupos, n, semente=0):
        self.u, self.inv = np.unique(grupos, return_inverse=True)
        rng = np.random.default_rng(semente)
        self.W = np.zeros((n, len(self.u)))
        for r in range(n):
            np.add.at(self.W[r], rng.integers(0, len(self.u), len(self.u)), 1)

    def s(self, v):
        return self.W @ np.bincount(self.inv, weights=np.asarray(v, dtype=np.float64), minlength=len(self.u))

    @staticmethod
    def ic(e):
        return [float(np.nanpercentile(e, 2.5)), float(np.nanpercentile(e, 97.5))]

    def rel(self, a, b):
        return {"valor": float(np.sum(a) / np.sum(b) - 1), "ic95": self.ic(self.s(a) / self.s(b) - 1)}

    def custo(self, met, braco, chave_es="es"):
        """ΔES_rel / q, q = queda relativa de acc_tok (pontual e réplicas)."""
        o, x = met["original"], met[braco]
        v = (np.sum(x[chave_es]) / np.sum(o[chave_es]) - 1) / (1 - np.sum(x["acc_tok"]) / np.sum(o["acc_tok"]))
        r = (self.s(x[chave_es]) / self.s(o[chave_es]) - 1) / (1 - self.s(x["acc_tok"]) / self.s(o["acc_tok"]))
        return float(v), r

    def razao(self, met, braco, chave_es="es"):
        vm, rm = self.custo(met, braco, chave_es)
        vp, rp = self.custo(met, "perm_total", chave_es)
        rr = rm / rp
        ri = rp / rm      # [revisor] inversa: denominador = custo_marg (estável); não troca de sinal se ΔES_perm ≈ 0
        return {"valor": float(vm / vp), "ic95": self.ic(rr),
                "inversa": {"valor": float(vp / vm), "ic95": self.ic(ri)},
                "custo_marg": {"valor": vm, "ic95": self.ic(rm)}, "custo_conj": {"valor": vp, "ic95": self.ic(rp)},
                "frac_replicas_razao_gt_1": float(np.nanmean(rr > 1)),
                "frac_replicas_inversa_lt_1": float(np.nanmean(ri < 1))}


def analisar(met, docs, n_boot):
    o = met["original"]
    res = {}
    for nome_boot, grupos in (("por_documento", np.asarray(docs)), ("por_posicao", np.arange(len(docs)))):
        bt = Boot(grupos, n_boot)
        r = {}
        for b in BRACOS[1:]:
            r[b] = {f"delta_rel_{k}": bt.rel(met[b][k], o[k]) for k in NOMES}
        for b in DISTORCOES:
            r[f"razao_{b}_sobre_perm"] = bt.razao(met, b, "es")
            r[f"razao_{b}_sobre_perm_es_mu"] = bt.razao(met, b, "es_mu")
        res[nome_boot] = r
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", default="m")
    ap.add_argument("--saida", required=True)
    ap.add_argument("--rapido", action="store_true")
    ap.add_argument("--por-doc", type=int, default=15, help="15 → ~900 posições (subconjunto das 1959 do C-calibração)")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--n-dec", type=int, default=1000, help="amostras decodificadas por braço")
    ap.add_argument("--pedaco-dec", type=int, default=250)
    ap.add_argument("--dispositivo", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dispositivo-backbone", default=None, help="padrão = --dispositivo (cpu na 3050)")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--n-bootstrap", type=int, default=5000)
    ap.add_argument("--semente", type=int, default=0)
    args = ap.parse_args()
    if args.rapido:
        args.por_doc, args.n, args.n_dec, args.n_bootstrap = 2, 300, 200, 200
    dev = args.dispositivo
    dev_bb = args.dispositivo_backbone or dev
    torch.set_num_threads(args.threads)
    torch.backends.cuda.matmul.allow_tf32 = False      # fp32 de verdade (GB10 permitiria TF32)
    torch.backends.cudnn.allow_tf32 = False
    t0 = time.time()
    tok = carregar_tokenizer(args.modelo)
    modelo = carregar_calm(args.modelo, device=dev_bb)          # fp32
    itens = posicoes_wikitext(tok, por_doc=args.por_doc)
    if args.rapido:
        itens = itens[:3]
    H, Y, docs, js = [], [], [], []
    with torch.no_grad():
        for it in itens:
            h = estados_ocultos(modelo, torch.tensor([it["ids"]], device=dev_bb))[0].float()
            H.append(h[[j - 1 for j in it["posicoes"]]].to(dev))
            Y.append(torch.tensor(np.asarray(it["ids"]).reshape(-1, K)[it["posicoes"]]))
            docs += [it["doc"]] * len(it["posicoes"])
            js += list(it["posicoes"])
    t_h = time.time() - t0
    modelo.transformer = None
    cab, ae = modelo.generative_head.to(dev).eval(), modelo.ae_model.to(dev).eval()
    if dev_bb != dev:
        torch.cuda.empty_cache() if dev_bb == "cuda" else None
    H, Y = torch.cat(H).to(dev), torch.cat(Y).to(dev)
    with torch.no_grad():
        lat = ae.encoder(input_ids=Y.reshape(1, -1))[0].float()
    mu, ls = torch.chunk(lat, 2, dim=-1)
    sig = torch.exp(ls)
    P, D, N = H.shape[0], mu.shape[1], args.n
    print(f"{args.modelo}: {P} posições em {len(set(docs))} documentos; h em {t_h:.0f}s ({dev_bb})", flush=True)
    met = {b: {k: np.zeros(P) for k in NOMES} for b in BRACOS}
    controle_marginais = np.zeros(P)
    with torch.no_grad():
        for p in range(P):
            # mesmo gerador do r4 (semente 0 → 4099·doc + j, igual também ao _val_ctrl_marginal)
            g = torch.Generator(device=dev).manual_seed(1_000_003 * args.semente + 4099 * docs[p] + js[p])
            ruido = torch.rand((1, N, cab.noise_size), generator=g, device=dev) - 0.5
            eps = torch.randn((N_ALVOS, D), generator=g, device=dev)
            X = amostrar(cab, H[p:p + 1], ruido)[0].float()
            m = X.mean(0, keepdim=True)
            xs = {"original": X, "perm_total": permutar(X, 1, g),
                  "marg_x1.1": m + 1.1 * (X - m), "marg_x1.2": m + 1.2 * (X - m)}
            controle_marginais[p] = float((xs["perm_total"].sort(0).values - X.sort(0).values).abs().max())
            y = mu[p][None] + sig[p][None] * eps
            for b, x in xs.items():
                dxx = media_pares(x)
                met[b]["es"][p] = float(torch.cdist(x[None], y[None])[0].mean()) - 0.5 * dxx
                met[b]["es_mu"][p] = float((x - mu[p]).norm(dim=-1).mean()) - 0.5 * dxx
                ex = variograma_esperado(x)
                met[b]["vs"][p] = variogram_score(ex, y)
                met[b]["vs_mu"][p] = variogram_score(ex, mu[p][None])
                t = decodificar_argmax(ae, x[:args.n_dec], args.pedaco_dec)
                ac = t == Y[p][None]
                met[b]["acc_bloco"][p] = float(ac.all(-1).float().mean())
                met[b]["acc_tok"][p] = float(ac.float().mean())
                _, c = torch.unique(t, dim=0, return_counts=True)
                met[b]["moda"][p] = float(c.max()) / t.shape[0]
            if p % 100 == 0:
                print(f"pos {p}/{P} ({time.time() - t0:.0f}s)", flush=True)
    res = {"modelo": args.modelo, "posicoes": P, "documentos": len(set(docs)), "n_amostras": N,
           "n_decodificadas": args.n_dec, "controle_marginais_max_abs_dif": float(controle_marginais.max()),
           "posicoes_com_acc_tok_pos": int((met["original"]["acc_tok"] > 0).sum()),
           "posicoes_com_acc_bloco_pos": int((met["original"]["acc_bloco"] > 0).sum())}
    res.update(analisar(met, docs, args.n_bootstrap))
    # critério registrado no PLANO.md (bootstrap por documento, braços ×1,1 e ×1,2).
    # [revisor, antes da execução] lido na razão INVERSA ι = custo_conj/custo_marg = 1/razao: com todas as réplicas
    # positivas é EXATAMENTE o mesmo critério (percentis de 1/x), mas não troca de sinal quando ΔES_perm ≈ 0
    # (ES cego à conjunta → ι ≈ 0, a favor da hipótese, em vez de "razão negativa → falsificada").
    #   confirma ⇔ teto IC(ι) ≤ 1/5 (≡ piso IC(razao) ≥ 5); falsifica ⇔ teto IC(ι) ≥ 1 (≡ IC(razao) contém 1)
    #   ou piso IC(ι) > 1/3 (≡ teto IC(razao) < 3); inválido se a régua marginal não tiver sinal (piso IC(custo_marg) ≤ 0).
    rd = res["por_documento"]
    inv = {b: rd[f"razao_{b}_sobre_perm"]["inversa"]["ic95"] for b in DISTORCOES}
    cm = {b: rd[f"razao_{b}_sobre_perm"]["custo_marg"]["ic95"] for b in DISTORCOES}
    q_perm = rd["perm_total"]["delta_rel_acc_tok"]
    res["criterio"] = {
        "perm_derruba_acc_tok_ic_exclui_0": bool(q_perm["ic95"][1] < 0),
        "regua_marginal_com_sinal_custo_marg_ic_gt_0": bool(all(v[0] > 0 for v in cm.values())),
        "confirma_razao_ge_5_nos_dois_bracos": bool(all(v[1] <= 0.2 for v in inv.values())),
        "relativa_razao_gt_1_nos_dois_bracos": bool(all(v[1] < 1 for v in inv.values())),
        "falsifica_ic_contem_1_ou_teto_lt_3": bool(any(inv[b][1] >= 1 or inv[b][0] > 1 / 3 for b in DISTORCOES)),
        "leitura": "na inversa ι = 1/razao (teto ≤ 0,2 confirma; teto ≥ 1 ou piso > 1/3 falsifica)",
    }
    c = res["criterio"]
    if not c["perm_derruba_acc_tok_ic_exclui_0"]:
        vered = "inválido (permutação não derruba acc_tok: denominador sem sinal)"
    elif not c["regua_marginal_com_sinal_custo_marg_ic_gt_0"]:
        vered = "inválido (régua marginal sem sinal: IC de ΔES_marg/q_marg toca 0)"
    elif c["confirma_razao_ge_5_nos_dois_bracos"]:
        vered = "confirmada (ES ≥5× mais caro por ponto de acc_tok nas marginais do que na conjunta, IC por documento)"
    elif c["falsifica_ic_contem_1_ou_teto_lt_3"]:
        vered = "falsificada (razão com IC contendo 1 ou teto < 3)"
    else:
        vered = "intermediária (razão > 1 com IC, mas IC inferior < 5)"
    res["veredito"] = vered
    res["medias"] = {b: {k: float(v.mean()) for k, v in met[b].items()} for b in BRACOS}
    print(json.dumps({k: res[k] for k in ("veredito", "criterio")}, indent=1, ensure_ascii=False), flush=True)
    for b in DISTORCOES:
        r = rd[f"razao_{b}_sobre_perm"]
        print(f"razão {b}/perm: {r['valor']:.2f} [{r['ic95'][0]:.2f}; {r['ic95'][1]:.2f}] | inversa "
              f"{r['inversa']['valor']:.3f} [{r['inversa']['ic95'][0]:.3f}; {r['inversa']['ic95'][1]:.3f}]", flush=True)
    salvar_json(Path(args.saida), {
        "meta": metadados(f"bk_sensibilidade-ES-escala: ES por ponto de acc_tok, conjunta × marginais (CALM-{args.modelo.upper()})",
                          revisao_hf={"modelo": revisao_checkpoint(args.modelo), "autoencoder": revisao_checkpoint("autoencoder")},
                          dispositivo=dev, dispositivo_backbone=dev_bb, segundos_total=time.time() - t0, segundos_h=t_h,
                          pico_memoria_gpu_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2) if dev == "cuda" else None),
        "config": {**vars(args), "precisao": "fp32 sem autocast, TF32 desligado",
                   "posicoes": "posicoes_wikitext(por_doc) do C-calibração (subconjunto das 1959 de por_doc=32)",
                   "ruido": "por posição: gerador em 1_000_003·semente + 4099·doc + j → rand(1,N,noise)−½, randn(100,D), "
                            "depois 128 randperm (perm_total)",
                   "bracos": "original; perm_total; marg_x1.1 = m+1,1(X−m); marg_x1.2 = m+1,2(X−m)",
                   "metrica_principal": "razao = [ΔES_rel(marg)/q(marg)] / [ΔES_rel(perm)/q(perm)], q = queda rel. de "
                                        "acc_tok; IC95 bootstrap por documento (5000)",
                   "es": "E‖X−y‖ − ½E_{i≠j}‖X_i−X_j‖, y = μ+σε (100) ou μ",
                   "vs": "variogram score p=0,5, pesos 1, Σ_{i<j}",
                   "decodificacao": "argmax do decoder nas primeiras n_dec amostras de cada braço"},
        "resumo": res,
        "por_posicao": {"doc": docs, "j": js, **{b: {k: v.tolist() for k, v in met[b].items()} for b in BRACOS}}})
    print("salvo em", args.saida, f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
