"""r4_C-sensibilidade-ES-a-conjunta (rodada 4, N1, RTX 3050): permutar coordenadas de z entre amostras mexe no ES?

CALM-M, teacher forcing nas posições do C-calibração (WikiText-103 teste, posicoes_wikitext(por_doc=6) ⊂ por_doc=32).
Para cada posição, N = 2000 amostras da cabeça oficial (fp32, ruído fixo por posição). Três braços PAREADOS, construídos
das MESMAS amostras:
  original      X
  perm_total    cada coordenada d de z permutada de forma independente entre as N amostras (marginais exatas,
                dependência entre dimensões destruída)
  perm_bloco32  uma permutação por grupo de 32 dimensões (dependência dentro do grupo preservada; dose intermediária)
Métricas por posição: ES contra o alvo ruidoso μ+σε (100 sorteios fixos) e contra μ; variogram score p = 0,5 (pesos 1,
média nos 100 alvos ruidosos e também com y = μ); decodificação argmax das primeiras `n_dec` amostras → acc_bloco,
acc_tok, fração no bloco-moda, blocos distintos, colisão C4.
Memória (≤3 GB na 3050): o backbone roda na CPU (fp32) só para extrair h; na GPU ficam só a cabeça e o autoencoder.
Uso: python rodar.py --saida X.json [--rapido] [--por-doc 6] [--n 2000] [--n-dec 1000] [--dispositivo cuda]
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
BRACOS = ("original", "perm_bloco32", "perm_total")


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
    """E_X |X_i − X_j|^p para todos os pares de dimensões (D, D)."""
    D = x.shape[1]
    acc = torch.zeros(D, D, device=x.device, dtype=torch.float64)
    for i in range(0, x.shape[0], pedaco):
        xx = x[i:i + pedaco]
        acc += (xx[:, :, None] - xx[:, None, :]).abs().pow(p).sum(0).double()
    return acc / x.shape[0]


def variogram_score(ex, y, p=0.5):
    """y (R, D) → média em r de Σ_{i<j} (|y_i − y_j|^p − E|X_i − X_j|^p)²."""
    D = y.shape[1]
    tri = torch.triu(torch.ones(D, D, dtype=torch.bool, device=y.device), 1)
    vy = (y[:, :, None] - y[:, None, :]).abs().pow(p).double()
    return float((((vy - ex[None]) ** 2) * tri).sum((1, 2)).mean())


def colisao(t):
    n = t.shape[0]
    _, c = torch.unique(t, dim=0, return_counts=True)
    c = c.double()
    return float((c * (c - 1)).sum() / (n * (n - 1))), int(c.numel()), float(c.max() / n)


def permutar(x, grupos, g):
    """Uma permutação das N amostras por grupo de dimensões."""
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

    def ic(self, e):
        return [float(np.nanpercentile(e, 2.5)), float(np.nanpercentile(e, 97.5))]

    def rel(self, a, b):
        """Σa/Σb − 1."""
        return {"valor": float(np.sum(a) / np.sum(b) - 1), "ic95": self.ic(self.s(a) / self.s(b) - 1)}

    def sensibilidade(self, acc_x, acc_o, es_x, es_o):
        """(Δacc relativo)/(ΔES relativo), com Δacc = 1 − Σacc_x/Σacc_o (queda) e ΔES = Σes_x/Σes_o − 1 (subida)."""
        num = 1 - self.s(acc_x) / self.s(acc_o)
        den = self.s(es_x) / self.s(es_o) - 1
        v = (1 - np.sum(acc_x) / np.sum(acc_o)) / (np.sum(es_x) / np.sum(es_o) - 1)
        return {"valor": float(v), "ic95": self.ic(num / den)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", default="m")
    ap.add_argument("--saida", required=True)
    ap.add_argument("--rapido", action="store_true")
    ap.add_argument("--por-doc", type=int, default=6, help="6 → ~372 posições (subconjunto das 1959 do C-calibração)")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--n-dec", type=int, default=1000, help="amostras decodificadas por braço")
    ap.add_argument("--pedaco-dec", type=int, default=250)
    ap.add_argument("--dispositivo", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--n-bootstrap", type=int, default=5000)
    ap.add_argument("--semente", type=int, default=0)
    args = ap.parse_args()
    if args.rapido:
        args.por_doc, args.n, args.n_dec, args.n_bootstrap = 2, 300, 200, 200
    torch.set_num_threads(args.threads)
    t0 = time.time()
    dev = args.dispositivo
    tok = carregar_tokenizer(args.modelo)
    modelo = carregar_calm(args.modelo, device="cpu")          # backbone fp32 na CPU (memória da 3050)
    itens = posicoes_wikitext(tok, por_doc=args.por_doc)
    if args.rapido:
        itens = itens[:3]
    H, Y, docs, js = [], [], [], []
    with torch.no_grad():
        for it in itens:
            h = estados_ocultos(modelo, torch.tensor([it["ids"]]))[0].float()
            H.append(h[[j - 1 for j in it["posicoes"]]])
            Y.append(torch.tensor(np.asarray(it["ids"]).reshape(-1, K)[it["posicoes"]]))
            docs += [it["doc"]] * len(it["posicoes"])
            js += list(it["posicoes"])
    t_h = time.time() - t0
    modelo.transformer = None
    cab, ae = modelo.generative_head.to(dev).eval(), modelo.ae_model.to(dev).eval()
    H, Y = torch.cat(H).to(dev), torch.cat(Y).to(dev)
    with torch.no_grad():
        lat = ae.encoder(input_ids=Y.reshape(1, -1))[0].float()
    mu, ls = torch.chunk(lat, 2, dim=-1)
    sig = torch.exp(ls)
    P, D, N = H.shape[0], mu.shape[1], args.n
    print(f"{P} posições; h na CPU em {t_h:.0f}s", flush=True)
    nomes = ("es", "es_mu", "vs", "vs_mu", "acc_bloco", "acc_tok", "moda", "distintos", "c4", "acc_bloco_moda_e_alvo")
    met = {b: {k: np.zeros(P) for k in nomes} for b in BRACOS}
    controle_marginais = np.zeros(P)
    with torch.no_grad():
        for p in range(P):
            g = torch.Generator(device=dev).manual_seed(1_000_003 * args.semente + 4099 * docs[p] + js[p])
            ruido = torch.rand((1, N, cab.noise_size), generator=g, device=dev) - 0.5
            eps = torch.randn((N_ALVOS, D), generator=g, device=dev)
            X = amostrar(cab, H[p:p + 1], ruido)[0].float()
            xs = {"original": X, "perm_bloco32": permutar(X, 32, g), "perm_total": permutar(X, 1, g)}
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
                c4, nd, moda = colisao(t)
                met[b]["c4"][p], met[b]["distintos"][p], met[b]["moda"][p] = c4, nd, moda
                u, c = torch.unique(t, dim=0, return_counts=True)
                met[b]["acc_bloco_moda_e_alvo"][p] = float(bool((u[c.argmax()] == Y[p]).all()))
            if p % 50 == 0:
                print(f"pos {p}/{P} ({time.time() - t0:.0f}s)", flush=True)
    # ---------------- análise (bootstrap por posição: principal, como registrado; por documento: sensibilidade)
    o = met["original"]
    res = {"posicoes": P, "documentos": len(set(docs)), "n_amostras": N, "n_decodificadas": args.n_dec,
           "controle_marginais_max_abs_dif": float(controle_marginais.max())}
    for nome_boot, grupos in (("por_posicao", np.arange(P)), ("por_documento", np.asarray(docs))):
        bt = Boot(grupos, args.n_bootstrap)
        r = {}
        for b in ("perm_bloco32", "perm_total"):
            x = met[b]
            r[b] = {f"delta_rel_{k}": bt.rel(x[k], o[k]) for k in nomes if k not in ("acc_bloco_moda_e_alvo",)}
            r[b]["sensibilidade_acc_bloco_sobre_es"] = bt.sensibilidade(x["acc_bloco"], o["acc_bloco"], x["es"], o["es"])
            r[b]["sensibilidade_moda_sobre_es"] = bt.sensibilidade(x["moda"], o["moda"], x["es"], o["es"])
        res[nome_boot] = r
    pt = res["por_posicao"]["perm_total"]
    pb = res["por_posicao"]["perm_bloco32"]
    des = pt["delta_rel_es"]
    dacc = pt["delta_rel_acc_bloco"]
    dmoda = pt["delta_rel_moda"]
    dvs = pt["delta_rel_vs"]
    prev = {"es_muda_le_1pc_com_ic": bool(abs(des["ic95"][0]) <= 0.01 and abs(des["ic95"][1]) <= 0.01),
            "acc_bloco_cai_ge_30pc_ic_exclui_0": bool(dacc["valor"] <= -0.30 and dacc["ic95"][1] < 0),
            "moda_cai_ge_30pc_ic_exclui_0": bool(dmoda["valor"] <= -0.30 and dmoda["ic95"][1] < 0),
            "vs_separa_ge_5pc": bool(abs(dvs["valor"]) >= 0.05 and (dvs["ic95"][0] > 0 or dvs["ic95"][1] < 0)),
            "falsifica_es_sobe_ge_5pc": bool(des["valor"] >= 0.05)}

    def entre(k):
        a, m, z = 0.0, pb[f"delta_rel_{k}"]["valor"], pt[f"delta_rel_{k}"]["valor"]
        return bool(min(a, z) - 1e-12 <= m <= max(a, z) + 1e-12)
    mono = {k: entre(k) for k in ("es", "acc_bloco", "moda", "vs")}
    if prev["falsifica_es_sobe_ge_5pc"]:
        vered = "falsificada (ES sobe >= 5%: o ES não é cego à conjunta no CALM-M)"
    elif prev["es_muda_le_1pc_com_ic"] and prev["acc_bloco_cai_ge_30pc_ic_exclui_0"]:
        vered = "ES cego à conjunta (confirmada)" + ("" if mono["es"] and mono["acc_bloco"] else " — dose intermediária fora da ordem")
    else:
        vered = "intermediario"
    res.update({"previsoes": prev, "monotonicidade_dose": mono, "veredito": vered,
                "medias": {b: {k: float(v.mean()) for k, v in met[b].items()} for b in BRACOS}})
    print(json.dumps({k: res[k] for k in ("veredito", "previsoes", "monotonicidade_dose", "medias")}, indent=1), flush=True)
    salvar_json(Path(args.saida), {
        "meta": metadados("r4 C-sensibilidade-ES-a-conjunta: permutação de coordenadas de z entre amostras (CALM-M)",
                          revisao_hf={"modelo": revisao_checkpoint(args.modelo), "autoencoder": revisao_checkpoint("autoencoder")},
                          dispositivo=dev, segundos_total=time.time() - t0, segundos_h_cpu=t_h,
                          pico_memoria_gpu_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2) if dev == "cuda" else None),
        "config": {**vars(args), "precisao": "fp32 (h na CPU, cabeça e AE na GPU, sem autocast)",
                   "posicoes": "posicoes_wikitext(por_doc) do C-calibração (subconjunto das 1959)",
                   "ruido": "por posição: gerador semeado em 1_000_003·semente + 4099·doc + j → rand(1,N,64)−½, randn(100,D), "
                            "depois as permutações (perm_bloco32: 4 randperm; perm_total: 128 randperm)",
                   "es": "E‖X−y‖ − ½E_{i≠j}‖X_i−X_j‖ com todas as N amostras; y = μ+σε (100) ou μ",
                   "vs": "variogram score p=0,5, pesos 1, Σ_{i<j}; média nos 100 alvos ruidosos (vs) ou y = μ (vs_mu)",
                   "decodificacao": "argmax do decoder nas primeiras n_dec amostras de cada braço"},
        "resumo": res,
        "por_posicao": {"doc": docs, "j": js, **{b: {k: v.tolist() for k, v in met[b].items()} for b in BRACOS}}})
    print("salvo em", args.saida, f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
