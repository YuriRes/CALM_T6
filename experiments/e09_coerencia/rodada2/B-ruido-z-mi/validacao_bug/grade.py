import sys, json, time, numpy as np, torch
from pathlib import Path
B = Path("<RAIZ_LINUX>/experimentos/_laco/rodada2/B-ruido-z-mi")
sys.path.insert(0, str(B))
from medidas import correlacao_total, permutar_colunas
from calm_t6.brier import decodificar_argmax
from calm_t6.upstream import carregar_autoencoder
NP = int(sys.argv[1]); KS = [1.5, 2.0, 2.5, 3.0, 3.4]
dev = "cuda"
ae = carregar_autoencoder(device=dev)
meta = json.loads((B/"fontes/fontes_meta.json").read_text()); Rall = np.load(B/"fontes/fontes.npz")["R"]
c = json.load(open("<RAIZ_LINUX>/experimentos/_spark/calm-fila/r1_C-quimeras-pmi.json"))
hcab = {}
for l in c["por_posicao"]:
    hcab.setdefault((l["doc"], l["j"]), []).append(sum(l["h_marg_mm"]) if isinstance(l["h_marg_mm"], list) else l["h_marg_mm"])
def medir(b, s):
    rng = np.random.default_rng(s); x = correlacao_total(b); xp = correlacao_total(permutar_colunas(b, rng))
    return x["mi_pares_soma_mm"] - xp["mi_pares_soma_mm"], x["h_marg_soma_mm"]
out = []
t0 = time.time()
for i, m in enumerate(meta["posicoes"][:NP]):
    R = np.asarray(Rall[i], dtype=np.int64)
    with torch.no_grad():
        lat = ae.encoder(input_ids=torch.from_numpy(R).to(dev).reshape(1, -1))[0]
    mu, ls = torch.chunk(lat, 2, dim=-1); sig = torch.exp(ls)
    g = torch.Generator().manual_seed(200_000 + 1000 * m["doc"] + m["j"]); eps = torch.randn(mu.shape, generator=g).to(dev)
    s = 300_000 + 1000 * m["doc"] + m["j"]
    row = {"doc": m["doc"], "j": m["j"], "R": medir(R, s), "cab_exc": m["cab_exc_mi_n2000"], "cab_h": float(np.mean(hcab[(m["doc"], m["j"])]))}
    for k in KS:
        with torch.no_grad():
            D = decodificar_argmax(ae, mu + k * sig * eps, 500).cpu().numpy()
        row[str(k)] = medir(D, s) + (float((D == R).mean()),)
    out.append(row)
print("t", time.time() - t0)
Rx = np.array([r["R"][0] for r in out]); print("R h_marg", np.mean([r["R"][1] for r in out]))
print("cab razao", sum(r["cab_exc"] for r in out) / Rx.sum(), "cab h_marg", np.mean([r["cab_h"] for r in out]))
for k in KS:
    e = np.array([r[str(k)][0] for r in out]); print(k, "razao", e.sum() / Rx.sum(), "h_marg", np.mean([r[str(k)][1] for r in out]), "acc", np.mean([r[str(k)][2] for r in out]))
json.dump(out, open(B/"_validacao_bug/grade.json", "w"))
