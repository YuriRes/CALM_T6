"""Validador adversarial (métrica) do achado r5_B-cabeca-vs-decoder/reprojecao. Só leitura do CALM_T6; saída local."""
import os, sys, json, time
from pathlib import Path
G1 = Path("<RAIZ_LINUX>/experimentos/_laco/rodada5/r5_B-cabeca-vs-decoder")
os.environ.setdefault("HF_HOME", str(G1.parents[3] / "_dados" / "hf"))
sys.path.insert(0, str(G1))
import numpy as np, torch
from scipy.stats import spearmanr, rankdata
import comum as C
t0 = time.time(); dev = "cuda"
from calm_t6.upstream import carregar_calm, carregar_tokenizer
tl = carregar_tokenizer("m")
sel, pos500, _, _ = C.posicoes_60(tl)
modelo = carregar_calm("m", device=dev)
cab, ae = modelo.generative_head, modelo.ae_model
dsel = {p["doc"] for p in sel}
docs_ids = {p["doc"]: p["ids_doc"] for p in pos500 if p["doc"] in dsel}
H = C.h_por_doc(modelo, docs_ids, dev)
X64 = C.amostras_r4(cab, H, sel, dev)
rows = []
with torch.no_grad():
    for p in sel:
        X = X64[(p["doc"], p["j"])]
        y = torch.tensor(p["y"], device=dev)
        mu, _ = C.codificar(ae, y[None], dev); mu = mu[0]
        lg = C.logits_dec(ae, X).log_softmax(-1)
        bl = lg.argmax(-1)
        conf = lg.max(-1).values.sum(-1)          # log p_dec do argmax (confiança do decoder)
        mrep, _ = C.codificar(ae, bl, dev)
        rows.append(dict(doc=p["doc"], j=p["j"], bl=bl.cpu().numpy(),
                         reproj=(X - mrep).norm(dim=1).cpu().numpy(),
                         dm=(X - X.mean(0)).norm(dim=1).cpu().numpy(),
                         dmu=(X - mu).norm(dim=1).cpu().numpy(),
                         conf=conf.cpu().numpy(), ctx=p["ctx"]))
print("calm ok", time.time() - t0, flush=True)
del modelo, cab, ae, H, X64; torch.cuda.empty_cache()
sc = C.Pontuador(dev); lex = C.lexico()
for r, p in zip(rows, sel):
    o = sc.pontuar(tl, p["ctx"], {"c": r["bl"]})["c"]
    r["lp"] = np.array([np.nan if v is None else v for v in o["lp"]], float)
    r["ntok"] = np.array([np.nan if v is None else v for v in o["ntok"]], float)
    oov = []
    for t in o["txt"]:
        if t is None: oov.append(np.nan); continue
        ws = C.palavras_completas(p["ctx"], t)
        oov.append(float(sum(w.lower() not in lex for w in ws)))
    r["oov"] = np.array(oov)
    ctxids = set(tl(p["ctx"])["input_ids"][-256:])
    r["copia"] = np.array([np.mean([int(t) in ctxids for t in b]) for b in r["bl"]])
    r["dup"] = np.array([sum((r["bl"] == b).all(1)) - 1 for b in r["bl"]], float)
print("pythia ok", time.time() - t0, flush=True)
out = {"rows": [{k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in r.items() if k != "ctx"} for r in rows]}
json.dump(out, open(G1.parent / "_val_reproj_metrica/dados.json", "w"))
print("fim", time.time() - t0)
