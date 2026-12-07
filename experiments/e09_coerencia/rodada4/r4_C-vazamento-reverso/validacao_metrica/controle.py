"""Validador adversarial (métrica) do r4_C-vazamento-reverso: normalização por token/char e subconjunto 100% no léxico."""
import json, os, re, sys, time
from pathlib import Path
AQUI = Path(__file__).resolve().parent; BASE = AQUI.parent
os.environ.setdefault("HF_HOME", str(BASE.parents[3] / "_dados" / "hf"))
sys.path.insert(0, str(BASE))
import numpy as np, torch
from amostrador_lm import AmostradorLM, preparar_cauda, retokenizar
from posicoes_c import carregar_conferido
from pontuar import pontuar_blocos
from calm_t6.upstream import carregar_tokenizer
from calm_t6.paths import WIKITEXT_TESTE
NPOS = int(sys.argv[1]) if len(sys.argv) > 1 else 80
dev = "cuda"
C = json.load(open(BASE.parents[2] / "_spark/calm-fila/r4_C-vazamento-reverso_calm.json"))
xl = {(l["doc"], l["j"]): l["blocos"] for l in C["resultado"]["xl"]}
tl = carregar_tokenizer("m"); itens, _ = carregar_conferido(tl)
pos = []
for it in itens:
    ids = it["ids"]; dec = lambda k, ids=ids: tl.decode(ids[:k], skip_special_tokens=True, clean_up_tokenization_spaces=False)
    for j, est in zip(it["posicoes"], it["estratos"]):
        if est != "aberta": continue
        cauda, ic = preparar_cauda(tl, ids[:4*j], dec)
        if cauda is None: continue
        pos.append(dict(doc=it["doc"], j=j, ctx=dec(4*j), cauda=cauda, ic=ic, xl=xl[(it["doc"], j)], ver=[list(ids[4*j:4*j+4])]))
rng = np.random.default_rng(1); pos = [pos[i] for i in sorted(rng.choice(len(pos), NPOS, replace=False))]
t0 = time.time()
lm = AmostradorLM("EleutherAI/pythia-410m", dev); g = torch.Generator(device=dev).manual_seed(4243)
for p in pos:
    conts = lm.amostrar(p["ctx"], 64, 8, 512, 64, g)[None]
    p["py"] = [list(b) for b in retokenizar(tl, p["cauda"], p["ic"], conts) if b is not None]
del lm; 
print("amostras", time.time()-t0, flush=True)
sc = AmostradorLM("EleutherAI/pythia-1b", dev)
PAL = re.compile(r"[A-Za-z]+")
lex = {w.strip().lower() for w in open("/usr/share/dict/american-english", errors="ignore")}
for l in WIKITEXT_TESTE.read_text().splitlines(): lex |= {w.lower() for w in PAL.findall(json.loads(l)["text"])}
out = []
for p in pos:
    r = {}
    for gname in ("xl", "py", "ver"):
        txt = [tl.decode(b, clean_up_tokenization_spaces=False) for b in p[gname] if all(t < 128000 for t in b)]
        txt = [t for t in txt if t.strip()]
        lps, toks = pontuar_blocos(sc, p["ctx"], txt)
        ntok = np.array([len(t) for t in toks]); nch = np.array([len(t.replace(" ", "")) or 1 for t in txt])
        lps = np.array(lps)
        # limpo: toda palavra (inclusive fragmento de borda) no léxico, e ≥1 palavra
        limpo = np.array([bool(PAL.findall(t)) and all(w.lower() in lex for w in PAL.findall(t)) for t in txt])
        r[gname] = dict(n=len(txt), med=float(np.median(lps)), med_tok=float(np.median(lps/ntok)), med_ch=float(np.median(lps/nch)),
                        ntok=float(np.mean(ntok)), frac_limpo=float(limpo.mean()),
                        med_limpo=float(np.median(lps[limpo])) if limpo.sum() >= 4 else None,
                        distintos=len(set(txt))/max(1, len(txt)))
    out.append(dict(doc=p["doc"], j=p["j"], **r))
print("total", time.time()-t0, flush=True)
json.dump(out, open(AQUI / "controle.json", "w"))
docs = np.array([o["doc"] for o in out])
def boot(v):
    v = np.array(v, float); ok = ~np.isnan(v); ud = np.unique(docs[ok]); b = np.random.default_rng(0); reps = []
    for _ in range(2000):
        s = b.choice(ud, len(ud)); reps.append(np.mean(np.concatenate([v[ok][docs[ok] == d] for d in s])))
    return round(float(np.nanmean(v)), 3), [round(float(x), 3) for x in np.percentile(reps, [2.5, 97.5])]
for k in ("med", "med_tok", "med_ch"):
    print(k, "XL", np.median([o["xl"][k] for o in out]), "Py", np.median([o["py"][k] for o in out]), "ver", np.median([o["ver"][k] for o in out]),
          "dif XL-Py", boot([o["xl"][k]-o["py"][k] for o in out]))
print("ntok XL", np.mean([o["xl"]["ntok"] for o in out]), "Py", np.mean([o["py"]["ntok"] for o in out]))
print("frac_limpo XL", np.mean([o["xl"]["frac_limpo"] for o in out]), "Py", np.mean([o["py"]["frac_limpo"] for o in out]))
d = [o["xl"]["med_limpo"]-o["py"]["med_limpo"] if o["xl"]["med_limpo"] is not None and o["py"]["med_limpo"] is not None else np.nan for o in out]
print("limpo: n", int(np.sum(~np.isnan(d))), "dif XL-Py", boot(d))
print("distintos XL", np.mean([o["xl"]["distintos"] for o in out]), "Py", np.mean([o["py"]["distintos"] for o in out]))
