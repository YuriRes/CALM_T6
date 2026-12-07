"""Validação adversarial (interpretação) de C-quimeras-pmi: um LM discreto (GPT-2, contexto real) passa no
mesmo critério? Amostra 2000 continuações de 4 tokens do GPT-2 condicionadas no contexto (últimos CTX tokens),
mede excesso de MI por pares sobre o permutado; referência = 2000 blocos do WikiText-103 treino (tokenizador
GPT-2) que seguem o mesmo token anterior. Razão GPT2/ref como no CALM. CPU."""
import sys, json, time, glob
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from medidas import correlacao_total, permutar_colunas
from transformers import GPT2LMHeadModel, GPT2TokenizerFast
torch.set_num_threads(6)
K, N, CTX, LOTE = 4, 2000, int(sys.argv[1]), 250
NDOCS, PORDOC, MAXDOCS_TREINO = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
t0 = time.time()
tok = GPT2TokenizerFast.from_pretrained("gpt2"); m = GPT2LMHeadModel.from_pretrained("gpt2").eval()
eos = tok.eos_token_id
# referência
import pyarrow.parquet as pq, re
TIT = re.compile(r"^ = [^=].* = $")
arqs = sorted(glob.glob("<RAIZ_LINUX>/experimentos/_laco/rodada1/C-quimeras-pmi/_saida_dados/**/train-*.parquet", recursive=True))
docs, atual = [], []
for a in arqs:
    for l in pq.read_table(a).column("text").to_pylist():
        if TIT.match(l.rstrip("\n")):
            if atual: docs.append("".join(atual))
            atual = [l]
        else: atual.append(l)
        if len(docs) >= MAXDOCS_TREINO: break
    if len(docs) >= MAXDOCS_TREINO: break
Bs, As = [], []
for i in range(0, len(docs), 1000):
    for ids in tok(docs[i:i+1000])["input_ids"]:
        ids = np.asarray([eos] + ids, dtype=np.int64); ids = ids[: len(ids) - len(ids) % K]; nb = len(ids)//K
        if nb < 2: continue
        b = ids.reshape(nb, K); Bs.append(b[1:]); As.append(b[:-1, -1])
B = np.concatenate(Bs); A = np.concatenate(As); ordem = np.argsort(A, kind="stable"); Ao = A[ordem]
print(f"ref: {len(docs)} docs, {len(B)} blocos ({time.time()-t0:.0f}s)", flush=True)
rng = np.random.default_rng(0)
def ref_classe(prev):
    ini, fim = np.searchsorted(Ao, prev, "left"), np.searchsorted(Ao, prev, "right")
    if fim - ini < N: return None
    idx = ordem[ini:fim]; r = []
    for _ in range(3):
        s = B[rng.choice(idx, N, replace=False)]
        x, xp = correlacao_total(s), correlacao_total(permutar_colunas(s, rng))
        r.append((x["mi_pares_soma_mm"] - xp["mi_pares_soma_mm"], x["h_marg_soma_mm"], x["tc_mm"] - xp["tc_mm"]))
    return np.mean(r, 0)
from calm_t6.paths import WIKITEXT_TESTE
teste = [json.loads(l)["text"] for l in WIKITEXT_TESTE.read_text(encoding="utf-8").splitlines()]
linhas = []
for d, texto in enumerate(teste[:NDOCS]):
    ids = [eos] + tok(texto)["input_ids"][:1023]; ids = ids[: len(ids) - len(ids) % K]; nb = len(ids)//K
    perm = np.random.default_rng(d).permutation(np.arange(1, nb))
    for j in sorted(int(x) for x in perm[:PORDOC]):
        prev = ids[4*j-1]; rr = ref_classe(prev)
        if rr is None: continue
        ctx = torch.tensor([ids[max(0, 4*j-CTX):4*j]])
        with torch.no_grad():
            out = m(ctx, use_cache=True); lp0 = out.logits[0, -1]; pkv0 = out.past_key_values
            amostras = []
            g = torch.Generator().manual_seed(d*1000+j)
            for _ in range(N // LOTE):
                pkv = tuple((k.expand(LOTE, -1, -1, -1).contiguous(), v.expand(LOTE, -1, -1, -1).contiguous()) for k, v in pkv0)
                logits = lp0.expand(LOTE, -1); seq = []
                for t in range(K):
                    x = torch.multinomial(torch.softmax(logits, -1), 1, generator=g); seq.append(x)
                    if t < K-1:
                        o = m(x, past_key_values=pkv, use_cache=True); pkv = o.past_key_values; logits = o.logits[:, -1]
                amostras.append(torch.cat(seq, 1).numpy())
        b = np.concatenate(amostras)
        x, xp = correlacao_total(b), correlacao_total(permutar_colunas(b, rng))
        linhas.append({"doc": d, "j": j, "exc_mi_lm": x["mi_pares_soma_mm"] - xp["mi_pares_soma_mm"],
                       "hmarg_lm": x["h_marg_soma_mm"], "exc_tc_lm": x["tc_mm"] - xp["tc_mm"],
                       "distintos": int(len(np.unique(b, axis=0))),
                       "exc_mi_ref": float(rr[0]), "hmarg_ref": float(rr[1]), "exc_tc_ref": float(rr[2])})
        print(d, j, len(linhas), f"{time.time()-t0:.0f}s", flush=True)
    print(d, len(linhas), f"{time.time()-t0:.0f}s", flush=True)
    json.dump(linhas, open(Path(__file__).parent / f"gpt2_ctx{CTX}_parcial.json", "w"))
por = {}
for l in linhas: por.setdefault(l["doc"], []).append(l)
def razao(ls, a, b): return sum(l[a] for l in ls) / sum(l[b] for l in ls)
docsk = list(por); est = []
for _ in range(2000):
    esc = rng.choice(len(docsk), len(docsk)); ls = [l for i in esc for l in por[docsk[i]]]; est.append(razao(ls, "exc_mi_lm", "exc_mi_ref"))
res = {"ctx": CTX, "posicoes": len(linhas), "razao_exc_mi_lm_ref": razao(linhas, "exc_mi_lm", "exc_mi_ref"),
       "ic95": [float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5))],
       "exc_mi_lm_media": float(np.mean([l["exc_mi_lm"] for l in linhas])), "exc_mi_ref_media": float(np.mean([l["exc_mi_ref"] for l in linhas])),
       "hmarg_lm": float(np.mean([l["hmarg_lm"] for l in linhas])), "hmarg_ref": float(np.mean([l["hmarg_ref"] for l in linhas])),
       "razao_norm": float(np.mean([l["exc_mi_lm"]/l["hmarg_lm"] for l in linhas]) / np.mean([l["exc_mi_ref"]/l["hmarg_ref"] for l in linhas])),
       "razao_exc_tc": razao(linhas, "exc_tc_lm", "exc_tc_ref"), "distintos_media": float(np.mean([l["distintos"] for l in linhas]))}
print(json.dumps(res, indent=1))
json.dump({"resumo": res, "linhas": linhas}, open(Path(__file__).parent / f"gpt2_ctx{CTX}.json", "w"))
