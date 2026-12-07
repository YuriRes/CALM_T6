import json,numpy as np
from math import comb
d=json.load(open("<RAIZ_LINUX>/experimentos/_laco/fila3050/saidas/r5_C-vazamento-cabecas.json"))
V=d["vazamento"]
for k in ["b-oficial","c-oficial","c-b","oficial-verdadeiro"]: print(k,V[k]["media"])
for nn in [8,64,128]:
  c=d["cobertura"][f"cobertura_n{nn}"]; print(nn,{k:c[k] for k in c if "/" in k})
for k in ["b/oficial","c/oficial"]: print(k,d["cobertura"][k])
rng=np.random.default_rng(12345); B=5000
def boot_mean(docs,x):
  ud=np.unique(docs); idx={u:np.where(docs==u)[0] for u in ud}; out=[]
  for _ in range(B):
    s=rng.choice(ud,len(ud)); ii=np.concatenate([idx[u] for u in s]); out.append(x[ii].mean())
  return x.mean(),np.percentile(out,[2.5,97.5])
def boot_ratio(docs,a,b):
  ud=np.unique(docs); idx={u:np.where(docs==u)[0] for u in ud}; out=[]
  for _ in range(B):
    s=rng.choice(ud,len(ud)); ii=np.concatenate([idx[u] for u in s]); out.append(a[ii].sum()/b[ii].sum())
  return a.sum()/b.sum(),np.percentile(out,[2.5,97.5])
P=d["por_posicao_vazamento"]; docs=np.array([p["doc"] for p in P])
m={a:np.array([p[a]["med"] if p[a]["med"] is not None else np.nan for p in P]) for a in ["oficial","b","c"]}
print("nan",{a:np.isnan(m[a]).sum() for a in m}, "validas min",{a:min(p[a]["n_validas"] for p in P) for a in m})
print("MEU vaz b-of",boot_mean(docs,m["b"]-m["oficial"]))
print("MEU vaz c-of",boot_mean(docs,m["c"]-m["oficial"]))
print("MEU vaz c-b",boot_mean(docs,m["c"]-m["b"]))
print("verdadeiro keys",[k for k in P[0] if k not in("oficial","b","c")])
C=d["por_posicao_cobertura"]; docs=np.array([p["doc"] for p in C]); N=512
K={a:np.array([p[a]["K"] for p in C]) for a in ["oficial","b","c"]}
def cob(Kv,n): return np.array([1-comb(N-k,n)/comb(N,n) for k in Kv])
for n in [8,64,128]:
  for a in ["b","c"]: print("MEU cob",n,a,boot_ratio(docs,cob(K[a],n),cob(K["oficial"],n)))
for a in ["b","c"]:
  print("MEU acc",a,boot_ratio(docs,K[a].astype(float),K["oficial"].astype(float)))
  for f in ["es","c4"]:
    x={b:np.array([p[b][f] for p in C]) for b in ["oficial",a]}
    print("MEU",f,a,boot_ratio(docs,x[a],x["oficial"]))
print("K>0 qualquer braço",((K["oficial"]>0)|(K["b"]>0)|(K["c"]>0)).sum(), "of>0",(K["oficial"]>0).sum(),"b>0",(K["b"]>0).sum())
print("Kb>Kof",(K["b"]>K["oficial"]).sum(),(K["b"]>K["oficial"]).mean(),"Kb<Kof",(K["b"]<K["oficial"]).sum())
print("sum K",{a:K[a].sum() for a in K})
