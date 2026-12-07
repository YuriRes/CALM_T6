import json,numpy as np
d=json.load(open("<RAIZ_LINUX>/experimentos/_laco/fila3050/saidas/r5_E-escala-por-estrato.json"))
P=[p for p in d["por_posicao"] if p["med_m"] is not None and p["med_xl"] is not None and p["med_l"] is not None]
docs=np.array([p["doc"] for p in P]); w=np.array([p["w_ipw"] for p in P])
S=np.array([p["S1"] for p in P]); m=np.array([p["med_m"] for p in P]); l=np.array([p["med_l"] for p in P]); x=np.array([p["med_xl"] for p in P]); v=np.array([p["med_verdadeiro"] for p in P])
lp=np.log(np.array([p["p_ref_pythia1b"] for p in P]))
print("n",len(P))
def wmed(a,ww):
    o=np.argsort(a); c=np.cumsum(ww[o]); return a[o][np.searchsorted(c,c[-1]/2)]
def stat(idx,f):
    return f(idx)
ud=np.unique(docs); rng=np.random.default_rng(0)
def boot(f,B=2000):
    pt=f(np.arange(len(P))); bs=[]
    for _ in range(B):
        sd=rng.choice(ud,len(ud)); idx=np.concatenate([np.where(docs==q)[0] for q in sd]); bs.append(f(idx))
    return pt,np.percentile(bs,[2.5,97.5])
def I_med(diff):
    def f(idx):
        s=S[idx]; dd=diff[idx]; ww=w[idx]
        return wmed(dd[s=="topo"],ww[s=="topo"])-wmed(dd[s=="aberta"],ww[s=="aberta"])
    return f
print("I mediana ponderada XL-M", boot(I_med(x-m)))
print("I mediana ponderada XL-L", boot(I_med(x-l)))
# trimmed: drop positions where xl median == true block (copy) 
cx=np.abs(x-v)<0.05; cm=np.abs(m-v)<0.05; cl=np.abs(l-v)<0.05
for s in ["aberta","intermediaria","topo"]:
    k=S==s; print(s,"frac pos com mediana=bloco verdadeiro  M %.3f L %.3f XL %.3f"%(cm[k].mean(),cl[k].mean(),cx[k].mean()))
def I_mean_excl(diff,mask):
    def f(idx):
        s=S[idx]; dd=diff[idx]; ww=w[idx]; mk=mask[idx]
        a=(s=="topo")&mk; b=(s=="aberta")&mk
        return np.average(dd[a],weights=ww[a])-np.average(dd[b],weights=ww[b])
    return f
nocopy=~(cx|cm)
print("n topo sem copia",((S=="topo")&nocopy).sum())
print("I XL-M excluindo posicoes onde M ou XL tem mediana = verdadeiro", boot(I_mean_excl(x-m,nocopy)))
# continuous slope of (xl-m) on log p_ref, weighted
def slope(diff):
    def f(idx):
        X=np.vstack([np.ones(len(idx)),lp[idx]]).T; W=w[idx]
        b=np.linalg.lstsq(X*np.sqrt(W)[:,None],diff[idx]*np.sqrt(W),rcond=None)[0]; return b[1]
    return f
print("inclinacao (XL-M) por nat de log p_ref", boot(slope(x-m)))
print("inclinacao (L-M)", boot(slope(l-m)))
# relative: fraction of gap to verdadeiro closed? use gap to pythia410 not available per position. ratio (x-m)/(v-m)
for s in ["aberta","topo"]:
    k=S==s; print(s,"media ponderada (v-m)",np.average((v-m)[k],weights=w[k]))
