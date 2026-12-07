import json, math, numpy as np
from collections import defaultdict, Counter
L="<RAIZ_LINUX>/experimentos/_laco/"
R=json.load(open(L+"fila3050/saidas/r5_G-reverso-como-juiz.json"))
sc={(i["rodada"],i["id"]):i for i in R["itens"]}
def rep4(t):
    w=t.lower().split(); seen=set(); rep=0; n=0
    for i in range(len(w)-3):
        g=tuple(w[i:i+4]); rep+=g in seen; seen.add(g); n+=1
    return rep/max(n,1)
lab={}; items={}; div=0; npar=0
for r in (2,3,4):
    p=L+f"rodada{r}/julgamento/"
    gab=json.load(open(p+"_chave/gabarito.json"))["gabarito"]
    tx={}
    for l in open(p+"textos.jsonl",encoding="utf-8"):
        x=json.loads(l); tx[x["id"]]=x
    nj=json.load(open(p+"notas_juizes.json"))
    juizes=[{j["id"]:j for j in J["julgamentos"] if "id" in j} for J in nj]
    if r==3: juizes=[j for j in juizes if len(j)>50]
    for iid,x in tx.items():
        g=gab[iid]
        if "CTRL-identico" in g["conjunto"]: continue
        ys=[1 if j[iid]["escolha"]=="A" else 0 for j in juizes if iid in j and j[iid].get("escolha") in ("A","B")]
        k=(f"R{r}",iid)
        pk=str(g.get("prompt") or g.get("prompt_id")); pk=pk if ":" in pk else "p16:"+pk
        items[k]=dict(conj=g["conjunto"],pk=pk,drep=rep4(x["texto_A"])-rep4(x["texto_B"]),ys=ys,lenA=len(x["texto_A"]),lenB=len(x["texto_B"]))
print("itens",len(items),"faltando no json",[k for k in items if k not in sc][:5], "extras", len(set(sc)-set(items)))
print("conjuntos:",sorted(Counter(v["conj"] for v in items.values()).items()))
# check drep agrees
bad=[k for k in items if abs(items[k]["drep"]-sc[k]["d_rep4"])>1e-12]; print("drep divergente",len(bad))
M=["gpt2_bruta","gpt2_dedup","ctl_bruta","ctl_dedup","rev_bruta","rev_dedup"]
# recompute d from per-side values
bd=0
for k,s in sc.items():
    for m in M:
        a,b=m.split("_"); 
        av=s[f"{a}_A"][b]; bv=s[f"{a}_B"][b]
        d=(av if av is not None else float('nan'))-(bv if bv is not None else float('nan'))
        sd=s[f"d_{m}"]; sd=float('nan') if sd is None else sd
        if not (math.isnan(d) and math.isnan(sd)) and abs(d-sd)>1e-12: bd+=1
print("d divergente",bd)
def fin(k):
    s=sc[k]
    return all(s[f"d_{m}"] is not None and np.isfinite(s[f"d_{m}"]) for m in M)
nf=[k for k in items if not fin(k)]; print("nao finitos",nf,[ (items[k]["lenA"],items[k]["lenB"], {m:sc[k][f'd_{m}'] for m in M}) for k in nf])
U=[]
for k,v in items.items():
    if not fin(k) or not v["ys"]: continue
    m=np.mean(v["ys"])
    if m==0.5: div+=1; continue
    U.append((k,float(m>0.5)))
print("U",len(U),"divididos",div)
def choose(k,rule):
    s=sc[k]; dr=items[k]["drep"]
    if rule=="hib": return float(dr<0) if abs(dr)>0.05 else float(s["d_gpt2_bruta"]<0)
    if rule=="rep4": return 0.5 if dr==0 else float(dr<0)
    return float(s["d_"+rule]<0)
def acc(c,y): return 0.5 if c==0.5 else float(c==y)
rng=np.random.default_rng(12345)
def boot(sub,B=4000):
    ks=[k for k,y in sub]; g=np.array([items[k]["pk"] for k in ks]); ug=np.unique(g)
    gi=np.searchsorted(ug,g)
    C=np.stack([np.bincount(rng.integers(0,len(ug),len(ug)),minlength=len(ug)) for _ in range(B)])
    W=C[:,gi]
    return W,len(ug)
def rep(sub,name):
    if not sub: return
    W,ng=boot(sub)
    A={r:np.array([acc(choose(k,r),y) for k,y in sub]) for r in ["hib","rev_dedup","rev_bruta","ctl_dedup","gpt2_dedup","gpt2_bruta","rep4"]}
    ci=lambda v:np.percentile((W@v)/W.sum(1),[2.5,97.5]).round(3)
    print(f"== {name}: n={len(sub)} prompts={ng}")
    for r,v in A.items(): print(f"  {r:10s} {v.mean():.3f} {ci(v)}  dif {(v-A['hib']).mean():+.3f} {ci(v-A['hib'])}")
    print("  rev_dedup-rev_bruta",round((A['rev_dedup']-A['rev_bruta']).mean(),3),ci(A['rev_dedup']-A['rev_bruta']))
    print("  rev_dedup-ctl_dedup",round((A['rev_dedup']-A['ctl_dedup']).mean(),3),ci(A['rev_dedup']-A['ctl_dedup']))
PY=("H-P","P-XL","P-M","P1puro")
rep(U,"todos")
rep([u for u in U if "XLT1" not in items[u[0]]["conj"]],"fora_XLT1")
rep([u for u in U if not any(s in items[u[0]]["conj"] for s in PY)],"sem_pythia")
rep([u for u in U if abs(items[u[0]]["drep"])<=0.05],"|drep|<=0.05")
for r in ("R2","R3","R4"): rep([u for u in U if u[0][0]==r],r)
# unidade juiz-par
par=[(k,float(y)) for k,v in items.items() if fin(k) for y in v["ys"]]
print("juiz_par n",len(par),"hib",np.mean([acc(choose(k,"hib"),y) for k,y in par]).round(4),"rev",np.mean([acc(choose(k,"rev_dedup"),y) for k,y in par]).round(4))
sp=[(k,y) for k,y in par if not any(s in items[k]["conj"] for s in PY)]
print("juiz_par sem pythia hib",np.mean([acc(choose(k,"hib"),y) for k,y in sp]).round(4),"rev",np.mean([acc(choose(k,"rev_dedup"),y) for k,y in sp]).round(4))
