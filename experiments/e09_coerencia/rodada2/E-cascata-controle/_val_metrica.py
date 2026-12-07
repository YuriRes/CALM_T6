import json,math,random
import numpy as np
d=json.load(open("<RAIZ_LINUX>/experimentos/_spark/calm-fila/r2_E-cascata-controle.json"))
P={}
for r in d["por_passo"]:
    P[(r["contexto"],r["semente"],r["prompt_id"],r["passo"])]=r
piso=d["resumo"]["piso_colisao"]
def lc(r): return math.log(max(r["colisao"],piso))
seeds=lambda c: sorted({k[1] for k in P if k[0]==c})
def dif(c,passo,f=lc):
    out=[]
    for p in range(10):
        h=np.mean([f(P[("humano",s,p,passo)]) for s in seeds("humano")])
        x=np.mean([f(P[(c,s,p,passo)]) for s in seeds(c)])
        out.append(x-h)
    out=np.array(out); rng=np.random.default_rng(0)
    bs=[rng.choice(out,10).mean() for _ in range(5000)]
    return round(out.mean(),2),np.round(np.percentile(bs,[2.5,97.5]),2)
print("seeds",seeds("humano"),seeds("humano_rep2"))
for st in [7,8,13,14]:
    print("rep2 passo",st,dif("humano_rep2",st), "ent", dif("humano_rep2",st,lambda r:-r["entropia"]))
# pythia: rep vs concentration
T={(t["contexto"],t["semente"],t["prompt_id"]):t for t in d["textos"]}
for c in ["pythia_t05","calm_t05","calm_t1_semloop","humano"]:
    xs=[];ys=[]
    for (cc,s,p),t in T.items():
        if cc!=c: continue
        h=np.mean([lc(P[("humano",s2,p,16)]) for s2 in seeds("humano")])
        xs.append(t["repeticao_4gramas"]); ys.append(lc(P[(c,s,p,16)])-h)
    xs=np.array(xs);ys=np.array(ys)
    z=xs==0
    print(c,"n",len(xs),"rep>0:",(~z).sum(),"mean dif rep==0:",round(ys[z].mean(),2) if z.any() else None,"rep>0:",round(ys[~z].mean(),2) if (~z).any() else None,"corr",round(np.corrcoef(xs,ys)[0,1],2) if xs.std()>0 else None)
# step 2 pythia (only 1 generated block)
for st in [2,3,4]:
    print("pythia passo",st,dif("pythia_t05",st),"calm_t05",dif("calm_t05",st),"t1",dif("calm_t1_semloop",st))
