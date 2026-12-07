import json,sys
from collections import defaultdict
import numpy as np
sys.path.insert(0,"rodada5/r5_G-reverso-como-juiz")
from pathlib import Path
L=Path(".")
def carregar_notas(c):
    d=json.load(open(c))
    if isinstance(d,dict) and "juizes" in d: d=d["juizes"]
    if isinstance(d,dict): d=[{"juiz":k,"julgamentos":v if isinstance(v,list) else v.get("julgamentos",[])} for k,v in d.items()]
    return [(str(j.get("juiz",i)),{x["id"]:x for x in j.get("julgamentos",[]) if "id" in x}) for i,j in enumerate(d)]
D=json.load(open("fila3050/saidas/r5_G-reverso-como-juiz.json"))
it={(x["rodada"],x["id"]):x for x in D["itens"]}
desc=set(D["guardas"]["descartados_nao_finitos"])
ys=defaultdict(list)
for r in ("R2","R3","R4"):
    notas=carregar_notas(L/f"rodada{r[1]}/julgamento/notas_juizes.json")
    if r=="R3": notas=[n for n in notas if len(n[1])>50]
    for j,nj in notas:
        for iid,v in nj.items():
            if (r,iid) in it and iid not in desc and v.get("escolha") in ("A","B"):
                ys[(r,iid)].append(1.0 if v["escolha"]=="A" else 0.0)
U=[(k,float(np.mean(v)>0.5)) for k,v in ys.items() if np.mean(v)!=0.5]
print("n itens",len(U))
gr=np.array([it[k]["prompt_k"] for k,_ in U]); ug=np.unique(gr)
rng=np.random.default_rng(0); B=4000
W=np.zeros((B,len(U)))
idx={g:np.where(gr==g)[0] for g in ug}
for b in range(B):
    for g,c in zip(*np.unique(rng.choice(ug,len(ug)),return_counts=True)): W[b,idx[g]]=c
def ic(v,m=None):
    m=np.ones(len(v),bool) if m is None else m
    Wm=W[:,m]; reps=(Wm@v[m])/np.maximum(Wm.sum(1),1e-9)
    return round(v[m].mean(),3),[round(np.percentile(reps,2.5),3),round(np.percentile(reps,97.5),3)]
y=np.array([u[1] for u in U])
def acc(choiceA):  # choiceA in {0,0.5,1}
    return np.where(choiceA==0.5,0.5,(choiceA==y).astype(float))
g=lambda f: np.array([it[k][f] for k,_ in U])
dr=g("d_rep4"); dg=g("d_gpt2_bruta"); dv=g("d_rev_dedup"); dvb=g("d_rev_bruta"); dcd=g("d_ctl_dedup")
conj=[it[k]["conjunto"] for k,_ in U]
semP=np.array([not any(s in c for s in ("H-P","P-XL","P-M","P1puro")) for c in conj])
rep4=np.where(dr==0,0.5,(dr<0).astype(float))
def hib(t,d=dg): return np.where(np.abs(dr)>t,(dr<0).astype(float),(d<0).astype(float))
H=acc(hib(0.05)); R=acc((dv<0).astype(float))
print("hib",ic(H),"rev",ic(R),"dif",ic(R-H))
for t in (0,0.01,0.02,0.05,0.1,0.15,0.2,0.3):
    print("t",t,"hib",ic(acc(hib(t))), "semP",ic(acc(hib(t)),semP)[0], "| hib_revdedup",ic(acc(hib(t,dv))),"semP",ic(acc(hib(t,dv)),semP)[0])
alto=np.abs(dr)>0.05
print("alto rep n",alto.sum(),"rep4",ic(acc(rep4),alto),"rev",ic(R,alto),"dif",ic(R-acc(rep4),alto))
print("alto semP n",(alto&semP).sum(),"rep4",ic(acc(rep4),alto&semP),"rev",ic(R,alto&semP))
print("baixo semP n",((~alto)&semP).sum(),"hib",ic(H,(~alto)&semP),"rev",ic(R,(~alto)&semP),"dif",ic(R-H,(~alto)&semP))
# híbrida com rev_dedup no ramo baixo vs híbrida oficial
HR=acc(hib(0.05,dv)); print("hib_rev - hib",ic(HR-H),"semP",ic(HR-H,semP))
# sem conjuntos de controle trivial (CTRL-humano-loop) e sem pythia
semCT=semP & np.array(["CTRL-humano-loop" not in c for c in conj])
print("semP sem CTRL-loop n",semCT.sum(),"dif",ic(R-H,semCT))
