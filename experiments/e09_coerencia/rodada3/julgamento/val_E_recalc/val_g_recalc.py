import json, numpy as np, math
from scipy.stats import binomtest
J="<RAIZ_LINUX>/experimentos/_laco/rodada3/julgamento/"
g=json.load(open(J+"_chave/gabarito.json"))["gabarito"]
n=json.load(open(J+"notas_juizes.json"))[0]["julgamentos"]
nd={x["id"]:x for x in n}
print("ids juiz1",len(nd), "faltando", len(set(g)-set(nd)))
def wilson(k,m,z=1.959964):
    p=k/m; d=1+z*z/m; c=(p+z*z/(2*m))/d; h=z*math.sqrt(p*(1-p)/m+z*z/(4*m*m))/d; return round(c-h,4),round(c+h,4)
rng=np.random.default_rng(0)
def analisa(conj, alvo, filtro=lambda j:True):
    rows=[]
    for i,e in g.items():
        if e["conjunto"]!=conj: continue
        j=nd[i]
        if not filtro(j): continue
        esc=j["escolha"]
        if esc=="empate": v=0.5
        else:
            lado=e[esc]
            if alvo is None: v=1.0 if (esc=="A")==(e["semente_A"]==0) else 0.0  # null: pref for s0
            else: v=1.0 if lado==alvo else 0.0
        rows.append((e["prompt"],v,j["coerencia"],e,esc))
    N=len(rows); emp=sum(r[1]==0.5 for r in rows); ne=[r for r in rows if r[1]!=0.5]; k=sum(r[1] for r in ne); m=len(ne)
    p=binomtest(int(k),m,0.5).pvalue if m else float('nan')
    # cluster bootstrap by prompt on non-ties
    pr=sorted(set(r[0] for r in ne)); bys={q:[r[1] for r in ne if r[0]==q] for q in pr}
    bs=[]
    for _ in range(10000):
        s=rng.choice(len(pr),len(pr)); vals=[v for t in s for v in bys[pr[t]]]; bs.append(np.mean(vals))
    meio=np.mean([r[1] for r in rows])
    coer=np.mean([r[2] for r in rows])
    print(conj,alvo,"N",N,"empates",emp,f"{emp/N:.3f}","k/m",k,m,f"pref {k/m:.3f}" if m else "", "wilson",wilson(k,m) if m else None,"boot",np.round(np.percentile(bs,[2.5,97.5]),3),"p",p,"meio",round(meio,3),"coer",round(coer,2),"prompts",len(pr))
    return p, rows
p1,r1=analisa("G-P1puro-XLT1","pythia_T1_puro")
analisa("G-P1puro-XLT1","pythia_T1_puro",lambda j:j["coerencia"]>=2)
p2,r2=analisa("G-P1puro-Pp09","pythia_T1_puro")
p3,r3=analisa("G-nulo-XLs0s1",None)
# null A/B side check
for i,e in g.items():
    if e["conjunto"]=="G-nulo-XLs0s1": pass
ex=[ (e["A"],e["B"],e["semente_A"],e["semente_B"]) for e in g.values() if e["conjunto"]=="G-nulo-XLs0s1"][:3]; print(ex)
ps=sorted([("main",p1),("cal",p2),("nulo",p3)],key=lambda x:x[1]); m=3; prev=0
for idx,(nm,p) in enumerate(ps):
    a=min(1,max(prev,(m-idx)*p)); prev=a; print("Holm",nm,p,a)
# A/B balance and pythia side
print("A pythia",sum(e["A"]=="pythia_T1_puro" for e in g.values() if e["conjunto"]=="G-P1puro-XLT1"))
# loss case
for r in r1:
    if r[1]==0: print("perde:",r[3]["prompt"],r[4],r[2])
# position bias in main
print("escolha A frac main",np.mean([r[4]=="A" for r in r1]))
# mean coherence per side approximated
print("prompts distintos main",len(set(r[0] for r in r1)))
