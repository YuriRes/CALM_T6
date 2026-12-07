import json, math
from collections import Counter, defaultdict
D="<RAIZ_LINUX>/experimentos/_laco/rodada2/julgamento/"
g=json.load(open(D+"_chave/gabarito.json"))["gabarito"]
n=json.load(open(D+"notas_juizes.json"))
def wil(k,n,z=1.96):
    p=k/n; d=1+z*z/n; c=(p+z*z/(2*n))/d; h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d; return round(c-h,3),round(c+h,3)
for j,J in enumerate(n):
    jj={x["id"]:x for x in J["julgamentos"]}
    for conj,tgt in (("D-pen0.5-oficial","pen_0.5"),("D-pen1-oficial","pen_1"),("CTRL-identico",None),("CTRL-humano-loop","humano")):
        ids=[i for i,v in g.items() if v["conjunto"]==conj]
        c=Counter()
        for i in ids:
            e=jj[i]["escolha"]
            if e=="empate": c["emp"]+=1
            elif tgt is None: c[e]+=1
            else:
                lado=g[i][e]
                c["win" if lado==tgt else "lose"]+=1
        if tgt:
            k=c["win"]+0.5*c["emp"]; N=len(ids)
            print(j,conj,dict(c),N, round(k/N,3), wil(k,N))
        else: print(j,conj,dict(c))
    # position bias overall in experimental
    pos=Counter(jj[i]["escolha"] for i,v in g.items() if v["tipo"]=="experimental")
    print(j,"pos",dict(pos))
# per pair agreement for pen0.5 and listing of which pairs, prompt clusters
for conj,tgt in (("D-pen0.5-oficial","pen_0.5"),("D-pen1-oficial","pen_1")):
    rows=[]
    for i,v in g.items():
        if v["conjunto"]!=conj: continue
        sc=[]
        for J in n:
            e={x["id"]:x for x in J["julgamentos"]}[i]["escolha"]
            sc.append(0.5 if e=="empate" else (1.0 if v[e]==tgt else 0.0))
        rows.append((v["prompt_id"],v["semente"],sc,v["palavras_A"],v["palavras_B"]))
    rows.sort(); 
    for r in rows: print(conj,r)
