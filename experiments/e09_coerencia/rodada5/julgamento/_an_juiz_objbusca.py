import json, math, numpy as np, collections
E="<RAIZ_LINUX>/experimentos/_laco/"
G=json.load(open(E+"rodada5/julgamento/_chave/gabarito.json"))["gabarito"]
N=json.load(open(E+"rodada5/julgamento/notas_juizes.json"))
J=[{x["id"]:x for x in n["julgamentos"]} for n in N]
R4=[{x["id"]:x for x in n["julgamentos"]} for n in json.load(open(E+"rodada4/julgamento/notas_juizes.json"))]
def wilson(k,n,z=1.96):
    if n==0: return [None,None]
    p=k/n; d=1+z*z/n; c=(p+z*z/(2*n))/d; m=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d; return [c-m,c+m]
def lado(g,e,alvo):
    if e=="empate": return "empate"
    return "alvo" if g[e]==alvo else "outro"
out={"n_itens":len(G),"juizes":len(J),"campos_juiz":"escolha, coerencia (UMA nota por item, não por lado), loop, motivo",
     "modelo_juizes":"não registrado em notas_juizes.json; notas_juiz3.json não existe"}
res={}
for conj in ["D-votoXL-PyT1","D-votoXL-T13-PyT1","D-votoXL-T14-PyT1"]:
  for filtro in ["todos","sem_limpeza_alterada"]:
    ids=[i for i,g in G.items() if g["conjunto"]==conj and (filtro=="todos" or not g["limpeza_alterou"])]
    pj=[]
    for k,jj in enumerate(J):
        r=collections.Counter(lado(G[i],jj[i]["escolha"],"pythia410m_T1") for i in ids)
        n=r["alvo"]+r["outro"]
        rng=np.random.default_rng(k); pids=sorted({G[i]["prompt_idx"] for i in ids}); reps=[]
        byp={p:[lado(G[i],jj[i]["escolha"],"pythia410m_T1") for i in ids if G[i]["prompt_idx"]==p] for p in pids}
        for _ in range(5000):
            esc=rng.choice(pids,len(pids)); a=sum(byp[p].count("alvo") for p in esc); o=sum(byp[p].count("outro") for p in esc)
            reps.append(a/(a+o) if a+o else np.nan)
        pj.append({"juiz":k+1,"pythia":r["alvo"],"calm":r["outro"],"empates":r["empate"],"frac_pythia":r["alvo"]/n if n else None,
                   "wilson95":wilson(r["alvo"],n),"ic95_cluster_prompt":[float(x) for x in np.nanpercentile(reps,[2.5,97.5])],
                   "frac_pythia_empate_meio":(r["alvo"]+0.5*r["empate"])/len(ids),
                   "coerencia_media_item":float(np.mean([jj[i]["coerencia"] for i in ids])),
                   "loop_frac":float(np.mean([jj[i]["loop"] for i in ids]))})
    conc=float(np.mean([J[0][i]["escolha"]==J[1][i]["escolha"] for i in ids]))
    ambos=[i for i in ids if J[0][i]["escolha"]==J[1][i]["escolha"]]
    r=collections.Counter(lado(G[i],J[0][i]["escolha"],"pythia410m_T1") for i in ambos)
    # kappa
    cats=("A","B","empate"); po=conc
    pe=sum(np.mean([J[0][i]["escolha"]==c for i in ids])*np.mean([J[1][i]["escolha"]==c for i in ids]) for c in cats)
    res[f"{conj}|{filtro}"]={"n":len(ids),"por_juiz":pj,"concordancia":conc,"kappa":float((po-pe)/(1-pe)) if pe<1 else None,
        "consenso":{"n_concordes":len(ambos),"pythia":r["alvo"],"calm":r["outro"],"empate":r["empate"]},
        "promove_registrado":all(p["frac_pythia"] is not None and p["frac_pythia"]>=0.85 and p["wilson95"][0]>0.7 for p in pj)}
out["D_votoXL"]=res
# por prompt (principal)
ids=[i for i,g in G.items() if g["conjunto"]=="D-votoXL-PyT1"]
out["D_votoXL_por_prompt"]={str(p):[collections.Counter(lado(G[i],jj[i]["escolha"],"pythia410m_T1") for i in ids if G[i]["prompt_idx"]==p) for jj in J] for p in sorted({G[i]["prompt_idx"] for i in ids})}
# controles
ctrl={}
for k,jj in enumerate(J):
    c={}
    for conj in ["CTRL-humano-loop","CTRL-humano-loop-N","CTRL-humano-loop-R4extra"]:
        l=[lado(G[i],jj[i]["escolha"],"humano") for i,g in G.items() if g["conjunto"]==conj]; c[conj]=f"{l.count('alvo')}/{len(l)} humano (empates {l.count('empate')})"
    for conj in ["CTRL-identico","CTRL-identico-N"]:
        l=[jj[i]["escolha"] for i,g in G.items() if g["conjunto"]==conj]; c[conj]=f"{l.count('empate')}/{len(l)} empate"
    for grp,f in [("lote_D",lambda g:g["juiz"]=="juizes_1e2"),("lote_juiz3",lambda g:g["juiz"]!="juizes_1e2")]:
        esc=[jj[i]["escolha"] for i,g in G.items() if g["tipo"]=="experimental" and f(g) and jj[i]["escolha"]!="empate"]
        c[f"frac_A_nao_empates_{grp}"]=esc.count("A")/len(esc) if esc else None
        c[f"frac_A_ok_{grp}"]=bool(esc and 0.4<=esc.count("A")/len(esc)<=0.6)
    ctrl[f"juiz{k+1}"]=c
# frac de A esperada no lote D (quantas vezes a Pythia está em A, dado que a Pythia vence quase sempre)
ids=[i for i,g in G.items() if g["conjunto"].startswith("D-voto")]
ctrl["lote_D_pythia_em_A"]=f"{sum(G[i]['A']=='pythia410m_T1' for i in ids)}/{len(ids)}"
out["controles"]=ctrl
# juiz3: concordância dos 2 juízes R5 com os 2 juízes R4 nos conjuntos difíceis
j3={}
cats=("A","B","empate")
for conj in ["CRU:XL-MG","G-P1puro-Pp09-N","CRU:G-P1puro-Pp09"]:
    ids=[i for i,g in G.items() if g["conjunto"]==conj]
    o={"n":len(ids)}
    for a,ja in enumerate(J):
        for b,jb in enumerate(R4):
            par=[(ja[i]["escolha"],jb[G[i]["id_r4"]]["escolha"]) for i in ids if G[i]["id_r4"] in jb]
            po=np.mean([x==y for x,y in par]); pe=sum(np.mean([x==c for x,_ in par])*np.mean([y==c for _,y in par]) for c in cats)
            o[f"r5j{a+1}_vs_r4j{b+1}"]={"n":len(par),"conc":float(po),"kappa":float((po-pe)/(1-pe))}
    o["r5j1_vs_r5j2"]=float(np.mean([J[0][i]["escolha"]==J[1][i]["escolha"] for i in ids]))
    o["r4j1_vs_r4j2"]=float(np.mean([R4[0][G[i]["id_r4"]]["escolha"]==R4[1][G[i]["id_r4"]]["escolha"] for i in ids if G[i]["id_r4"] in R4[0] and G[i]["id_r4"] in R4[1]]))
    # direção: frac do lado-alvo
    alvo="calm_xl" if "XL-MG" in conj else "pythia_T1_puro"
    for nm,jj,key in [("r5j1",J[0],None),("r5j2",J[1],None),("r4j1",R4[0],1),("r4j2",R4[1],1)]:
        l=[lado(G[i],jj[G[i]["id_r4"] if key else i]["escolha"],alvo) for i in ids if (G[i]["id_r4"] if key else i) in jj]
        n=l.count("alvo")+l.count("outro"); o[f"frac_{alvo}_{nm}"]={"alvo":l.count("alvo"),"outro":l.count("outro"),"empate":l.count("empate"),"frac":l.count("alvo")/n if n else None,"wilson":wilson(l.count("alvo"),n)}
    j3[conj]=o
out["juiz3_concordancia_com_R4"]=j3
# concordância global R5
ids=list(G)
out["concordancia_global_r5"]=float(np.mean([J[0][i]["escolha"]==J[1][i]["escolha"] for i in ids]))
print(json.dumps(out,indent=1,ensure_ascii=False,default=str))
json.dump(out,open(E+"rodada5/julgamento/_an_juiz_objbusca.json","w"),indent=1,ensure_ascii=False,default=str)
