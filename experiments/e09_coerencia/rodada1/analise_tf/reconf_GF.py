import json, numpy as np
B="<RAIZ_LINUX>/experimentos/_spark/calm-fila/"
rng=np.random.default_rng(12345)
def boot(x,n=10000):
    x=np.asarray(x,float); idx=rng.integers(0,len(x),(n,len(x))); m=x[idx].mean(1)
    return float(x.mean()), [float(np.percentile(m,2.5)), float(np.percentile(m,97.5))]
out={}
g=json.load(open(B+"r1_G-busca-x-modelo.json"))
res={}
for v in ["geracao_N20000","geracao_T1","embaralhado","the_the","loop"]:
    d=[];de=[];
    for t in g["textos"]:
        c=t["continuacoes"]
        if not (c["humano"]["valida"] and c[v]["valida"]): continue
        d.append(c["humano"]["pll"]-c[v]["pll"]); de.append(c[v]["es"]-c["humano"]["es"])
    m,ic=boot(d); me,ice=boot(de)
    res[v]=dict(n=len(d),dif_pll=m,ic95=ic,frac_humano_maior=float(np.mean(np.array(d)>0)),dif_es=me,ic95_es=ice,
               concord=float(np.mean(np.sign(d)==np.sign(np.array(de)*-1)*1)) )
d=[t["continuacoes"]["humano"]["pll"]-t["humano_S2"]["pll"] for t in g["textos"]]
res["humano_S2"]=dict(n=len(d),dif_pll=boot(d)[0],ic95=boot(d)[1])
# sanity: gen validity
res["validas"]={v:sum(t["continuacoes"][v]["valida"] for t in g["textos"]) for v in g["textos"][0]["continuacoes"]}
res["rep4_geracao_N20000"]=[t["continuacoes"]["geracao_N20000"].get("repeticao_4gramas") for t in g["textos"]]
out["G"]=res
f=json.load(open(B+"r1_F-dispersao-vs-margem.json"))
pp=f["por_posicao"]; esc=f["resumo"]["escalas"]
docs=sorted(set(p["doc"] for p in pp))
def pordoc(key,subset):
    arr={}
    for p in pp:
        if p["doc"] in subset: arr.setdefault(p["doc"],[]).append(p[key])
    return {d:np.mean(np.array(v),0) for d,v in arr.items()}
A=[d for d in docs if d%2==0]; Bd=[d for d in docs if d%2==1]
accA=pordoc("acc_bloco",A); 
# select a* among a<1, a>0 by mean over positions in A
allA=np.mean([p["acc_bloco"] for p in pp if p["doc"] in A],0)
cand=[i for i,a in enumerate(esc) if 0<a<1]
ia=max(cand,key=lambda i:allA[i]); i1=esc.index(1.0)
def bootdoc(key,ia,i1,subset,n=10000):
    pd={}
    for p in pp:
        if p["doc"] in subset: pd.setdefault(p["doc"],[]).append(p[key][ia]-p[key][i1])
    ds=list(pd); vals=[np.array(pd[d]) for d in ds]
    tot=np.concatenate(vals).mean()
    ms=[]
    for _ in range(n):
        s=rng.integers(0,len(ds),len(ds)); ms.append(np.concatenate([vals[j] for j in s]).mean())
    return float(tot),[float(np.percentile(ms,2.5)),float(np.percentile(ms,97.5))]
rf={"a_estrela":esc[ia]}
for k in ["acc_bloco","acc_tok","brier1","brier4"]:
    rf[k+"_B"]=bootdoc(k,ia,i1,Bd)
esB=np.mean([p["es_ruidoso"] for p in pp if p["doc"] in Bd],0)
rf["var_rel_es_ruidoso_B"]=float(abs(esB[ia]-esB[i1])/abs(esB[i1]))
esm=np.mean([p["es_mu"] for p in pp if p["doc"] in Bd],0)
rf["var_rel_es_mu_B"]=float(abs(esm[ia]-esm[i1])/abs(esm[i1]))
# media vs amostra (a=0 vs a=1 acc_tok), all docs
i0=esc.index(0.0)
rf["acc_tok_media_menos_isolada"]=bootdoc("acc_tok",i0,i1,docs)
rf["frac_pos_mediana_d_ge_1_5"]=float(np.mean([p["dist_sigma_mediana"]>=1.5 for p in pp]))
rf["n_pos"]=len(pp); rf["n_docs"]=len(docs)
out["F"]=rf
print(json.dumps(out,indent=1))
json.dump(out,open("<RAIZ_LINUX>/experimentos/_laco/rodada1/_analise_tf/reconf_GF.json","w"),indent=1)
