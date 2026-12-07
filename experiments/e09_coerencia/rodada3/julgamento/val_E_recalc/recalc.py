import json, numpy as np
E="<RAIZ_LINUX>/experimentos/"
cm={(l["doc"],l["j"]):l for l in json.load(open(E+"_spark/calm-fila/r3_C-calibracao-orcamento-M.json"))["por_posicao"]}
cx={(l["doc"],l["j"]):l for l in json.load(open(E+"_spark/calm-fila/r3_E-escala-cabeca-XL.json"))["por_posicao"]}
rot={(r["doc"],r["j"]):r for r in json.load(open(E+"_laco/rodada3/C-calibracao-orcamento-M/rotulos_n0.json"))["por_posicao"]}
K=sorted(set(cm)&set(cx)&set(rot)); print("pareadas",len(K))
rng=np.random.default_rng(12345); NB=5000
def boot_ratio(groups, num_fn, arrays):
    # arrays: list of per-item arrays; num_fn(sums)->stat; cluster bootstrap by group
    g=np.asarray(groups); u,inv=np.unique(g,return_inverse=True)
    S=np.stack([np.bincount(inv,weights=a,minlength=len(u)) for a in arrays])  # (k,G)
    pt=num_fn(S.sum(1))
    st=[]
    for _ in range(NB):
        w=np.bincount(rng.integers(0,len(u),len(u)),minlength=len(u))
        st.append(num_fn(S@w))
    return round(float(pt),4), np.round(np.nanpercentile(st,[2.5,97.5]),4).tolist()
f=lambda d,ks,c: np.array([d[k][c] for k in ks],float)
pm=lambda k:max(rot[k]["pythia410m"]["p_bloco"], rot[k]["gpt2"]["p_bloco"] if rot[k]["gpt2"]["alinhado"] else 0)
D=[k for k in K if pm(k)>=0.5]; A=[k for k in K if pm(k)<0.5]; print("det",len(D),"abertas",len(A))
rr=lambda s:(s[0]/s[1])/(s[2]/s[3])
for nome,ks in [("inflacao_det",D),("inflacao_abertas",A),("copia",[k for k in K if rot[k]["copia"]])]:
    print(nome,len(ks),boot_ratio([k[0] for k in ks],rr,[f(cx,ks,"tr_cov"),f(cx,ks,"tr_sigma_post"),f(cm,ks,"tr_cov"),f(cm,ks,"tr_sigma_post")]))
print("infl pos-boot det",boot_ratio(list(range(len(D))),rr,[f(cx,D,"tr_cov"),f(cx,D,"tr_sigma_post"),f(cm,D,"tr_cov"),f(cm,D,"tr_sigma_post")]))
ex=np.clip(f(cx,A,"erro_media_sq_corrigido_mc"),0,None); em=np.clip(f(cm,A,"erro_media_sq_corrigido_mc"),0,None)
print("erro_media XL/M",boot_ratio([k[0] for k in A],lambda s:s[0]/s[1],[ex,em]))
print("erro_media sem clip/nao corrigido",f(cx,A,"erro_media_sq").sum()/f(cm,A,"erro_media_sq").sum())
c4m=f(cm,K,"c4");c4x=f(cx,K,"c4");pm_=np.array([np.prod(cm[k]["ck"]) for k in K]);px_=np.array([np.prod(cx[k]["ck"]) for k in K])
G=[k[0] for k in K]
print("lift M",boot_ratio(G,lambda s:s[0]/s[1],[c4m,pm_]),"lift XL",boot_ratio(G,lambda s:s[0]/s[1],[c4x,px_]))
print("lift XL/M",boot_ratio(G,rr,[c4x,px_,c4m,pm_]))
for th in [0,1e-5,1e-4,1e-3]:
    ok=(c4m>th)&(c4x>th)&(pm_>0)&(px_>0)
    dl=np.log(c4x[ok]/px_[ok])-np.log(c4m[ok]/pm_[ok])
    gg=np.array(G)[ok]
    print("geo th",th,"n",ok.sum(),boot_ratio(gg,lambda s:np.exp(s[0]/s[1]),[dl,np.ones(len(dl))]))
print("acc_bloco",f(cm,K,"acc_bloco").mean(),f(cx,K,"acc_bloco").mean())
# r agregado e r_det
R=json.load(open(E+"_spark/calm-fila/r3_E-escala-cabeca-XL.json"))["resumo"]["r"]; print("r XL resumo",R)
rd=f(cx,D,"r_ruidoso"); print("r_det XL media",rd.mean(), boot_ratio([k[0] for k in D],lambda s:s[0]/s[1],[rd,np.ones(len(rd))]))
# sonda
sx=json.load(open(E+"_spark/calm-fila/r3_E-escala-cabeca-XL_sonda.json")); sm=json.load(open(E+"_spark/calm-fila/r2_H-sonda-cabeca.json"))
print("sm keys",[k for k in sm if "sst" in k], list(sm.keys()))
sst={int(d):x for d,x in sx["sst_por_documento"].items()}; docs=sorted(sst)
if "sst_por_documento" in sm:
    s2={int(d):x for d,x in sm["sst_por_documento"].items()}; print("sst M==XL?",max(abs(s2[d]-sst[d]) for d in docs))
for b in ["ridge","mlp","oficial"]:
    px=sx["por_documento"][b]; pq=sm["por_documento"][b]
    print(b,"docs XL",len(px),"M",len(pq), "n iguais", all(px[str(d)]["n"]==pq[str(d)]["n"] for d in docs))
    a=np.array([px[str(d)]["sse_media"]*px[str(d)]["n"] for d in docs]); c=np.array([pq[str(d)]["sse_media"]*pq[str(d)]["n"] for d in docs]); t=np.array([sst[d] for d in docs])
    print("  R2 xl/m",1-a.sum()/t.sum(),1-c.sum()/t.sum(),"razao",boot_ratio(docs,lambda s:(1-s[0]/s[2])/(1-s[1]/s[2]),[a,c,t]),"dif",boot_ratio(docs,lambda s:(1-s[0]/s[2])-(1-s[1]/s[2]),[a,c,t]))
    print("  publicado xl",sx["resumo"]["por_braco"][b]["r2_media"])
# J from raw
def car(p):
    d=json.load(open(E+p)); return np.array([s["por_bloco"] for s in d["por_semente"]],float).mean(0), [s["semente"] for s in d["por_semente"]]
bm,sm_=car("_spark/calm-m-brierlm/e1_bs8192_s1-10.json"); bx,sx_=car("_spark/calm-fila/e2_xl_bs8192_s1-10.json"); print("sementes",sm_,sx_, bm.shape,bx.shape)
Jm=bm[:,3].sum()/bm[:,0].sum(); Jx=bx[:,3].sum()/bx[:,0].sum(); print("J bruto",Jx/Jm)
def gam(i):
    y=np.log(np.r_[bm[i,3]/bm[i,0],bx[i,3]/bx[i,0]]); X=np.c_[np.ones(len(y)),np.log(np.r_[bm[i,0],bx[i,0]]),np.r_[np.zeros(len(i)),np.ones(len(i))]]
    return np.linalg.lstsq(X,y,rcond=None)[0]
i0=np.arange(35); co=gam(i0); print("J ajustado",np.exp(co[2]),"beta",co[1])
gs=[gam(rng.integers(0,35,35))[2] for _ in range(4000)]; print(" IC",np.exp(np.percentile(gs,[2.5,97.5])))
jb=[ (bx[i,3].sum()/bx[i,0].sum())/(bm[i,3].sum()/bm[i,0].sum()) for i in [rng.integers(0,35,35) for _ in range(4000)]]; print(" bruto IC",np.percentile(jb,[2.5,97.5]))
print("B1 XL/M",bx[:,0].sum()/bm[:,0].sum(), "logB1 range M",np.log(bm[:,0]).min(),np.log(bm[:,0]).max(),"XL",np.log(bx[:,0]).min(),np.log(bx[:,0]).max())
