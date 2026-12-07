import json, numpy as np, ast
from math import lgamma
E="<RAIZ_LINUX>/experimentos/"
M=json.load(open(E+"_spark/calm-fila/r3_C-calibracao-orcamento-M.json"))["por_posicao"]
X={(l["doc"],l["j"]):l for l in json.load(open(E+"_spark/calm-fila/r3_E-escala-cabeca-XL.json"))["por_posicao"]}
L={(l["doc"],l["j"]):l for l in json.load(open(E+"_laco/fila3050/saidas/r3_E-escala-cabeca-XL_lm.json"))["por_posicao"]}
def g(o): return o if isinstance(o,dict) else ast.literal_eval(o)
rows=[]
for m in M:
    k=(m["doc"],m["j"]); x=X[k]; l=L[k]; P=g(l["pythia410m"]); G=g(l["gpt2"])
    assert m["bloco_verdadeiro"]==x["bloco_verdadeiro"]
    rows.append((m["doc"],m["acc_bloco"],x["acc_bloco"],m["c4"],x["c4"],P["n_validas"],P.get("p_hat_bloco_verdadeiro",0) or 0,P.get("c4",np.nan) if P["n_validas"]>=2 else np.nan,G["n_validas"],G.get("p_hat_bloco_verdadeiro",0) or 0,G.get("c4",np.nan) if G["n_validas"]>=2 else np.nan))
A=np.array(rows,dtype=float); doc=A[:,0].astype(int)
pM,pX,c4M,c4X,nP,pP,c4P,nG,pG,c4G=[A[:,i] for i in range(1,11)]
N=2000; KX=np.rint(pX*N); KM=np.rint(pM*N); hP=np.rint(pP*nP)
def cov(K,n):
    out=np.zeros(len(K))
    for i,(k,nn) in enumerate(zip(K,n)):
        if k<=0 or nn<1: continue
        if N-k<nn: out[i]=1; continue
        out[i]=1-np.exp(lgamma(N-k+1)-lgamma(N-k-nn+1)-lgamma(N+1)+lgamma(N-nn+1))
    return out
cP=(hP>=1).astype(float); cX=cov(KX,nP); cM=cov(KM,nP)
ud=np.unique(doc); D=len(ud); di=np.searchsorted(ud,doc)
B=5000; rng=np.random.default_rng(12345)
W=np.zeros((B,D))
for b in range(B):
    W[b]=np.bincount(rng.integers(0,D,D),minlength=D)
def rr(num,den,mask,peso=None):
    w=mask.astype(float)*(1 if peso is None else peso)
    sn=np.bincount(di,w*num,D); sd=np.bincount(di,w*den,D)
    pt=sn.sum()/sd.sum(); r=(W@sn)/(W@sd); r=r[np.isfinite(r)]
    return round(pt,3),[round(v,3) for v in np.percentile(r,[2.5,97.5])]
base=nP>=2
rs=np.random.default_rng(7)
def hit(K): return np.array([float(rs.hypergeometric(int(k),int(N-k),int(n))>=1) if n>=1 else 0. for k,n in zip(K,nP)])
hX=hit(KX)
print("ids",len(doc),"base",base.sum())
print("V1",rr(cP,cX,base)); print("V2",rr(cP,cX,base,nP)); print("V3",rr(cP,cX,nP>=48)); print("V5",rr(cP,hX,base)); print("V6",rr(cP,cX,nP>=56))
print("cov medias",cP[base].mean(),cX[base].mean(),cM[base].mean())
# media por posicao (2a agregação) só ponto
print("massa P/XL",rr(pP,pX,base),"P/M",rr(pP,pM,base))
for nm,p,c in (("M",pM,c4M),("XL",pX,c4X),("GPT2",pG,np.nan_to_num(c4G)),("Pythia",pP,np.nan_to_num(c4P))):
    mk=base&np.isfinite(c); print("kappa4",nm,rr(p,c,mk))
c4Pz=np.nan_to_num(c4P); lim=np.percentile(c4Pz[base],90); fora=base&(c4Pz<lim)
print("lim",lim,"nfora",fora.sum(),"top n",(base&~fora).sum(),"frac c4P==0",(c4Pz[base]==0).mean())
print("fora XL/P",rr(pX,pP,fora),"topo XL/P",rr(pX,pP,base&~fora))
# alternativa: decil topo exato por rank (10% = 196 maiores)
o=np.argsort(-c4Pz[base]); idxb=np.where(base)[0]; top=np.zeros(len(doc),bool); top[idxb[o[:196]]]=True
print("fora (rank 10%) XL/P",rr(pX,pP,base&~top))
print("fora M/P",rr(pM,pP,fora))
# (b)
fin=base&(c4Pz>0); H2=np.where(fin,-np.log(np.where(c4Pz>0,c4Pz,1)),np.nan)
qs=np.percentile(H2[fin],[20,40,60,80]); bins=np.full(len(doc),-1); bins[fin]=np.digitize(H2[fin],qs); bins[base&(c4Pz==0)]=5
H2c=np.log(np.maximum(nP*(nP-1),2)); xval=np.where(bins==5,H2c,np.nan_to_num(H2))
print("n por bin",[int((bins==b).sum()) for b in range(6)])
def slope(pm,nb):
    S=[]
    for b in range(nb):
        m=bins==b
        S.append((np.bincount(di,m*pP,D),np.bincount(di,m*(pm),D),np.bincount(di,m*(pm+1/4000),D),np.bincount(di,m*xval,D),np.bincount(di,m*1.,D)))
    def f(w):
        xs,ys=[],[]
        for sp,sm,se,sx,sc in S:
            a,bm,c,xx,cc=w@sp,w@sm,w@se,w@sx,w@sc
            if bm==0: bm=c
            if a==0 or cc==0: return np.nan
            ys.append(np.log(a/bm)); xs.append(xx/cc)
        return np.polyfit(xs,ys,1)[0]
    pt=f(np.ones(D)); r=np.array([f(w) for w in W]); r=r[np.isfinite(r)]
    return round(pt,3),[round(v,3) for v in np.percentile(r,[2.5,97.5])]
for nm,pm in (("XL",pX),("M",pM),("GPT2",pG)):
    print("incl",nm,slope(pm,5),"cens",slope(pm,6))
