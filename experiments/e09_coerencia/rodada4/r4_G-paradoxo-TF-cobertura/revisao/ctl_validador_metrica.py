import sys, numpy as np
sys.path.insert(0,"<RAIZ_LINUX>/experimentos/_laco/rodada4/r4_G-paradoxo-TF-cobertura")
from dados_r3 import carregar, bootstrap_docs, ic
D=carregar(); doc=D["doc"]; base=D["nP"]>=2
pP=np.nan_to_num(D["pP"]); pXL=D["pXL"]; pM=D["pM"]
def r(num,den,m):
    m=m.astype(float); return lambda w: float((w*m*num).sum()/(w*m*den).sum()) if (w*m*den).sum()>0 else np.nan
def rep(nome, score, ok):
    lim=np.percentile(score[ok],90); topo=ok&(score>=lim); fora=ok&(score<lim)
    for lab,m in (("fora",fora),("topo",topo)):
        p,rs=bootstrap_docs(doc,r(pXL,pP,m),2000); p2,rs2=bootstrap_docs(doc,r(pM,pP,m),2000)
        print(f"{nome:28s} {lab}: n={m.sum()} XL/P={p:.2f} {np.round(ic(rs),2)}  M/P={p2:.2f} {np.round(ic(rs2),2)}  massa P={pP[m].mean():.4f} XL={pXL[m].mean():.4f}")
c4P=np.nan_to_num(D["c4P"]); c4G=np.nan_to_num(D["c4G"]); c4XL=D["c4XL"]
okG=base&(D["nG"]>=2)
rep("c4_Pythia (original)",c4P,base)
rep("c4_GPT2 (indep.)",c4G,okG)
rep("c4_XL (indep. de pP)",c4XL,base)
rep("c4_M (indep. de pP e pXL)",D["c4M"],base)
# media de c4 combinada indep: GPT2+M
rep("c4_GPT2+c4_M",c4G+D["c4M"],okG)
# simulacao: sob nulo pXL=pP_true, o quanto o vies de selecao infla? usar c4XL como 'verdade' e simular 64 amostras
rng=np.random.default_rng(0)
