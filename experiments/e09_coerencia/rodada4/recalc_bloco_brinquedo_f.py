import json,numpy as np,sys
S='<RAIZ_LINUX>/experimentos/_laco/fila3050/saidas/'
O=S+'r3_F-objetivo-conjunta_bracos/';Rc=S+'r3_F-receita-posto-brinquedo_bracos/';N=S+'r4_F-convergencia-brinquedo_bracos/'
triv=[O+'es',Rc+'es',O+'es_b0.5',Rc+'alvo_mu',Rc+'nx32',Rc+'ruido4',Rc+'ruido8',Rc+'ruido16']
def load(p,key):
    d=json.load(open(p+'_s0.json'));pc=sorted(d['por_contexto'],key=lambda r:r['ctx'])
    return np.array([r[key] for r in pc],float)
rng=np.random.default_rng(123);B=5000
out={}
for ax in ['nll_gerador','dist_sigma_mediana','distintos']:
    X=np.stack([load(p,ax) for p in triv]);Y=np.stack([load(p,'frac_moldes') for p in triv])
    test={'ar16k':N+'ar16k','passos16k':Rc+'passos16k','es_rep8':N+'es_rep8','es_b0.25_16k':N+'es_b0.25_16k','ar2k':N+'ar'}
    TX={k:load(p,ax) for k,p in test.items()};TY={k:load(p,'frac_moldes') for k,p in test.items()}
    def res(idx):
        x=X[:,idx].mean(1);y=Y[:,idx].mean(1);b,a=np.polyfit(x,y,1)
        r={k:TY[k][idx].mean()-(a+b*TX[k][idx].mean()) for k in test}
        r['ar16k-passos16k']=r['ar16k']-r['passos16k'];return r
    pt=res(np.arange(64));bs={k:[] for k in pt}
    for _ in range(B):
        idx=rng.integers(0,64,64);r=res(idx)
        for k in r: bs[k].append(r[k])
    out[ax]={k:(round(pt[k],4),[round(float(np.percentile(bs[k],2.5)),4),round(float(np.percentile(bs[k],97.5)),4)]) for k in pt}
    out[ax]['faixa_x_triviais']=[round(float(X.mean(1).min()),3),round(float(X.mean(1).max()),3)]
    out[ax]['x_testados']={k:round(float(TX[k].mean()),3) for k in test}
# paired diffs ar16k - passos16k
for key in ['frac_moldes','tv_conjunta','es_val']:
    a=load(N+'ar16k',key);c=load(Rc+'passos16k',key);d=a-c
    bs=[d[rng.integers(0,64,64)].mean() for _ in range(B)]
    out['dif_'+key]=(round(d.mean(),4),[round(float(np.percentile(bs,2.5)),4),round(float(np.percentile(bs,97.5)),4)])
print(json.dumps(out,indent=1))
