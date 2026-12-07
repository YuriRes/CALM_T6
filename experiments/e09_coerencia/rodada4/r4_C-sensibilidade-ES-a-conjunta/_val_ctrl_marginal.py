import sys,json,time,numpy as np,torch
sys.path.insert(0,"<RAIZ_LINUX>/experimentos/_laco/rodada4/r4_C-sensibilidade-ES-a-conjunta")
from rodar import amostrar, media_pares, permutar, K, N_ALVOS
from posicoes import posicoes_wikitext
from calm_t6.brier import decodificar_argmax, estados_ocultos
from calm_t6.upstream import carregar_calm, carregar_tokenizer
torch.set_num_threads(8); dev="cuda"
tok=carregar_tokenizer("m"); modelo=carregar_calm("m",device="cpu")
itens=posicoes_wikitext(tok,por_doc=int(sys.argv[1]))
H,Y,docs,js=[],[],[],[]
with torch.no_grad():
  for it in itens:
    h=estados_ocultos(modelo,torch.tensor([it["ids"]]))[0].float()
    H.append(h[[j-1 for j in it["posicoes"]]]); Y.append(torch.tensor(np.asarray(it["ids"]).reshape(-1,K)[it["posicoes"]]))
    docs+=[it["doc"]]*len(it["posicoes"]); js+=list(it["posicoes"])
modelo.transformer=None
cab,ae=modelo.generative_head.to(dev).eval(),modelo.ae_model.to(dev).eval()
H,Y=torch.cat(H).to(dev),torch.cat(Y).to(dev)
with torch.no_grad(): lat=ae.encoder(input_ids=Y.reshape(1,-1))[0].float()
mu,ls=torch.chunk(lat,2,dim=-1); sig=torch.exp(ls)
P,D,N=H.shape[0],mu.shape[1],2000
arms=["orig","perm","inf05","inf10","inf20","def10","noise10","noise30"]
R={a:{"es":[],"es_mu":[],"acc_tok":[],"acc_bloco":[]} for a in arms}
t0=time.time()
with torch.no_grad():
  for p in range(P):
    g=torch.Generator(device=dev).manual_seed(4099*docs[p]+js[p])
    ruido=torch.rand((1,N,cab.noise_size),generator=g,device=dev)-0.5
    eps=torch.randn((N_ALVOS,D),generator=g,device=dev)
    X=amostrar(cab,H[p:p+1],ruido)[0].float(); m=X.mean(0,keepdim=True); s=X.std(0,keepdim=True)
    z=torch.randn(X.shape,generator=g,device=dev)
    xs={"orig":X,"perm":permutar(X,1,g),"inf05":m+1.05*(X-m),"inf10":m+1.10*(X-m),"inf20":m+1.2*(X-m),"def10":m+0.9*(X-m),
        "noise10":X+0.1*s*z,"noise30":X+0.3*s*z}
    y=mu[p][None]+sig[p][None]*eps
    for a,x in xs.items():
      dxx=media_pares(x)
      R[a]["es"].append(float(torch.cdist(x[None],y[None])[0].mean())-0.5*dxx)
      R[a]["es_mu"].append(float((x-mu[p]).norm(dim=-1).mean())-0.5*dxx)
      t=decodificar_argmax(ae,x[:1000],250); ac=t==Y[p][None]
      R[a]["acc_tok"].append(float(ac.float().mean())); R[a]["acc_bloco"].append(float(ac.all(-1).float().mean()))
print("P",P,"s",time.time()-t0)
rng=np.random.default_rng(0); B=2000; idx=rng.integers(0,P,(B,P))
o={k:np.array(v) for k,v in R["orig"].items()}
for a in arms[1:]:
  x={k:np.array(v) for k,v in R[a].items()}
  out=[]
  for k in ["es","es_mu","acc_tok","acc_bloco"]:
    v=x[k].sum()/o[k].sum()-1; bs=x[k][idx].sum(1)/o[k][idx].sum(1)-1
    out.append(f"{k} {100*v:+.3f}% [{100*np.percentile(bs,2.5):+.3f};{100*np.percentile(bs,97.5):+.3f}]")
  print(a," | ".join(out))
