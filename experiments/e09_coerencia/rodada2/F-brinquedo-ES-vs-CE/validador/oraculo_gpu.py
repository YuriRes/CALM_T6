import sys, json, time, numpy as np, torch
sys.path.insert(0, "<RAIZ_LINUX>/experimentos/_laco/rodada2/F-brinquedo-ES-vs-CE")
import rodar_n0 as R
torch.set_num_threads(2); R.DEV="cuda"
class A: pass
a=A(); a.latente=16; a.lr_ae=2e-3; a.passos_ae=4000; a.lote_ae=512; a.frac_uniforme_ae=0.5; a.drop_token_ae=0.0; a.drop_latente_ae=0.15
a.passos=int(sys.argv[1]) if len(sys.argv)>1 else 0; a.lote=128; a.lr=1e-3; a.largura=256
t0=time.time(); log=lambda s: print(f"[{time.time()-t0:5.0f}] {s}", flush=True)
ger=R.Gerador(64,0.1); H=R.T(np.random.default_rng(999).standard_normal((64,64))).float()
ae=R.treinar_ae(ger,a,log,0.02)
print(R.diagnostico_ae(ae,ger,np.random.default_rng(5)))
rref=np.random.default_rng(777); ref={}
for c in range(64):
    bl=ger.amostrar(np.full(2000,c),rref); mi,tc=R.medir(bl,rref)
    ref[c]={"blocos":ger.amostrar(np.full(2000,c),rref),"exc_mi":mi,"exc_tc":tc}
# oraculo: amostras z = mu+sigma*eps de blocos verdadeiros frescos; mesmas metricas da avaliacao
rng=np.random.default_rng(4242); out=[]
with torch.no_grad():
  for c in range(64):
    x=R.T(ger.amostrar(np.full(2000,c),rng)); mu,ls=ae.codificar(x); z=mu+torch.randn_like(mu)*ls.exp()
    b=ae.logits(z).argmax(-1).cpu().numpy(); mi,tc=R.medir(b,rng)
    acc=float((b==ref[c]["blocos"]).mean())
    tv=float(np.mean([0.5*np.abs(np.bincount(b[:,k],minlength=64)/2000-np.bincount(ref[c]["blocos"][:,k],minlength=64)/2000).sum() for k in range(4)]))
    mu2,ls2=ae.codificar(R.T(ref[c]["blocos"][:400]))
    es=R.energy_score(z[:64].unsqueeze(1).expand(-1,64,-1),mu2[:64],ls2[:64]).mean()
    # tambem: amostras de produto das marginais (independentes) do verdadeiro
    xi=R.permutar_colunas(x.cpu().numpy(),rng); mui,lsi=ae.codificar(R.T(xi)); zi=mui+torch.randn_like(mui)*lsi.exp()
    esi=R.energy_score(zi[:64].unsqueeze(1).expand(-1,64,-1),mu2[:64],ls2[:64]).mean()
    out.append(dict(exc_mi=mi,exc_mi_ref=ref[c]["exc_mi"],acc=acc,tv=tv,es=float(es),es_indep=float(esi)))
print(json.dumps({"oraculo_razao":R.razao(out),"acc":np.mean([o["acc"] for o in out]),"tv":np.mean([o["tv"] for o in out]),
 "es_val_oraculo":np.mean([o["es"] for o in out]),"es_val_produto_marginais":np.mean([o["es_indep"] for o in out])}))
if a.passos:
  cab,h=R.treinar_cabeca(ae,ger,H,0.0,0,a,log)
  ls=R.avaliar(cab,ae,ger,H,list(range(64)),2000,0,ref)
  print(json.dumps({"passos":a.passos,"razao":R.razao(ls),"acc":np.mean([l["acc_tok"] for l in ls]),"tv":np.mean([l["tv_marginal"] for l in ls]),"es":np.mean([l["es_val"] for l in ls])}))
