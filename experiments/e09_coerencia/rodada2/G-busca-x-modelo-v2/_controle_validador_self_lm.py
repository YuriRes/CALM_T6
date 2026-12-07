import json, os, sys, numpy as np, torch
os.environ.setdefault("HF_HOME", "<RAIZ_LINUX>/experimentos/_dados/hf")
from transformers import AutoModelForCausalLM, AutoTokenizer
torch.set_num_threads(6)
d=json.load(open("<RAIZ_LINUX>/experimentos/_spark/calm-fila/r2_G-busca-x-modelo-v2_m.json"))
lmj=json.load(open("<RAIZ_LINUX>/experimentos/_laco/fila3050/saidas/r2_G-busca-x-modelo-v2_lm.json"))
out={}
for name in ["gpt2"]:
    tok=AutoTokenizer.from_pretrained(name); m=AutoModelForCausalLM.from_pretrained(name).eval()
    dh=[];dt=[];dht=[];dtt=[]
    for t in d["textos"]:
        p=tok(t["prompt"])["input_ids"][-512:]
        h=t["continuacoes"]["humano"]["texto"]
        c=tok(h)["input_ids"]
        with torch.no_grad():
            ids=torch.tensor([p+c]); lp=torch.log_softmax(m(ids).logits[0,:-1].float(),-1)
            ll=lp[torch.arange(ids.shape[1]-1),ids[0,1:]][len(p)-1:]
        hc=float(ll.sum())/len(h); ht=float(ll.mean())
        sc=[];st=[]
        for s in range(3):
            torch.manual_seed(s)
            with torch.no_grad():
                g=m.generate(torch.tensor([p]),do_sample=True,temperature=1.0,top_k=0,top_p=1.0,max_new_tokens=len(c),pad_token_id=tok.eos_token_id)
                gc=g[0,len(p):].tolist(); txt=tok.decode(gc)
                # rescore via retokenization as in rodar_lm
                c2=tok(txt)["input_ids"]
                ids=torch.tensor([p+c2]); lp=torch.log_softmax(m(ids).logits[0,:-1].float(),-1)
                ll=lp[torch.arange(ids.shape[1]-1),ids[0,1:]][len(p)-1:]
            sc.append(float(ll.sum())/max(len(txt),1)); st.append(float(ll.mean()))
        dh.append(hc-np.mean(sc)); dht.append(ht-np.mean(st))
        print(name,t["prompt_id"],round(dh[-1],3),flush=True)
    out[name]={"delta_self_car":dh,"delta_self_tok":dht}
dl={}
for esc in ["m","l","xl"]:
    r=lmj["por_escala"][esc]["car"]["T1"]; dl[esc]=r["delta_lm"]
rng=np.random.default_rng(0)
for name,v in out.items():
    x=np.array(v["delta_self_car"]); xt=np.array(v["delta_self_tok"])
    bi=rng.integers(0,len(x),(10000,len(x)))
    print(name,"self Δ car",x.mean(),np.percentile(x[bi].mean(1),[2.5,97.5]),"tok",xt.mean(),np.percentile(xt[bi].mean(1),[2.5,97.5]))
    for esc in dl: print("  R_self vs Δ_LM(CALM T1)",esc,x.mean()/dl[esc])
json.dump({"out":out,"delta_lm":dl},open("<RAIZ_LINUX>/experimentos/_laco/rodada2/G-busca-x-modelo-v2/_controle_validador_self_lm.json","w"))
