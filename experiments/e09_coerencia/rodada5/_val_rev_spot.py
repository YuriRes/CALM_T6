import json, os, torch, random
os.environ.setdefault("HF_HOME","<RAIZ_LINUX>/_dados/hf")
from transformers import AutoModelForCausalLM, AutoTokenizer
L="<RAIZ_LINUX>/experimentos/_laco/"
R=json.load(open(L+"fila3050/saidas/r5_G-reverso-como-juiz.json")); sc={(i["rodada"],i["id"]):i for i in R["itens"]}
tx={}
for r in (2,3,4):
    for l in open(L+f"rodada{r}/julgamento/textos.jsonl"): x=json.loads(l); tx[(f"R{r}",x["id"])]=x
tok=AutoTokenizer.from_pretrained("EleutherAI/pythia-1b"); m=AutoModelForCausalLM.from_pretrained("EleutherAI/pythia-1b",torch_dtype=torch.float32).eval()
random.seed(7); ks=random.sample([k for k in sc if sc[k]["rev_A"]["n_tokens"]>0],4)
for k in ks:
    x=tx[k]; p=x["prompt"]; t=x["texto_A"]
    sep="" if t[0] in ".,;:!?')]" else " "
    pi=tok(p+sep)["input_ids"]; ti=tok(p+sep+t)["input_ids"]
    # simple: tokens after prompt length (approx; own boundary)
    ids=torch.tensor([ti])
    with torch.no_grad(): lg=m(ids).logits[0,:-1]
    nll=torch.nn.functional.cross_entropy(lg,ids[0,1:],reduction="none")
    s=len(pi); v=nll[s-1:].tolist(); tids=ti
    seen=set(); keep=[]
    for i in range(s,len(ti)):
        g=tuple(ti[max(s,i-3):i+1]); keep.append(len(g)<4 or g not in seen)
        if len(g)==4: seen.add(g)
    import numpy as np
    print(k, "meu", round(np.mean(v),4), round(np.mean([a for a,b in zip(v,keep) if b]),4), len(v), "json", round(sc[k]["rev_A"]["bruta"],4), round(sc[k]["rev_A"]["dedup"],4), sc[k]["rev_A"]["n_tokens"])
