import os,sys,json,numpy as np,torch
E="<RAIZ_LINUX>/experimentos"
os.environ["HF_HOME"]=E+"/_dados/hf"
sys.path.insert(0,E+"/_laco/rodada4/r4_C-vazamento-reverso")
from posicoes_c import carregar_conferido
from calm_t6.upstream import carregar_tokenizer
from transformers import AutoTokenizer, AutoModelForCausalLM
tl=carregar_tokenizer("m"); itens,h=carregar_conferido(tl)
C=json.load(open(E+"/_spark/calm-fila/r4_C-vazamento-reverso_calm.json"))
R=json.load(open(E+"/_laco/fila3050/saidas/r4_C-vazamento-reverso.json"))
pp={(p["doc"],p["j"]):p for p in R["por_posicao"]}
calm={g:{(l["doc"],l["j"]):l["blocos"] for l in C["resultado"][g]} for g in C["resultado"]}
tok=AutoTokenizer.from_pretrained("EleutherAI/pythia-1b"); m=AutoModelForCausalLM.from_pretrained("EleutherAI/pythia-1b",torch_dtype=torch.float32).eval()
torch.set_num_threads(8)
alvo=[k for k,p in pp.items() if p["estrato"]=="aberta"][:2]
it={i["doc"]:i for i in itens}
for (d,j) in alvo:
  ids=it[d]["ids"]; ctx=tl.decode(ids[:4*j],skip_special_tokens=True,clean_up_tokenization_spaces=False)
  c=([tok.bos_token_id]+tok(ctx)["input_ids"])[-256:]
  for g,bl in [("xl",calm["xl"][(d,j)]),("verdadeiro",[ids[4*j:4*j+4]])]:
    lps=[]
    for b in bl:
      if any(t>=128000 for t in b): continue
      t=tl.decode(b,clean_up_tokenization_spaces=False)
      if not t.strip(): continue
      bt=tok(t,add_special_tokens=False)["input_ids"]
      x=torch.tensor([c+bt])
      with torch.no_grad(): lg=torch.log_softmax(m(x).logits[0].float(),-1)
      lps.append(sum(lg[len(c)-1+k,bt[k]].item() for k in range(len(bt))))
    print(d,j,pp[(d,j)]["estrato"],g,"meu %.3f"%np.median(lps),"json %.3f"%pp[(d,j)]["med_"+g],len(lps),flush=True)
