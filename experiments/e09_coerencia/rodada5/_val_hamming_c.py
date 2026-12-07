import json,sys,numpy as np
from collections import Counter
sys.path.insert(0,'<RAIZ_LINUX>/experimentos/_laco/rodada5/r5_B-quase-acerto-hamming')
from posicoes_c import carregar_conferido
from calm_t6.upstream import carregar_tokenizer
tl=carregar_tokenizer("m")
itens,h=carregar_conferido(tl)
C=json.load(open('<RAIZ_LINUX>/experimentos/_spark/calm-fila/r4_C-vazamento-reverso_calm.json'))
Y={};E={}
for it in itens:
  for j,e in zip(it["posicoes"],it["estratos"]):
    Y[(it["doc"],j)]=tuple(it["ids"][4*j:4*j+4]);E[(it["doc"],j)]=e
def lev(a,b):
  d=list(range(len(b)+1))
  for i,x in enumerate(a,1):
    p=d[:];d[0]=i
    for k,yv in enumerate(b,1):
      d[k]=min(p[k]+1,d[k-1]+1,p[k-1]+(x!=yv))
  return d[-1]
def clev(a,b):
  return lev(list(a),list(b))
for g in ("m","xl"):
  st={}
  for l in C["resultado"][g]:
    key=(l["doc"],l["j"]);y=Y[key];e=E[key]
    B=[tuple(b) for b in l["blocos"] if max(b)<128000]
    cnt=Counter(B)
    ytxt=tl.decode(list(y))
    s=st.setdefault(e,Counter())
    for b in B:
      H=sum(x!=z for x,z in zip(b,y))
      s["n"]+=1
      if H>=2:
        s["H2+"]+=1
        L=lev(b,y)
        if L<=1: s["H2+_lev1"]+=1
        bt=tl.decode(list(b))
        if bt.strip()==ytxt.strip() or clev(bt,ytxt)<=2: s["H2+_texto_quase_igual"]+=1
        if cnt[b]>=2: s["H2+_bloco_repetido"]+=1
        # prefix correct, rest differ (divergence point)
        if b[0]==y[0]: s["H2+_k1_ok"]+=1
      if H==1: s["H1"]+=1
      if H==0: s["H0"]+=1
  for e in ("topo","intermediaria","aberta"):
    s=st[e];print(g,e,{k:(v if k=="n" else round(v/s["n"],4)) for k,v in s.items()}, "frac lev1 entre H2+:",round(s["H2+_lev1"]/max(1,s["H2+"]),3),"repetido entre H2+:",round(s["H2+_bloco_repetido"]/max(1,s["H2+"]),3),"k1ok entre H2+:",round(s["H2+_k1_ok"]/max(1,s["H2+"]),3))
print("---shift e exemplos")
import random
for g in ("m","xl"):
  sh=Counter()
  ex=[]
  for l in C["resultado"][g]:
    key=(l["doc"],l["j"]);y=Y[key];e=E[key]
    B=[tuple(b) for b in l["blocos"] if max(b)<128000];cnt=Counter(B)
    for b in B:
      H=sum(x!=z for x,z in zip(b,y))
      if H>=2:
        sh[e,"n"]+=1
        if b[:3]==y[1:] or b[1:]==y[:3] or b[:2]==y[2:] or b[2:]==y[:2]: sh[e,"shift"]+=1
    if e=="topo" and g=="xl":
      wr=[(c,b) for b,c in cnt.most_common() if b!=y and sum(x!=z for x,z in zip(b,y))>=2 and c>=4]
      if wr: ex.append((tl.decode(list(y)),[(c,tl.decode(list(b))) for c,b in wr[:3]]))
  print(g,{k:v for k,v in sh.items()})
  random.seed(0)
  for x in random.sample(ex,min(12,len(ex))): print(repr(x))
