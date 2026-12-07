import sys, json, numpy as np
from pathlib import Path
A=Path("<RAIZ_LINUX>/experimentos/_laco/rodada2/C-excesso-loop")
sys.path.insert(0,str(A)); sys.path.insert(0,"<RAIZ_LINUX>/experimentos/CALM_T6/src")
import analisar as an
from lacos import analisar_sequencia
tok=an.carregar_tokenizer("m")
G=[];vistos=set()
for arq,conds in an.FONTES.items():
    d=json.loads((an.FILA/arq).read_text()); passos={}
    for p in d["passos"]:
        passos.setdefault((p["condicao"],str(p["prompt_id"]),int(p["semente"]),int(p["continuacao"])),{})[int(p["passo"])]=p
    cp={}
    for g in d["geracoes"]:
        if g["condicao"] not in conds: continue
        ps=passos.get((g["condicao"],str(g["prompt_id"]),int(g["semente"]),int(g["continuacao"])))
        if not ps: continue
        cont=[int(t) for t in an.lista(g["tokens"])]
        s=(g["prompt_texto"],tuple(cont))
        if s in vistos: continue
        vistos.add(s)
        if g["prompt_texto"] not in cp: cp[g["prompt_texto"]]=tok(g["prompt_texto"],add_special_tokens=False)["input_ids"]
        a=analisar_sequencia(cp[g["prompt_texto"]],cont)
        n=max(ps)+1
        fr=np.array([float(ps[i]["fracao_bloco_mais_votado"]) if i in ps else np.nan for i in range(n)])
        # per-block copied fraction (4-gram ending in token already seen) - recompute
        seq=cp[g["prompt_texto"]]+cont;P=len(cp[g["prompt_texto"]]);first=set();cop=[]
        for j in range(len(seq)):
            if j>=3:
                gg=tuple(seq[j-3:j+1])
                if j>=P: cop.append(gg in first)
                first.add(gg)
            elif j>=P: cop.append(False)
        # block-level exact repeat: block tokens equal to any earlier 4-token window
        G.append(dict(f=arq,c=g["condicao"],p=str(g["prompt_id"]),loop=a["loop"],ini=a["inicio"],e=a["inicio"]//4 if a["loop"] else None,fr=fr,n=n,cop=np.array(cop),frouxa=a["frouxa_inicio"],cont=cont,pl=P,seq=seq))
print(len(G),sum(g["loop"] for g in G))
grp={}
for g in G: grp.setdefault((g["f"],g["c"],g["p"]),[]).append(g)
L=lambda x:np.log(max(x,1e-6))
rows=[]
for k,gs in grp.items():
    for g in gs:
        if not g["loop"]: continue
        e=g["e"]
        ct=[c for c in gs if c is not g and (not c["loop"] or c["e"]>e+3) and e<c["n"] and not np.isnan(c["fr"][e])]
        r=dict(e=e,mod=g["ini"]%4,pr=g["f"]+"|"+g["p"],f=g["f"])
        for off in range(-4,4):
            t=e+off
            if t<0 or t>=g["n"] or np.isnan(g["fr"][t]): continue
            cc=[c for c in ct if t<c["n"] and not np.isnan(c["fr"][t])]
            if cc: r[off]=L(g["fr"][t])-np.mean([L(c["fr"][t]) for c in cc])
        # copied tokens in block e and e-1 (token-level copy flags)
        r["cop_e"]=g["cop"][4*e:4*e+4].mean()
        r["cop_em1"]=g["cop"][max(0,4*e-4):4*e].mean() if e>0 else np.nan
        # block e is exact copy of an earlier 4-token window in seq
        P=g["pl"];be=tuple(g["seq"][P+4*e:P+4*e+4])
        prev=g["seq"][:P+4*e]
        r["bloco_copia"]=any(tuple(prev[i:i+4])==be for i in range(len(prev)-3))
        r["frouxa_antes"]=g["frouxa"] is not None and g["frouxa"]<g["ini"]
        rows.append(r)
def bs(x,gr=None,B=5000):
    x=np.array(x);rng=np.random.default_rng(0)
    m=x[rng.integers(0,len(x),(B,len(x)))].mean(1)
    out=[round(x.mean(),3),round(np.median(x),3),[round(np.percentile(m,2.5),3),round(np.percentile(m,97.5),3)]]
    if gr is not None:
        gr=np.array(gr);u=np.unique(gr);mem=[np.where(gr==v)[0] for v in u]
        mc=[x[np.concatenate([mem[i] for i in rng.integers(0,len(u),len(u))])].mean() for _ in range(B)]
        out.append([round(np.percentile(mc,2.5),3),round(np.percentile(mc,97.5),3)])
    return out
print("n loops",len(rows))
# balanced sample: offsets -3..+2 all present
bal=[r for r in rows if all(o in r for o in range(-3,3))]
print("amostra balanceada",len(bal))
for o in range(-4,4):
    s=[r for r in rows if o in r]
    print("off",o,"n",len(s),bs([r[o] for r in s],[r["pr"] for r in s]), " bal:",bs([r[o] for r in bal]) if o in range(-3,3) else "")
print("bloco e é cópia exata de janela anterior:",np.mean([r["bloco_copia"] for r in rows]))
print("cop_e medio",np.mean([r["cop_e"] for r in rows]),"cop_e-1",np.nanmean([r["cop_em1"] for r in rows]))
for m in range(4):
    s=[r for r in rows if r["mod"]==m]
    if len(s)>2: print("ini%4=",m,"n",len(s),"d0",bs([r[0] for r in s]),"d-1",bs([r[-1] for r in s if -1 in r]))
for fl in (True,False):
    s=[r for r in rows if r["bloco_copia"]==fl]
    if len(s)>2: print("bloco_copia",fl,len(s),"d0",bs([r[0] for r in s]),"d-1",bs([r[-1] for r in s if -1 in r]) if sum(-1 in r for r in s)>2 else "")
for fl in (True,False):
    s=[r for r in rows if r["frouxa_antes"]==fl]
    if len(s)>2: print("frouxa_antes",fl,len(s),"d0",bs([r[0] for r in s]),"d-2",bs([r[-2] for r in s if -2 in r]) if sum(-2 in r for r in s)>2 else "")
s=[r for r in rows if "E-contexto" not in r["f"]]
print("sem E-contexto n",len(s),"d0",bs([r[0] for r in s],[r["pr"] for r in s]),"d-2",bs([r[-2] for r in s if -2 in r]))
# within-generation step change e vs e-1 paired, controls differenced
s=[r for r in rows if -1 in r]
print("d0-d(-1)",len(s),bs([r[0]-r[-1] for r in s],[r["pr"] for r in s]))
s=[r for r in rows if 1 in r and -1 in r]
print("d(+1)-d(-1)",len(s),bs([r[1]-r[-1] for r in s],[r["pr"] for r in s]))
print("---- blocos sem nenhum token copiado (nem tokens do 4-grama de origem) ----")
# recompute per-row block contamination: a block is 'limpo' if no token in it belongs to any repeated 4-gram (as later or earlier occurrence? use: no token is end/part of a 4-gram already seen)
idx={}
for k,gs in grp.items():
    for g in gs:
        if g["loop"]:
            P=g["pl"];seq=g["seq"];seen=set();part=np.zeros(len(seq),bool)
            for j in range(3,len(seq)):
                gg=tuple(seq[j-3:j+1])
                if gg in seen and j>=P: part[j-3:j+1]=True
                seen.add(gg)
            g["part"]=part[P:]
rows2=[]
for k,gs in grp.items():
    for g in gs:
        if not g["loop"]: continue
        e=g["e"];ct=[c for c in gs if c is not g and (not c["loop"] or c["e"]>e+3)]
        for off in (-3,-2,-1,0):
            t=e+off
            if t<0 or np.isnan(g["fr"][t]): continue
            limpo=not g["part"][4*t:4*t+4].any()
            cc=[c for c in ct if t<c["n"] and not np.isnan(c["fr"][t])]
            rows2.append(dict(off=off,limpo=limpo,d=L(g["fr"][t])-np.mean([L(c["fr"][t]) for c in cc]),pr=g["f"]+"|"+g["p"]))
for off in (-3,-2,-1,0):
    for lp in (True,False):
        s=[r for r in rows2 if r["off"]==off and r["limpo"]==lp]
        if len(s)>2: print("off",off,"limpo" if lp else "contaminado","n",len(s),bs([r["d"] for r in s],[r["pr"] for r in s]))
