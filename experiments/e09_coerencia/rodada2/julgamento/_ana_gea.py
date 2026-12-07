import json, math, numpy as np
from collections import defaultdict
E="<RAIZ_LINUX>/experimentos"
J=E+"/_laco/rodada2/julgamento"
rng=np.random.default_rng(20261207); B=10000
def wilson(k,n,z=1.959964):
    if n==0: return [None,None]
    p=k/n; d=1+z*z/n; c=p+z*z/(2*n); r=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))
    return [(c-r)/d,(c+r)/d]
def clboot(vals,groups,stat=np.mean):
    g=defaultdict(list)
    for v,k in zip(vals,groups): g[k].append(v)
    keys=list(g); arr=[np.array(g[k]) for k in keys]; n=len(keys)
    bs=[]
    for _ in range(B):
        idx=rng.integers(0,n,n); bs.append(stat(np.concatenate([arr[i] for i in idx])))
    return [float(np.percentile(bs,2.5)),float(np.percentile(bs,97.5))]
# ---- metricas automaticas
def gens(f):
    d=json.load(open(E+"/_spark/calm-fila/"+f)); G={}
    for g in d["geracoes"]: G[(g["condicao"],g["prompt_id"],int(g["semente"]))]=g
    return d,G
out={"meta":{"autor":"analista geracao-e-ancora (W2 r2)","bootstrap":"cluster por prompt (16 grupos), 10000 reamostragens, semente 20261207","data":"2026-12-07"}}
auto={}
for f,pares in (("r2_D-centroide-medoide.json",[("centroide","oficial"),("medoide","oficial")]),
                ("r2_D-penalidade-latente.json",[("pen_0.5","oficial"),("pen_1","oficial"),("filtro","oficial")])):
    d,G=gens(f); keys=sorted({(p,s) for (c,p,s) in G})
    for a,b in pares:
        ra=np.array([float(G[(a,p,s)]["repeticao_4gramas"]) for p,s in keys]); rb=np.array([float(G[(b,p,s)]["repeticao_4gramas"]) for p,s in keys])
        la=np.array([float(G[(a,p,s)]["log_ppl_gpt2"]) for p,s in keys]); lb=np.array([float(G[(b,p,s)]["log_ppl_gpt2"]) for p,s in keys])
        da=np.array([float(G[(a,p,s)]["diversidade_blocos"]) for p,s in keys]); db=np.array([float(G[(b,p,s)]["diversidade_blocos"]) for p,s in keys])
        grp=[p for p,s in keys]
        dr=ra-rb; dl=la-lb
        # reducao relativa com IC (razao de medias)
        g=defaultdict(list)
        for i,k in enumerate(grp): g[k].append(i)
        ks=list(g); rel=[]
        for _ in range(B):
            idx=np.concatenate([g[ks[j]] for j in rng.integers(0,len(ks),len(ks))]); rel.append(1-ra[idx].mean()/rb[idx].mean())
        auto[f"{a}-{b}"]={"n":len(keys),"rep4_a":ra.mean(),"rep4_b":rb.mean(),"dif_rep4":dr.mean(),"dif_rep4_ic95":clboot(dr,grp),
            "reducao_relativa_rep4":1-ra.mean()/rb.mean(),"reducao_relativa_ic95":[float(np.percentile(rel,2.5)),float(np.percentile(rel,97.5))],
            "razao_ppl_geom":float(math.exp(dl.mean())),"razao_ppl_ic95":[math.exp(x) for x in clboot(dl,grp)],
            "dif_diversidade":float((da-db).mean()),"dif_diversidade_ic95":clboot(da-db,grp)}
    if "decodificacao" in d["resumo"]: auto["_fallback_"+f]=d["resumo"]["decodificacao"]
    else: auto["_fallback_"+f]={k:{kk:v[kk] for kk in ("fallback_total","fallback_oficial_contrafactual","diversidade_blocos_media","peso_medio","p_escolhido_repesado","p_escolhido_sem_peso","maxcos_media_candidatos","fracao_candidatos_cos_gt_0_9")} for k,v in d["resumo"]["amostrador"].items()}
    # determinismo oficial
d1,G1=gens("r2_D-centroide-medoide.json"); d2,G2=gens("r2_D-penalidade-latente.json")
auto["determinismo_oficial_iguais"]=sum(G1[k]["tokens"]==G2[k]["tokens"] for k in G1 if k[0]=="oficial")
out["metricas_automaticas"]=auto
# ---- juizes
n=json.load(open(J+"/notas_juizes.json")); gab=json.load(open(J+"/_chave/gabarito.json"))["gabarito"]
jz=[{x["id"]:x for x in j["julgamentos"]} for j in n]
sets={"H-P":"humano","P-XL":"pythia_p09","P-M":"pythia_p09","XL-M":"calm_xl","D-centroide-oficial":"centroide","D-medoide-oficial":"medoide","D-pen0.5-oficial":"pen_0.5","D-pen1-oficial":"pen_1"}
jud={}
for c,alvo in sets.items():
    ids=[i for i,g in gab.items() if g["conjunto"]==c]
    res={"n_pares":len(ids),"alvo":alvo}
    prefs=[]
    for k,J_ in enumerate(jz):
        v=[0.5 if J_[i]["escolha"]=="empate" else (1.0 if gab[i][J_[i]["escolha"]]==alvo else 0.0) for i in ids]
        kk=float(sum(v)); dec=[x for x in v if x!=0.5]
        res[f"juiz{k+1}"]={"pref_alvo_empate_meio":kk/len(ids),"k":kk,"vitorias":int(sum(x==1 for x in v)),"derrotas":int(sum(x==0 for x in v)),"empates":int(sum(x==0.5 for x in v)),
          "wilson95":wilson(kk,len(ids)),"cluster95":clboot(v,[gab[i]["prompt_id"] for i in ids]),
          "so_decisivos":{"n":len(dec),"pref":(sum(dec)/len(dec)) if dec else None,"wilson95":wilson(sum(dec),len(dec))}}
        prefs.append(v)
    m=(np.array(prefs[0])+np.array(prefs[1]))/2
    res["concordancia_3cat"]=float(np.mean(np.array(prefs[0])==np.array(prefs[1])))
    a0=np.array(prefs[0]); a1=np.array(prefs[1]); po=res["concordancia_3cat"]
    pe=sum(np.mean(a0==c)*np.mean(a1==c) for c in (0,0.5,1)); res["kappa_cohen_3cat"]=float((po-pe)/(1-pe)) if pe<1 else None
    res["discordancia_oposta"]=int(np.sum(np.abs(a0-a1)==1))
    res["media_2_juizes"]={"pref_alvo":float(m.mean()),"cluster95":clboot(m,[gab[i]["prompt_id"] for i in ids]),
        "wilson_pooled_2n":wilson(float(sum(prefs[0])+sum(prefs[1])),2*len(ids))}
    # coerencia/loop por condicao
    for k,J_ in enumerate(jz):
        res[f"juiz{k+1}"]["coerencia_media_escolhido"]=float(np.mean([J_[i]["coerencia"] for i in ids]))
        res[f"juiz{k+1}"]["loop_frac"]=float(np.mean([bool(J_[i]["loop"]) for i in ids]))
    if c.startswith("D-pen"):  # empates por construcao (a07 s0/s1) contados 0,5
        for k in (1,2):
            kk=res[f"juiz{k}"]["k"]; res[f"juiz{k}"]["com_empates_construcao_0.5"]={"pref":(kk+1.0)/(len(ids)+2),"n":len(ids)+2,"wilson95_aprox":wilson(kk+1,len(ids)+2)}
    jud[c]=res
# controles
ctrl={}
for c in ("CTRL-humano-loop","CTRL-identico"):
    ids=[i for i,g in gab.items() if g["conjunto"]==c]; r={"n":len(ids)}
    for k,J_ in enumerate(jz):
        if c=="CTRL-humano-loop":
            r[f"juiz{k+1}_acerto_humano"]=float(np.mean([gab[i][J_[i]["escolha"]]=="humano" for i in ids]))
        else:
            r[f"juiz{k+1}_escolhas"]={e:int(sum(J_[i]["escolha"]==e for i in ids)) for e in ("A","B","empate")}
    ctrl[c]=r
allexp=[i for i,g in gab.items() if g["tipo"]=="experimental"]
for k,J_ in enumerate(jz):
    ctrl[f"juiz{k+1}_A_B_empate_experimentais"]={e:int(sum(J_[i]["escolha"]==e for i in allexp)) for e in ("A","B","empate")}
allexp=[i for i,g in gab.items() if g["tipo"]=="experimental"]
ctrl["concordancia_geral_experimentais"]=float(np.mean([jz[0][i]["escolha"]==jz[1][i]["escolha"] for i in allexp]))
out["julgamento"]=jud; out["controles_juiz"]=ctrl
def conv(o):
    if isinstance(o,dict): return {k:conv(v) for k,v in o.items()}
    if isinstance(o,(list,tuple)): return [conv(v) for v in o]
    if isinstance(o,(np.floating,)): return float(o)
    if isinstance(o,(np.integer,)): return int(o)
    return o
json.dump(conv(out),open("<RAIZ_LINUX>/experimentos/_laco/rodada2/_analise_gea_bruta.json","w"),indent=1,ensure_ascii=False)
print(json.dumps(conv(out),indent=1,ensure_ascii=False))
