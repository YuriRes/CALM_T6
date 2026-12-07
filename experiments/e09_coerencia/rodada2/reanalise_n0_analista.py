import json, numpy as np, sys
from collections import defaultdict, Counter
EXP="<RAIZ_LINUX>/experimentos"
R2=EXP+"/_laco/rodada2"
NB=10000
def pct(a): a=np.asarray(a); a=a[np.isfinite(a)]; return [float(np.percentile(a,2.5)),float(np.percentile(a,97.5))]
out={}

# ---------------- B-ruido-z-mi
def bruido(f, tag):
    P=json.load(open(f))["por_posicao"]
    n=len(P); rng=np.random.default_rng(1)
    R=np.array([p["R_n2000"]["exc_mi"] for p in P]); Rr1=np.array([p["exc_mi_ref_r1"] for p in P])
    D34=np.array([p["D3.4_n2000"]["exc_mi"] for p in P]); Ds=np.array([p["D4.82_n2000"]["exc_mi"] for p in P])
    C=np.array([p["cab_exc_mi_n2000"] for p in P])
    acc=np.mean([p["D4.82_n2000"]["acc_tok"] for p in P])
    R5=np.array([p["R_n500"]["exc_mi"] for p in P]); D0=np.array([p["D0.0_n500"]["exc_mi"] for p in P])
    C5=np.array([p["cab_exc_mi_n500"] for p in P]); Ds5=np.array([p["D4.82_n500"]["exc_mi"] for p in P])
    docs=np.array([p["doc"] for p in P])
    def stats(idx):
        r=lambda a,b: a[idx].sum()/b[idx].sum()
        return dict(r34=r(D34,R), rs=r(Ds,R), cab=r(C,R), cab_r1=r(C,Rr1), r0=r(D0,R5),
                    d34=r(D34,R)-r(C,R), ds=r(Ds,R)-r(C,R), cab5=r(C5,R5), ds5=r(Ds5,R5), d5=r(Ds5,R5)-r(C5,R5))
    pt=stats(np.arange(n))
    bp=defaultdict(list); bd=defaultdict(list)
    ud=np.unique(docs); di={d:np.where(docs==d)[0] for d in ud}
    for _ in range(NB):
        s=stats(rng.integers(0,n,n))
        for k,v in s.items(): bp[k].append(v)
        idx=np.concatenate([di[d] for d in rng.choice(ud,len(ud))])
        s=stats(idx)
        for k,v in s.items(): bd[k].append(v)
    res={"arquivo":f.replace(EXP+"/",""),"posicoes":n,"documentos":int(len(ud)),"acc_tok_sigma_estrela":float(acc)}
    for k in pt: res[k]={"pontual":float(pt[k]),"ic95_pos":pct(bp[k]),"ic95_doc":pct(bd[k])}
    rs=res["rs"]; ci=rs["ic95_pos"]
    res["criterio"]={"ic_sigma_estrela_contem_0_314":ci[0]<=0.314<=ci[1],"ic_exclui_0_6":ci[1]<0.6,
        "razao_sigma_estrela_ge_0_6":rs["pontual"]>=0.6,"razao_sigma_estrela_bem_abaixo_0_2":ci[1]<0.2,
        "Hd_3_4_em_0_20_0_45":0.2<=res["r34"]["pontual"]<=0.45 and res["r34"]["ic95_pos"][0]<=0.314<=res["r34"]["ic95_pos"][1]}
    res["guardas"]={"razao_0sigma_ge_0_9":res["r0"]["pontual"]>=0.9,"acc_sigma_estrela_0_096_0_118":0.096<=acc<=0.118,
        "exc_R_positivo_ic_exclui_0":pct([R[rng.integers(0,n,n)].mean() for _ in range(2000)])[0]>0}
    return res
out["B-ruido-z-mi"]={"spark_N227":bruido(EXP+"/_spark/calm-fila/r2_B-ruido-z-mi.json","s"),
                     "linux_N100":bruido(R2+"/B-ruido-z-mi/resultado_n0.json","l")}

# ---------------- C-excesso-loop
E=json.load(open(R2+"/C-excesso-loop/resultado_n0.json"))["eventos"]
def cboot(key, filt=lambda e:True):
    ev=[e for e in E if filt(e) and e.get(key) is not None and np.isfinite(e[key])]
    d=np.array([e[key] for e in ev]); rng=np.random.default_rng(2)
    bm=[d[rng.integers(0,len(d),len(d))].mean() for _ in range(NB)]
    bmed=[np.median(d[rng.integers(0,len(d),len(d))]) for _ in range(NB)]
    cl=defaultdict(list)
    for e,x in zip(ev,d): cl[e["prompt"]].append(x)
    keys=list(cl); bc=[]
    for _ in range(NB):
        s=np.concatenate([cl[k] for k in rng.choice(keys,len(keys))]); bc.append(s.mean())
    # trimmed mean 10%
    def tm(a): a=np.sort(a); k=int(0.1*len(a)); return a[k:len(a)-k].mean()
    bt=[tm(d[rng.integers(0,len(d),len(d))]) for _ in range(NB)]
    return {"n":len(d),"clusters_prompt":len(keys),"media":float(d.mean()),"ic95_loops":pct(bm),"ic95_cluster_prompt":pct(bc),
            "mediana":float(np.median(d)),"ic95_mediana":pct(bmed),"media_aparada_10pc":float(tm(d)),"ic95_aparada":pct(bt),
            "frac_pos":float((d>0).mean()),"min":float(d.min()),"max":float(d.max())}
c={"principal":cboot("d"),"placebo_e_menos_2":cboot("d_placebo_e_menos_2"),"did":cboot("d_did"),
   "principal_entrada_ge_2":cboot("d",lambda e:e["entrada"]>=2)}
# paired: entrada minus placebo on same loops
ev=[e for e in E if e.get("d_placebo_e_menos_2") is not None]
dd=np.array([e["d"]-e["d_placebo_e_menos_2"] for e in ev]); rng=np.random.default_rng(3)
c["entrada_menos_placebo_pareado"]={"n":len(dd),"media":float(dd.mean()),"ic95":pct([dd[rng.integers(0,len(dd),len(dd))].mean() for _ in range(NB)]),"mediana":float(np.median(dd))}
c["criterio"]={"promove":c["principal"]["media"]>=0.4 and c["principal"]["ic95_loops"][0]>0 and c["principal"]["n"]>=30,
   "placebo_passa_criterio":c["placebo_e_menos_2"]["media"]>=0.4 and c["placebo_e_menos_2"]["ic95_loops"][0]>0}
c["por_fonte_n"]=dict(Counter(e["fonte"] for e in E))
out["C-excesso-loop"]=c

# ---------------- F-brinquedo
F=json.load(open(R2+"/F-brinquedo-ES-vs-CE/resultado_n0.json"))
pc=F["por_contexto"]; rng=np.random.default_rng(4)
def razoes(lam, idx, a="exc_mi", b="exc_mi_ref"):
    return np.mean([sum(pc[lam][s][i][a] for i in idx)/sum(pc[lam][s][i][b] for i in idx) for s in pc[lam]])
arr={lam:{s:(np.array([l["exc_mi"] for l in pc[lam][s]]),np.array([l["exc_mi_ref"] for l in pc[lam][s]])) for s in pc[lam]} for lam in pc}
def rz(lam,idx): return np.mean([arr[lam][s][0][idx].sum()/arr[lam][s][1][idx].sum() for s in arr[lam]])
nctx=64; boots=defaultdict(list)
for _ in range(NB):
    idx=rng.integers(0,nctx,nctx)
    r={lam:rz(lam,idx) for lam in arr}
    for lam in arr: boots[lam].append(r[lam])
    for lam in arr:
        if lam!="lambda=0.0": boots[lam+"-ES"].append(r[lam]-r["lambda=0.0"])
all_=np.arange(nctx); f={}
for lam in arr: f[lam]={"razao":float(rz(lam,all_)),"ic95_ctx":pct(boots[lam]),"razao_por_semente":F["resumo"]["bracos"][lam]["razao_por_semente"]}
for lam in arr:
    if lam!="lambda=0.0": f[lam+"_menos_ES"]={"dif":float(rz(lam,all_)-rz("lambda=0.0",all_)),"ic95_ctx":pct(boots[lam+"-ES"])}
br=F["resumo"]["bracos"]
f["guardas"]={"ref_0_ruido":F["resumo"]["sanidade_razao_0_ruido"],
  "acc_tok":{k:br[k]["acc_tok"] for k in br},"es_val":{k:br[k]["es_val"] for k in br},
  "piora_rel_es":{k:br[k].get("piora_rel_es_vs_ES") for k in br},
  "lambda1_viola_guarda_ES_10pc":br["lambda=1.0"]["piora_rel_es_vs_ES"]>0.10}
f["diagnosticos"]={k:{"tv_marginal":br[k]["tv_marginal"],"dist_sigma_mediana":br[k]["dist_sigma_mediana"],"frac_bloco_e_molde":br[k]["frac_bloco_e_molde"],
   "razao_tc":br[k]["razao_exc_tc_media_sementes"],
   "distintos_medio":float(np.mean([l["distintos"] for s in pc[k] for l in pc[k][s]]))} for k in br}
f["criterio"]={"ES_puro_le_0_5":f["lambda=0.0"]["razao"]<=0.5 and f["lambda=0.0"]["ic95_ctx"][1]<=0.5,
  "ES_CE_corrige":{k:(f[k]["razao"]>=0.8 and f[k+"_menos_ES"]["dif"]>=0.3 and f[k+"_menos_ES"]["ic95_ctx"][0]>0) for k in ["lambda=0.1","lambda=1.0"]}}
out["F-brinquedo-ES-vs-CE"]=f

# ---------------- B-posicao-the-escala: bootstrap pareado por prompt (o E8 usa mesmos prompts/sementes nas 3 escalas)
sys.path.insert(0,EXP+"/CALM_T6/src")
from calm_t6.upstream import carregar_tokenizer
tok=carregar_tokenizer("m"); the=tok(" the",add_special_tokens=False).input_ids[0]
FON={"m":EXP+"/CALM_T6/results/e08_n_extremo/geracao_m.json","l":EXP+"/_spark/calm-fila/e8_l_fp32.json","xl":EXP+"/_spark/calm-fila/e8_xl_fp32.json"}
def cont(ids):
    a=np.zeros(8); n=len(ids)-len(ids)%4
    for i in range(n): a[4+i%4]+=1; a[i%4]+= ids[i]==the
    return a
mats={}; keys=None
for e,fn in FON.items():
    g=[x for x in json.load(open(fn))["geracoes"] if x["regra"]=="T=1/2 N=2000"]
    d={}
    for x in g: d[(x["prompt_efetivo"][:80],x["semente"],x["continuacao"])]=cont(tok(x["texto"],add_special_tokens=False).input_ids)
    mats[e]=d
common=sorted(set(mats["m"])&set(mats["l"])&set(mats["xl"]))
prompts=sorted(set(k[0] for k in common))
def R(s): p=s[:4]/np.maximum(s[4:],1); return p[3]/p[:3].mean()
byp={e:{p:np.sum([mats[e][k] for k in common if k[0]==p],0) for p in prompts} for e in mats}
bypt={e:{k:mats[e][k] for k in common} for e in mats}
rng=np.random.default_rng(5); bp=defaultdict(list); bt=defaultdict(list)
for _ in range(NB):
    sel=rng.choice(len(prompts),len(prompts))
    s={e:np.sum([byp[e][prompts[i]] for i in sel],0) for e in mats}
    r={e:R(s[e]) for e in s}; bp["xl/m"].append(r["xl"]/r["m"]); bp["l/m"].append(r["l"]/r["m"]); bp["R_m"].append(r["m"]); bp["R_xl"].append(r["xl"])
    bp["p4_xl"].append(s["xl"][3]/s["xl"][7])
    selt=rng.choice(len(common),len(common))
    s={e:np.sum([bypt[e][common[i]] for i in selt],0) for e in mats}
    r={e:R(s[e]) for e in s}; bt["xl/m"].append(r["xl"]/r["m"]); bt["l/m"].append(r["l"]/r["m"])
tot={e:np.sum([mats[e][k] for k in common],0) for e in mats}
b={"textos_pareados":len(common),"prompts":len(prompts),
   "R":{e:float(R(tot[e])) for e in tot},"p_the_pos4":{e:float(tot[e][3]/tot[e][7]) for e in tot},
   "R_xl/R_m":{"pontual":float(R(tot["xl"])/R(tot["m"])),"ic95_prompt_pareado":pct(bp["xl/m"]),"ic95_texto_pareado":pct(bt["xl/m"])},
   "R_l/R_m":{"pontual":float(R(tot["l"])/R(tot["m"])),"ic95_prompt_pareado":pct(bp["l/m"]),"ic95_texto_pareado":pct(bt["l/m"])},
   "ic95_R_m_prompt":pct(bp["R_m"]),"ic95_R_xl_prompt":pct(bp["R_xl"]),"ic95_p4_xl_prompt":pct(bp["p4_xl"])}
b["criterio"]={"cai_com_escala":b["R_xl/R_m"]["pontual"]<=0.6 and b["R_xl/R_m"]["ic95_prompt_pareado"][1]<1,
   "nao_cai_ic_contem_1_ou_Rxl_ge_Rm":b["R_xl/R_m"]["ic95_prompt_pareado"][0]<=1<=b["R_xl/R_m"]["ic95_prompt_pareado"][1] or R(tot["xl"])>=R(tot["m"])}
out["B-posicao-the-escala"]=b
json.dump(out,open(sys.argv[1],"w"),ensure_ascii=False,indent=1,default=lambda o: o.item() if hasattr(o,"item") else str(o))
print(json.dumps(out,ensure_ascii=False,indent=1,default=lambda o: o.item() if hasattr(o,"item") else str(o)))
