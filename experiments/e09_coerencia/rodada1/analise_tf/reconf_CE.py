import json, numpy as np
B="<RAIZ_LINUX>/experimentos/_spark/calm-fila/"
rng=np.random.default_rng(54321)
def bootg(groups,n=10000,stat=np.mean):
    ks=list(groups); vals=[np.asarray(groups[k],float) for k in ks]
    tot=float(stat(np.concatenate(vals))); ms=[]
    for _ in range(n):
        s=rng.integers(0,len(ks),len(ks)); ms.append(stat(np.concatenate([vals[j] for j in s])))
    return tot,[float(np.percentile(ms,2.5)),float(np.percentile(ms,97.5))]
out={}
# G concordance ES vs PLL
g=json.load(open(B+"r1_G-busca-x-modelo.json"))
ag=[];tot=0
for t in g["textos"]:
    c=t["continuacoes"]
    for v in ["geracao_N20000","geracao_T1","embaralhado","the_the","loop"]:
        if not(c["humano"]["valida"] and c[v]["valida"]): continue
        dp=c["humano"]["pll"]-c[v]["pll"]; de=c[v]["es"]-c["humano"]["es"]
        if dp==0 and de==0: continue
        ag.append(np.sign(dp)==np.sign(de))
out["G_concordancia_es_pll"]=dict(frac=float(np.mean(ag)),n=len(ag))
# C
c=json.load(open(B+"r1_C-quimeras-pmi.json")); ref=json.load(open("<RAIZ_LINUX>/experimentos/_laco/rodada1/C-quimeras-pmi/referencia.json"))
pp=c["por_posicao"]
def grp(key,filt=lambda p:True):
    d={}
    for p in pp:
        if filt(p) and p.get(key) is not None: d.setdefault(p["doc"],[]).append(p[key])
    return d
rc={}
for k in ["excesso_tc_mm","excesso_mi_pares_mm","excesso_mi_pares_mm_n_pequeno","excesso_tc_mm_n_pequeno"]:
    rc[k]=bootg(grp(k))
# paired ratio over positions with ref
def ratio_groups(kc,kr):
    d={}
    for p in pp:
        if p.get(kr) is not None: d.setdefault(p["doc"],[]).append((p[kc],p[kr]))
    ks=list(d); vals=[np.array(d[k]) for k in ks]
    def st(arrs): a=np.concatenate(arrs); return a[:,0].mean()/a[:,1].mean()
    tot=st(vals); ms=[]
    for _ in range(10000):
        s=rng.integers(0,len(ks),len(ks)); ms.append(st([vals[j] for j in s]))
    return float(tot),[float(np.percentile(ms,2.5)),float(np.percentile(ms,97.5))], int(sum(len(v) for v in vals))
rc["razao_excesso_mi_pares_N2000"]=ratio_groups("excesso_mi_pares_mm","excesso_mi_pares_ref_mm")
rc["razao_excesso_mi_pares_N500_vs_ref2000"]=ratio_groups("excesso_mi_pares_mm_n_pequeno","excesso_mi_pares_ref_mm")
rc["razao_mi_pares_soma_bruta"]=None
# marginal entropies CALM vs ref
hc=[np.mean(p["h_marg_mm"]) for p in pp]
er=[p["entropias_ref"] for p in ref["por_posicao"] if p.get("entropias_ref")]
rc["h_marg_media_calm"]=float(np.mean(hc)); rc["h_conj_media_calm"]=float(np.mean([p["h_conj_mm"] for p in pp]))
rc["entropias_ref_exemplo"]=er[0] if er else None
rc["distintos_mediana_calm"]=float(np.median([p["blocos_distintos"] for p in pp]))
rc["frac_pos_distintos_ge_1900"]=float(np.mean([p["blocos_distintos"]>=1900 for p in pp]))
pm=[p["pmi_verdadeiro"] for p in pp if p["pmi_verdadeiro"] is not None]
rc["pmi_verdadeiro"]=dict(n=len(pm),media=float(np.mean(pm)),mediana=float(np.median(pm)))
out["C"]=rc
# E-kv
k=json.load(open(B+"r1_E-kvcache-vs-forward.json"))
rk={}
for prec in ["bf16","fp32"]:
    rows=[r for r in k["por_passo_continuacao"] if r["precisao"]==prec]
    e=np.array([r["erro_rel_h"] for r in rows]); rk[prec]=dict(n=len(rows),max=float(e.max()),mediana=float(np.median(e)),
       frac_gt_1e2=float(np.mean(e>1e-2)),frac_gt_5e2=float(np.mean(e>5e-2)),
       top1=bootg({r["prompt"]:[] for r in rows} | {p:[float(r["top1_igual"]) for r in rows if r["prompt"]==p] for p in set(r["prompt"] for r in rows)}),
       frac_bloco_igual=float(np.mean([r["frac_amostras_bloco_igual"] for r in rows])),
       dif_frac_top_cache_menos_full=bootg({p:[r["frac_top_cache"]-r["frac_top_full"] for r in rows if r["prompt"]==p] for p in set(r["prompt"] for r in rows)}),
       ref_bf16_vs_fp32_mediana=float(np.median([r["erro_rel_bf16_vs_fp32_forward"] for r in rows])))
    passos=np.array([r["passo"] for r in rows]); rk[prec]["corr_erro_passo"]=float(np.corrcoef(passos,e)[0,1])
    rk[prec]["erro_medio_por_passo"]=[float(e[passos==s].mean()) for s in range(1,17)]
out["E_kv"]=rk
# E-cascata
ec=json.load(open(B+"r1_E-cascata-escala.json"))
re_={}
fl=lambda N:1/(N*(N-1))
N=1000
for m in ["m","xl"]:
    for excl in [False,True]:
        d={};raw=[];fh=[];fg=[]
        for r in ec["por_passo"]:
            if r["modelo"]!=m or r["passo"]!=16 or not r["valida"]: continue
            if excl and r["loop"]: continue
            ch=max(r["colisao_humano"],fl(N)); cg=max(r["colisao_gerado"],fl(N))
            d.setdefault(r["prompt_id"],[]).append(np.log(cg)-np.log(ch)); raw.append(np.log(cg)-np.log(ch))
            fh.append(r["colisao_humano"]==0); fg.append(r["colisao_gerado"]==0)
        key=m+("_sem_loop" if excl else "")
        # average within prompt first (as plan: média por prompt)
        pm={p:[np.mean(v)] for p,v in d.items()}
        re_[key]=dict(dif_log_passo16=bootg(pm),n_prompts=len(pm),n_geracoes=len(raw),frac_ger_pos=float(np.mean(np.array(raw)>0)),
            mediana=float(np.median(raw)),frac_humano_no_piso=float(np.mean(fh)),frac_gerado_no_piso=float(np.mean(fg)))
    # without floor: only rows where both >0
    d={}
    for r in ec["por_passo"]:
        if r["modelo"]==m and r["passo"]==16 and r["valida"] and r["colisao_humano"]>0 and r["colisao_gerado"]>0:
            d.setdefault(r["prompt_id"],[]).append(np.log(r["colisao_gerado"])-np.log(r["colisao_humano"]))
    re_[m+"_sem_piso"]=dict(dif=bootg({p:[np.mean(v)] for p,v in d.items()}),n_prompts=len(d))
    # mean collision levels step 16
    rows=[r for r in ec["por_passo"] if r["modelo"]==m and r["passo"]==16]
    re_[m+"_colisao_media_passo16"]=dict(humano=float(np.mean([r["colisao_humano"] for r in rows])),gerado=float(np.mean([r["colisao_gerado"] for r in rows])),
        distintos_humano=float(np.mean([r["distintos_humano"] for r in rows])),distintos_gerado=float(np.mean([r["distintos_gerado"] for r in rows])))
    r1=[r for r in ec["por_passo"] if r["modelo"]==m and r["passo"]==1]
    re_[m+"_passo1_identico"]=all(r["colisao_humano"]==r["colisao_gerado"] for r in r1)
out["E_cascata"]=re_
print(json.dumps(out,indent=1))
json.dump(out,open("<RAIZ_LINUX>/experimentos/_laco/rodada1/_analise_tf/reconf_CE.json","w"),indent=1)
