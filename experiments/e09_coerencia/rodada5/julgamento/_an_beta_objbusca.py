import json, numpy as np
S="<RAIZ_LINUX>/experimentos/_laco/fila3050/saidas/"
B=S+"r5_F-beta-pequeno-16k_bracos/"; R3=S+"r3_F-receita-posto-brinquedo_bracos/"
def L(p): return json.load(open(p))
def v(j,m,k="por_contexto"): return np.array([c[m] for c in sorted(j[k],key=lambda c:c["ctx"])],float)
J={}
for s in range(3):
    J[("b025_r32",s)]=L(B+f"es_b0.25_16k_s{s}.json"); J[("b1_r32",s)]=L(R3+f"passos16k_s{s}.json")
    J[("b025_r8",s)]=L(B+f"es_b0.25_16k_r8_s{s}.json"); J[("b1_r8",s)]=L(B+f"passos16k_r8_s{s}.json")
rng=np.random.default_rng(12345); C=64; boots=[rng.integers(0,C,C) for _ in range(10000)]
ic=lambda a:[float(np.percentile(a,2.5)),float(np.percentile(a,97.5))]
out={}
def D(k1,k2,m):
    return np.stack([v(J[(k1,s)],m)-v(J[(k2,s)],m) for s in range(3)])
for m in ["frac_moldes","tv_conjunta","nll_gerador","distintos","es_val","tv_marginal","acc_tok"]:
    try:
        for nm,(a,b) in {"d32":("b025_r32","b1_r32"),"d8":("b025_r8","b1_r8"),"ruido_b1_8m32":("b1_r8","b1_r32"),"ruido_b025_8m32":("b025_r8","b025_r32")}.items():
            d=D(a,b,m); out[f"{nm}_{m}"]={"por_semente":[float(x) for x in d.mean(1)],"ic_por_semente":[ic([d[s,ix].mean() for ix in boots[:5000]]) for s in range(3)],"media":float(d.mean()),"ic95":ic([d[:,ix].mean() for ix in boots])}
    except KeyError as e: out[f"erro_{m}"]=str(e)
d32=D("b025_r32","b1_r32","frac_moldes"); d8=D("b025_r8","b1_r8","frac_moldes")
rz=[d8[:,ix].mean()/d32[:,ix].mean() for ix in boots]
out["razao_d8_d32"]={"pontual":float(d8.mean()/d32.mean()),"ic95":ic(rz)}
# moldes medios por braco
out["moldes_medios"]={k:float(np.mean([J[(k,s)]["resumo"]["frac_moldes"] for s in range(3)])) for k in ["b025_r32","b1_r32","b025_r8","b1_r8"]}
# interacao: (b025-b1)_32 - (b025-b1)_8
it=d32-d8; out["interacao_d32_menos_d8"]={"media":float(it.mean()),"ic95":ic([it[:,ix].mean() for ix in boots])}
# referencia gerador moldes
out["moldes_gerador_ref"]=float(np.mean(v(J[("b1_r8",0)],"frac_moldes","referencia_gerador")))
print(json.dumps(out,indent=1))
json.dump(out,open("<RAIZ_LINUX>/experimentos/_laco/rodada5/julgamento/_an_beta_objbusca.json","w"),indent=1)
