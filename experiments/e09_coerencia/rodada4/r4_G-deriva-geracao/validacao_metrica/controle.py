# Validador adversarial (métrica): teto (embaralhar tokens) e artefato posicional (permutar blocos) sob GPT-2, CPU.
import sys, json, numpy as np
sys.path.insert(0, "<RAIZ_LINUX>/experimentos/_laco/rodada4/r4_G-deriva-geracao")
import rodar, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
torch.set_num_threads(6)
tc = rodar.carregar_tokenizer("m")
tp = AutoTokenizer.from_pretrained("gpt2"); m = AutoModelForCausalLM.from_pretrained("gpt2").eval()
T = [t for t in rodar.montar_textos(tc) if t["conjunto"] == "G-T1" and t["lado"] in ("calm_xl_T1", "pythia_T1_puro")]
rng = np.random.default_rng(1)
out = []
for t in T:
    c = t["cont_ids"]; nb = len(c)//4
    flags = rodar.rep_por_bloco(c)
    for var in ("perm_blocos", "emb_tokens"):
        for r in range(2 if var == "perm_blocos" else 1):
            if var == "perm_blocos":
                perm = rng.permutation(nb); c2 = sum([c[4*j:4*j+4] for j in perm], []); fl = [flags[j] for j in perm]
            else:
                perm = None; c2 = list(rng.permutation(c)); fl = [False]*nb
            it = dict(t, cont_ids=c2)
            res = rodar.pontuar(m, tp, tc, it, "cpu", 1024)
            out.append({"lado": t["lado"], "prompt": t["prompt"], "semente": t["semente"], "var": var, "rep": r,
                        "perm": None if perm is None else perm.tolist(), "nll": res["nll_bloco"], "flag": fl})
json.dump(out, open("<RAIZ_LINUX>/experimentos/_laco/rodada4/r4_G-deriva-geracao/_validacao_metrica/controle_gpt2.json", "w"))
print("ok", len(out))
