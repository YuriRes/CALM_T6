import json, sys, numpy as np, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
torch.set_num_threads(10)
d = json.load(open("<RAIZ_LINUX>/experimentos/_spark/calm-fila/r1_G-busca-x-modelo.json"))
nome = sys.argv[1]
tok = AutoTokenizer.from_pretrained(nome); m = AutoModelForCausalLM.from_pretrained(nome, torch_dtype=torch.float32).eval()
vars_ = ["humano","geracao_N20000","geracao_T1","embaralhado","the_the","loop"]
res = {v: [] for v in vars_}; calm = {v: [] for v in vars_}
for t in d["textos"]:
    p = tok(t["prompt"])["input_ids"][-512:]
    for v in vars_:
        c = tok(t["continuacoes"][v]["texto"])["input_ids"]
        ids = torch.tensor([p + c])
        with torch.no_grad(): lp = torch.log_softmax(m(ids).logits[0, :-1].float(), -1)
        tgt = ids[0, 1:]; ll = lp[torch.arange(len(tgt)), tgt][len(p)-1:]
        res[v].append(ll.mean().item()); calm[v].append(float(t["continuacoes"][v]["pll"]))
rng = np.random.default_rng(0)
def ic(x):
    x = np.array(x); b = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(10000)]
    return [round(x.mean(),3), round(np.percentile(b,2.5),3), round(np.percentile(b,97.5),3)]
out = {"modelo": nome, "media_logp_tok": {v: round(float(np.mean(res[v])),3) for v in vars_}, "comparacoes": {}}
for v in vars_[1:]:
    dif = np.array(res["humano"]) - np.array(res[v]); dc = np.array(calm["humano"]) - np.array(calm[v])
    out["comparacoes"][v] = {"humano_menos_var_ic95": ic(dif), "frac_humano_vence": float((dif > 0).mean()),
        "concord_sinal_com_calm": float((np.sign(dif) == np.sign(dc)).mean()),
        "spearman_dif_com_calm": float(np.corrcoef(np.argsort(np.argsort(dif)), np.argsort(np.argsort(dc)))[0,1])}
out["por_prompt"] = res
print(json.dumps({k: v for k, v in out.items() if k != "por_prompt"}, indent=1, ensure_ascii=False))
json.dump(out, open(f"<RAIZ_LINUX>/experimentos/_laco/rodada1/G-busca-x-modelo/validacao_interpretacao/resultado_{nome.split('/')[-1]}.json", "w"), indent=1)
