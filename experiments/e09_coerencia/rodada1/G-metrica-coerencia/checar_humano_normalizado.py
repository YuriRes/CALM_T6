"""Checagem do revisor (G1): repete previsões 1 e 2 com os textos humanos normalizados como o prompt_efetivo do E8
(clean_up_tokenization do transformers: " ," -> ",", " ." -> ".", " 's" -> "'s" etc.; "@-@" mantido, como no E8).
Mesmos documentos, mesmos sintéticos (semente 0), mesma métrica S. Saída: resultado_n0_humano_normalizado.json.
Uso (Linux, CPU): CUDA_VISIBLE_DEVICES= CALM_T6/.venv/bin/python .../checar_humano_normalizado.py
"""
import json, random, sys, time
from pathlib import Path
import numpy as np
AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import metrica as M  # noqa: E402
from transformers import PreTrainedTokenizerBase  # noqa: E402
lim = PreTrainedTokenizerBase.clean_up_tokenization

def main():
    t0 = time.time()
    M.torch.set_num_threads(8)
    juiz = M.Juiz(); r = random.Random(0)
    sint = []
    for h in M.humanos():
        v = M.sinteticos(h["palavras"], r)                 # construídos no texto cru (separador " . "), como no original
        p = lim(h["prompt"])
        sc = {k: juiz.pontuar(p, lim(t)) for k, t in v.items()}
        sint.append({"doc": h["doc"], "escores": sc})
    acc = {}
    for alt in ("loop", "embaralhado", "salada"):
        acc[alt] = {}
        for nm in ("S", "ppl_crua", "ppl_novos", "frac_copiada"):
            a = [M.acerto(x["escores"]["humano"][nm], x["escores"][alt][nm]) for x in sint]
            acc[alt][nm] = {"acuracia": float(np.mean(a)), "ic95": M.boot(a)}
    hS = [x["escores"]["humano"]["S"] for x in sint]
    hum = {"n": len(sint), "S_media": float(np.mean(hS)), "S_ic95": M.boot(hS),
           "ppl_crua_geom": float(np.exp(np.mean([np.log(x["escores"]["humano"]["ppl_crua"]) for x in sint]))),
           "ppl_novos_geom": float(np.exp(np.mean([np.log(x["escores"]["humano"]["ppl_novos"]) for x in sint])))}
    orig = json.load(open(AQUI / "resultado_n0.json"))
    pc = orig["previsao2_por_config"]
    nao_piores = {"S": [f"{m} {rg}" for m, vv in pc.items() for rg, v in vv.items() if v["S_media"] <= hum["S_media"]],
                  "ppl_novos": [f"{m} {rg}" for m, vv in pc.items() for rg, v in vv.items() if v["ppl_novos_geom"] <= hum["ppl_novos_geom"]],
                  "ppl_crua": [f"{m} {rg}" for m, vv in pc.items() for rg, v in vv.items() if v["ppl_crua_geom"] <= hum["ppl_crua_geom"]]}
    out = {"meta": {"descricao": "checagem do revisor: humanos normalizados como prompt_efetivo do E8", "segundos": time.time() - t0},
           "previsao1_sinteticos": acc, "previsao2_humano_normalizado": hum,
           "previsao2_configs_nao_piores_que_humano": nao_piores, "sinteticos": sint}
    (AQUI / "resultado_n0_humano_normalizado.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("previsao1_sinteticos", "previsao2_humano_normalizado", "previsao2_configs_nao_piores_que_humano", "meta")}, indent=1, ensure_ascii=False))

if __name__ == "__main__":
    main()
