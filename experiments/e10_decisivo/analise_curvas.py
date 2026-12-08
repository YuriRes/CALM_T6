"""Revisor (adendo 2 do PLANO): trajetória de R na validação do Pile, para separar "treino curto" de "h pobre".

R_val(t) = BPB_val(CALM+leitura, passo t) / BPB_val(Pythia+leitura, passo t), nos MESMOS documentos de validação
(os 300 primeiros elegíveis, empacotados em cada tokenizer; bytes-alvo de cada braço). CPU, sem GPU, lê só os JSONs.
Critério registrado (adendo 2, item 4): R "estável" se |R_val(100%) / R_val(50%) − 1| ≤ 0,02 e
|R_val(100%) / R_val(80%) − 1| ≤ 0,01. Se R_val ainda CAI (CALM alcançando), a parte "B" do veredito vira
limite superior ("possível subtreino da leitura do CALM"). Também serve de proxy de R antes do dec_aval.
Uso: $PY analise_curvas.py --calm dec_treino_calm.json --pythia dec_treino_pythia.json [--saida analise_curvas.json]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def _val(caminho):
    d = json.loads(Path(caminho).read_text())
    return d, {v["passo"]: v for v in d.get("validacao", [])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calm", required=True)
    ap.add_argument("--pythia", required=True)
    ap.add_argument("--saida", default=None)
    a = ap.parse_args()
    dc, vc = _val(a.calm)
    dp, vp = _val(a.pythia)
    N = dc.get("N")
    out = {"N_calm": N, "N_pythia": dp.get("N"), "mesmo_N": N == dp.get("N"),
           "mesmo_hash_docs": dc.get("hash_lista_docs_treino") == dp.get("hash_lista_docs_treino"),
           "completos": [dc.get("completo"), dp.get("completo")],
           "bytes_alvo_vistos": {"calm": dc.get("bytes_alvo_vistos"), "pythia": dp.get("bytes_alvo_vistos")}}
    comuns = sorted(set(vc) & set(vp))
    traj = []
    for s in comuns:
        if s == 0:
            continue
        traj.append({"passo": s, "fracao": s / N if N else None, "bpb_calm": vc[s]["bpb"], "bpb_pythia": vp[s]["bpb"],
                     "R_val": vc[s]["bpb"] / vp[s]["bpb"],
                     "R_val_por_posicao": [c / p for c, p in zip(vc[s]["bits_por_posicao"], vp[s]["bits_por_posicao"])]})
    out["trajetoria"] = traj

    def em(fr):
        if not traj or not N:
            return None
        return min(traj, key=lambda t: abs(t["passo"] - fr * N))

    t50, t80, t100 = em(0.5), em(0.8), em(1.0)
    if t50 and t100 and t80:
        r50, r80, r100 = t50["R_val"], t80["R_val"], t100["R_val"]
        estavel = abs(r100 / r50 - 1) <= 0.02 and abs(r100 / r80 - 1) <= 0.01
        out["convergencia_R"] = {"R_val_50": r50, "R_val_80": r80, "R_val_100": r100,
                                 "var_50_100": r100 / r50 - 1, "var_80_100": r100 / r80 - 1, "estavel": estavel,
                                 "leitura": ("estável: R não depende do orçamento no fim do treino" if estavel else
                                             ("R ainda CAI: CALM alcançando; parte B do veredito = limite superior"
                                              if r100 < r50 else "R ainda SOBE: Pythia aprende mais rápido no fim"))}
        # queda relativa de BPB entre 50% e 100% em cada braço (o cosseno achata o fim: comparar braços entre si)
        out["queda_50_100"] = {"calm": 1 - t100["bpb_calm"] / t50["bpb_calm"],
                               "pythia": 1 - t100["bpb_pythia"] / t50["bpb_pythia"]}
    print(json.dumps({k: v for k, v in out.items() if k != "trajetoria"}, ensure_ascii=False, indent=1))
    for t in traj:
        print("passo %5d  calm %.4f  pythia %.4f  R_val %.4f" % (t["passo"], t["bpb_calm"], t["bpb_pythia"], t["R_val"]))
    if a.saida:
        Path(a.saida).write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
