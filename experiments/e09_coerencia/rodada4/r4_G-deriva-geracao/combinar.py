"""r4_G-deriva-geracao: junta os 2 pontuadores (GPT-2 CPU e Pythia-410m 3050) e aplica o critério registrado no PLANO.md.

Uso: CALM_T6/.venv/bin/python combinar.py --gpt2 resultado_gpt2.json --pythia <fila3050/saidas/r4_G-deriva-geracao.json> [--saida combinado.json]
"""
import argparse
import json
from pathlib import Path

AQUI = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpt2", default=str(AQUI / "resultado_gpt2.json"))
    ap.add_argument("--pythia", required=True)
    ap.add_argument("--saida", default=str(AQUI / "resultado_combinado.json"))
    args = ap.parse_args()
    R = {"gpt2": json.load(open(args.gpt2))["analise"], "pythia-410m": json.load(open(args.pythia))["analise"]}
    out = {"fontes": {"gpt2": args.gpt2, "pythia-410m": args.pythia}, "comparacoes": {}}
    for tag in ("principal_sem_rep", "com_rep"):
        for comp in R["gpt2"][tag]:
            linhas = {}
            for p, an in R.items():
                a = an[tag][comp]
                linhas[p] = {k: a[k] for k in ("n_prompts", "lacuna_inicial", "lacuna_final", "razao_inicial_sobre_final", "razao_ic95",
                                               "final_sobre_inicial", "final_sobre_inicial_ic95", "inclinacao_nat_por_bloco", "inclinacao_ic95", "leitura")}
            acum = all(v["final_sobre_inicial"] > 2 and v["final_sobre_inicial_ic95"][0] > 1 for v in linhas.values())
            local = all(v["leitura"] == "local" for v in linhas.values())
            linhas["criterio"] = {"acumulacao_nos_2": acum, "local_nos_2": local, "concordam": len({v["leitura"] for k, v in linhas.items() if k != "criterio"}) == 1,
                                  "decisao": "reabre D (reancoragem) na R5" if acum else ("D congelado de vez; slide 'não é acúmulo de erro'" if local else "sem decisão")}
            out["comparacoes"][f"{tag}|{comp}"] = linhas
    json.dump(out, open(args.saida, "w"), ensure_ascii=False, indent=1)
    for k, v in out["comparacoes"].items():
        if k.startswith("principal"):
            print(k, v["criterio"])


if __name__ == "__main__":
    main()
