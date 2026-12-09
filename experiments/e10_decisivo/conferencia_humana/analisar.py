"""Conferência humana do julgamento cego da v7L: preferências por comparação, controles e concordância com os juízes.

Lê o mapa dos pares (esta pasta) e as respostas (results/e10_decisivo/conferencia_humana_respostas.json) e grava
results/e10_decisivo/conferencia_humana_analise.json. Só biblioteca padrão.

Uso (da raiz do repositório): python experiments/e10_decisivo/conferencia_humana/analisar.py
"""
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[3]
MAPA = RAIZ / "experiments/e10_decisivo/conferencia_humana/mapa_pares.json"
RESP = RAIZ / "results/e10_decisivo/conferencia_humana_respostas.json"
SAIDA = RAIZ / "results/e10_decisivo/conferencia_humana_analise.json"

ALVO = {"K1": "calm_leitura7_T1", "K2": "calm_leitura7_T1", "K3": "calm_leitura7_T1",
        "CTRL_pythia_x_oficial": "pythia_T1"}


def wilson(v, n, z=1.959964):
    if n == 0:
        return None
    p = v / n
    den = 1 + z * z / n
    centro = (p + z * z / (2 * n)) / den
    meia = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(centro - meia, 3), round(centro + meia, 3)]


def main():
    mapa = json.load(open(MAPA))["perguntas"]
    resp = json.load(open(RESP))
    cont = defaultdict(Counter)
    conc = {"juiz1": [0, 0], "juiz2": [0, 0]}
    por_bloco = Counter()
    for r in resp["respostas"]:
        por_bloco[r["bloco"]] += 1
        for chave, escolha in r["respostas"].items():
            q = mapa[chave]
            norm = "empate" if escolha == "E" else escolha
            for j in ("juiz1", "juiz2"):
                conc[j][0] += norm == q[j]
                conc[j][1] += 1
            par = q["par"]
            if par == "CTRL_identico":
                cont[par]["empate" if norm == "empate" else "nao_empate"] += 1
                continue
            if norm == "empate":
                cont[par]["empate"] += 1
            else:
                cont[par]["alvo" if q[norm] == ALVO[par] else "outro"] += 1
    saida = {"fonte": {"mapa": str(MAPA.relative_to(RAIZ)), "respostas": str(RESP.relative_to(RAIZ))},
             "coletado": resp["coletado"], "parcial": resp["parcial"], "n_respostas": resp["n_respostas"],
             "n_julgamentos": conc["juiz1"][1], "respostas_por_bloco": dict(sorted(por_bloco.items())),
             "blocos_sem_resposta": sorted(set(q["bloco"] for q in mapa.values()) - set(por_bloco)),
             "por_comparacao": {}}
    for par in ("K1", "K2", "K3", "CTRL_pythia_x_oficial", "CTRL_identico"):
        c = cont[par]
        if par == "CTRL_identico":
            saida["por_comparacao"][par] = {"empate": c["empate"], "nao_empate": c["nao_empate"]}
            continue
        n = c["alvo"] + c["outro"]
        saida["por_comparacao"][par] = {"alvo": ALVO[par], "vitorias_alvo": c["alvo"], "derrotas_alvo": c["outro"],
                                         "empates": c["empate"],
                                         "pref_sem_empates": round(c["alvo"] / n, 3) if n else None,
                                         "wilson95": wilson(c["alvo"], n)}
    saida["concordancia_com_juizes"] = {j: {"iguais": v[0], "n": v[1], "fracao": round(v[0] / v[1], 3)}
                                        for j, v in conc.items()}
    SAIDA.write_text(json.dumps(saida, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps(saida, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
