"""N0 (CPU): tendência de Δ_k com o treino das sondas lineares (v4: N=700; v5: N=3500), a partir das curvas de
validação gravadas em dec_sonda_{calm,pythia}_v{4,5}.json e dos bits de teste de dec_aval_v{4,5}.json.

Problema de identificação: v4 e v5 usam cosseno com N diferente, então os pontos intermediários de cada curva NÃO
estão na mesma curva (lr ainda alto no meio da v5). Só os pontos FINAIS (lr recozido até 1e-4) são comparáveis entre
si ("loss vs. compute-optimal annealed N"). Temos 2 pontos recozidos por (braço, k) e o modelo a + b·N^(−c) tem 3
parâmetros: c NÃO é identificável. Por isso:
  (1) principal: para c numa grade [0,2; 1,0], resolve a, b exatamente pelos 2 pontos e propaga até N = 17500 e N→∞;
      a faixa sobre c é a incerteza (dominante; o ruído de validação, ~32 mil blocos, é ≪ 0,01 bit);
  (2) secundária (descritiva): ajuste livre a + b·passos^(−c) na parte final da curva da v5 (passos ≥ 1050), que é
      enviesado pelo cosseno (o recozimento produz queda extra no fim) — reportado só para mostrar o quão mal
      determinado c fica;
  (3) transferência para o teste (inédito 2026): bits_teste_∞ = bits_teste_3500 − r·(val_3500 − val_∞), com
      r = queda_teste(v4→v5) / queda_val(v4→v5) observada por (braço, k).
A Pythia k=1 fica na identidade (melhor ponto = passo 0 nas duas versões): não muda com N.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit

D = Path(sys.argv[1])           # .../_spark/calm-fila
SAIDA = Path(sys.argv[2])       # .../decisivo/analise_tendencia_v4_v5.json
K = 4
CS = [0.2, 0.3, 0.5, 0.75, 1.0]
N4, N5, NX = 700, 3500, 17500


def carregar(b, v):
    return json.loads((D / f"dec_sonda_{b}_{v}.json").read_text())


def val_final(d, aval_conv=None):
    """bits de validação no passo N (recozido). Se o JSON local for anterior ao fim (caso do calm v5 trazido antes
    do último item), reconstrói pelo ponto de 70% e a guarda de convergência gravada no dec_aval."""
    N = d["N"]
    for v in d["validacao"]:
        if v["passo"] == N:
            return v["bits_por_posicao"], "validacao[passo=N]"
    v70 = next(v for v in d["validacao"] if v["passo"] == aval_conv["passo_70pct"])
    q = aval_conv["queda_bits_ultimos_30pct_por_k"]
    return [v70["bits_por_posicao"][k] - q[k] for k in range(K)], "reconstruido: val(70%) − queda (dec_aval_v5.decisao.guarda_convergencia)"


def melhor(d, vf):
    """o que a avaliação usa: melhor ponto de validação por k (Pythia k=1 = passo 0)."""
    vals = [v["bits_por_posicao"] for v in d["validacao"]] + [vf]
    return [min(x[k] for x in vals) for k in range(K)]


def potencia(n, a, b, c):
    return a + b * np.power(n, -c)


def main():
    a4 = json.loads((D / "dec_aval_v4.json").read_text())
    a5 = json.loads((D / "dec_aval_v5.json").read_text())
    conv5 = a5["decisao"]["guarda_convergencia"]
    out = {"descricao": __doc__, "fontes": {}, "por_braco": {}, "delta": {}}
    val = {}
    for b in ("calm", "pythia"):
        d4, d5 = carregar(b, "v4"), carregar(b, "v5")
        f4, o4 = val_final(d4)
        f5, o5 = val_final(d5, conv5[b])
        val[b] = {"v4": melhor(d4, f4), "v5": melhor(d5, f5), "curva_v5": [(v["passo"], v["bits_por_posicao"]) for v in d5["validacao"]] + ([(N5, f5)] if "reconstruido" in o5 else [])}
        out["fontes"][b] = {"v4_final": o4, "v5_final": o5}
    teste = {}
    for v, a in (("v4", a4), ("v5", a5)):
        m = a["por_conjunto"]["ineditos_2026"]["modelos"]
        teste[v] = {"calm": m["calm_sonda"]["bits_por_token_k"], "pythia": m["pythia_sonda"]["bits_por_token_k"]}
    for b in ("calm", "pythia"):
        r = {"val_v4_N700": val[b]["v4"], "val_v5_N3500": val[b]["v5"],
             "teste_v4": teste["v4"][b], "teste_v5": teste["v5"][b], "por_k": []}
        for k in range(K):
            L4, L5 = val[b]["v4"][k], val[b]["v5"][k]
            t4, t5 = teste["v4"][b][k], teste["v5"][b][k]
            qv, qt = L4 - L5, t4 - t5
            rr = qt / qv if qv > 1e-6 else None
            e = {"k": k + 1, "queda_val_700_3500": qv, "queda_teste_700_3500": qt, "r_teste_sobre_val": rr, "por_c": {}}
            for c in CS:
                if qv <= 1e-6:            # sem treino (Pythia k=1 na identidade)
                    aa, bb = L5, 0.0
                else:
                    bb = qv / (N4 ** -c - N5 ** -c)
                    aa = L5 - bb * N5 ** -c
                vx = aa + bb * NX ** -c
                e["por_c"][str(c)] = {"val_inf": aa, "val_17500": vx,
                                      "teste_inf": t5 - (rr or 0) * (L5 - aa), "teste_17500": t5 - (rr or 0) * (L5 - vx)}
            # (2) ajuste livre na curva da v5 (enviesado pelo cosseno), passos >= 1050
            pts = [(p, x[k]) for p, x in val[b]["curva_v5"] if p >= 1050]
            try:
                n = np.array([p for p, _ in pts], float)
                y = np.array([x for _, x in pts], float)
                pr, cov = curve_fit(potencia, n, y, p0=(y[-1] - 0.3, 50.0, 0.5), bounds=([0, 0, 0.01], [30, 1e7, 3]), maxfev=20000)
                e["ajuste_livre_curva_v5"] = {"a": pr[0], "b": pr[1], "c": pr[2], "dp": np.sqrt(np.diag(cov)).tolist(),
                                              "n_pontos": len(pts), "aviso": "cosseno: não é a curva recozida; c mal determinado"}
            except Exception as ex:  # noqa: BLE001
                e["ajuste_livre_curva_v5"] = {"erro": repr(ex)}
            r["por_k"].append(e)
        out["por_braco"][b] = r
    # Δ por c (teste e validação), faixa sobre c
    dl = {"teste_v4": [teste["v4"]["calm"][k] - teste["v4"]["pythia"][k] for k in range(K)],
          "teste_v5": [teste["v5"]["calm"][k] - teste["v5"]["pythia"][k] for k in range(K)],
          "teste_v4_ic95": a4["decisao"]["delta_k_ic95"], "teste_v5_ic95": a5["decisao"]["delta_k_ic95"],
          "val_v4": [val["calm"]["v4"][k] - val["pythia"]["v4"][k] for k in range(K)],
          "val_v5": [val["calm"]["v5"][k] - val["pythia"]["v5"][k] for k in range(K)], "por_c": {}}
    dl["variacao_teste_v4_para_v5"] = [dl["teste_v5"][k] - dl["teste_v4"][k] for k in range(K)]
    dl["variacao_val_v4_para_v5"] = [dl["val_v5"][k] - dl["val_v4"][k] for k in range(K)]
    for c in CS:
        g = lambda b, k, f: out["por_braco"][b]["por_k"][k]["por_c"][str(c)][f]  # noqa: E731
        dl["por_c"][str(c)] = {f: [g("calm", k, f) - g("pythia", k, f) for k in range(K)]
                               for f in ("teste_17500", "teste_inf", "val_17500", "val_inf")}
    for f in ("teste_17500", "teste_inf", "val_inf"):
        arr = np.array([dl["por_c"][str(c)][f] for c in CS])
        dl[f"faixa_{f}"] = {"min": arr.min(0).tolist(), "max": arr.max(0).tolist()}
    # veredito do Adendo 5 sob as extrapolações (só valor pontual)
    def ver(d):
        if all(x <= 0.3 for x in d):
            return "A"
        return "B" if sum(x >= 1.0 for x in d) >= 2 else "intermediario"
    dl["veredito_por_c"] = {f: {str(c): ver(dl["por_c"][str(c)][f]) for c in CS} for f in ("teste_17500", "teste_inf")}
    out["delta"] = dl
    out["leitura"] = None
    SAIDA.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float))
    # resumo
    pr = lambda x: "[" + ", ".join(f"{v:+.2f}" for v in x) + "]"  # noqa: E731
    print("val v4", pr(dl["val_v4"]), "val v5", pr(dl["val_v5"]))
    print("teste v4", pr(dl["teste_v4"]), "teste v5", pr(dl["teste_v5"]), "variação", pr(dl["variacao_teste_v4_para_v5"]))
    for b in ("calm", "pythia"):
        for e in out["por_braco"][b]["por_k"]:
            print(b, e["k"], "qv %.3f qt %.3f r %s" % (e["queda_val_700_3500"], e["queda_teste_700_3500"], e["r_teste_sobre_val"]),
                  {c: round(e["por_c"][c]["val_inf"], 2) for c in e["por_c"]}, "livre", {x: (round(e["ajuste_livre_curva_v5"][x], 3) if x in e["ajuste_livre_curva_v5"] and not isinstance(e["ajuste_livre_curva_v5"][x], (str, list)) else None) for x in ("a", "c")})
    for c in CS:
        print("c", c, "Δ teste 17500", pr(dl["por_c"][str(c)]["teste_17500"]), "Δ teste ∞", pr(dl["por_c"][str(c)]["teste_inf"]), "Δ val ∞", pr(dl["por_c"][str(c)]["val_inf"]))
    print(dl["veredito_por_c"])


if __name__ == "__main__":
    main()
