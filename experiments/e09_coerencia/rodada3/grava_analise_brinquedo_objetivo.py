import json, sys
from pathlib import Path
R = Path("<RAIZ_LINUX>/experimentos/_laco/rodada3")
S = Path("<RAIZ_LINUX>/experimentos/_laco/fila3050/saidas")
sys.path.insert(0, "<RAIZ_LINUX>/experimentos/CALM_T6/src")
from calm_t6.registro import metadados, salvar_json
obj = json.load(open(R / "reconf_objetivo.json")); rec = json.load(open(R / "reconf_receita.json"))
def curto(d):
    return {b: {"moldes_braco": v["frac_moldes"]["braco"], "dif_moldes": v["frac_moldes"]["dif"], "ic95_ctx": v["frac_moldes"]["ic95_ctx"],
                "dif_por_semente": v["frac_moldes"]["dif_por_semente"], "tv_conjunta_dif": v["tv_conjunta"]["dif"],
                "tv_conjunta_ic95": v["tv_conjunta"]["ic95_ctx"], "nll_gerador_dif": v["nll_gerador"]["dif"],
                "acc_tok_dif": v["acc_tok"]["dif"], "tv_marginal_dif": v["tv_marginal"]["dif"], "piora_rel_es_val": v["piora_rel_es"],
                "razao_distintos": v["razao_distintos"], "ic95_razao_distintos": v["ic95_ctx_razao_distintos"],
                "p_boot_dif_ge_0_2": v["p_boot_dif_ge_0_2"]} for b, v in d.items() if not b.startswith("_")}
out = {
 "fontes": [str(S / "r3_F-objetivo-conjunta.json"), str(S / "r3_F-receita-posto-brinquedo.json"),
            str(R / "F-objetivo-conjunta/parte0.json"), str(R / "F-objetivo-conjunta/parte1.json"),
            str(R / "reconf_objetivo.json"), str(R / "reconf_receita.json")],
 "metodo_reconferencia": "rodada3/reconf_brinquedo_objetivo.py: dif pareada braco-controle por contexto (media das 3 sementes), bootstrap de 64 contextos (10000, semente 12345); reproduz agregar.py ate a 3a casa.",
 "controle_es_moldes": 0.2137, "controle_por_semente": obj["_controle_moldes_por_semente"], "gerador_moldes": 0.6634,
 "gerador_distintos": 625.1, "controle_distintos": 1462.8,
 "objetivo": {
   "bracos": curto(obj),
   "parte0": {"spearman_menosES_acc_tok": 0.736, "ic95": [0.709, 0.762], "previsao_ge_0_4": True,
              "concordancia_sinal_acc_bloco_amostra": 0.604, "ic95_conc": [0.558, 0.648], "previsao_le_55pc": False},
   "parte1": {"es_b1_sep_m8_d16": 0.102, "razao_max_sobre_es_b1": 1.96, "previsao_es_b1_lt_0_5": True,
              "previsao_vs_ge_5x": False, "algum_escore_ge_3x": False},
   "previsao_algum_braco_ge_0_2": False, "cai_parte1_e_parte2": False,
   "condicao_N3a": {b: False for b in ["es_b0.5", "es_b0.25", "es_vs", "es_lse", "ar"]},
   "veredito": "nao_promove",
 },
 "receita": {
   "bracos": curto(rec),
   "nula_principal_nenhum_abc_ge_0_10": False, "alternativa_algum_abc_ge_0_20": True,
   "posto_ruido8_previsao": False,
   "curva_posto_moldes": {"ruido4": 0.375, "ruido8": 0.324, "ruido16": 0.257, "ruido32_controle": 0.214},
   "veredito": "promove (diagnostico, com ressalva): subtreino e a maior causa; posto falsificado (direcao inversa)",
 },
 "decisao_N3a": {
   "entra_na_rodada4": False,
   "motivo": "nenhum braco atinge +0,2 com guardas; maior ganho de objetivo (es_b0.25 +0,194) falha distintos>=80% e e menor que o de so treinar 8x mais (passos16k +0,285): os ganhos a 2000 passos estao confundidos com velocidade de convergencia, e a cabeca oficial do CALM foi treinada ate o fim.",
   "proximo_passo": "N1-brinquedo na 3050 (~25-30 min): es, es_b0.25, ar, ruido4 a 16000 passos, 3 sementes, mesmo AE/contextos. Gatilho do N3-a: braco - es_16k >= +0,10 moldes, IC exclui 0, TV conjunta menor, ES<=10%.",
   "previsao_honesta": "ganho de es_b0.25 sobre es a 16k encolhe para +0,03 a +0,10 (P(>=+0,10) ~35%, P(>=+0,2) ~10%); ar abaixo de es_b0.25. Se N3-a vier, a forma mais barata e plausivel e ES com beta pequeno (escore ainda proprio para beta em (0,2), muda so a perda), nao cabeca AR.",
 },
}
salvar_json(R / "analise_brinquedo_objetivo.json", {"meta": metadados("r3 analise grupo brinquedo-objetivo"), **out})
print("ok")
