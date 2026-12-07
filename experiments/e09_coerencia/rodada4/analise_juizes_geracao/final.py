import json
A="<RAIZ_LINUX>/experimentos/_laco/rodada4/_analise_juizes_geracao"
R=json.load(open(A+"/reconf_out.json")); AN=json.load(open(A+"/analisar_out.json")); DD=json.load(open(A+"/dedup_out.json"))["resultado"]
VC=json.load(open("<RAIZ_LINUX>/experimentos/_laco/rodada4/r4_D-pares-e-voto/resultado_voto_canonico.json"))["resumo"]
DG=json.load(open("<RAIZ_LINUX>/experimentos/_laco/rodada4/r4_G-deriva-geracao/resultado_gpt2.json"))["analise"]["principal_sem_rep"]
DP=json.load(open("<RAIZ_LINUX>/experimentos/_laco/fila3050/saidas/r4_G-deriva-geracao.json"))["analise"]["principal_sem_rep"]
out={"descricao":"Análise do grupo juizes-geracao, rodada 4 (analista; modo noturno). Critérios e guardas aplicados como registrados nos PLANO.md.",
 "data":"2026-12-07",
 "fontes":{"notas":"rodada4/julgamento/notas_juizes.json (2 juízes x 257)","gabarito":"rodada4/julgamento/_chave/gabarito.json",
  "juiz1_R3":"rodada3/julgamento/notas_juizes.json[0]","deriva_gpt2":"rodada4/r4_G-deriva-geracao/resultado_gpt2.json",
  "deriva_pythia":"fila3050/saidas/r4_G-deriva-geracao.json","voto":"rodada4/r4_D-pares-e-voto/resultado_voto_canonico.json",
  "scripts":{"registrados":["r4_G-juiz2-normalizado/analisar.py -> _analise_juizes_geracao/analisar_out.json","r4_D-pares-e-voto/pares_n0.py -> pares_out.json","dedup.py (cópia) -> dedup_out.json"],
             "reconferencia_independente":"_analise_juizes_geracao/reconf.py -> reconf_out.json"}},
 "desvios_protocolo":["Juízes devolveram um único campo 'coerencia' por item, não coerencia_A/coerencia_B: notas por lado não calculáveis.",
   "Conjunto julgado = 257 itens (teto 260): CRU:G-nulo-XLs0s1, CRU:CTRL-nulo-MG-MD e CRU:D-filtro-oficial ficaram fora; juiz1-R3 x R4 usa 125 itens crus, não 236.",
   "Os 2 juízes são subagentes do mesmo modelo (não independentes como humanos); concordância é limite superior da confiabilidade."],
 "itens":{}}
G=R["G-juiz2-normalizado"]
out["itens"]["r4_G-juiz2-normalizado"]={"veredito":"promove (G-T1 para slides; normalização sem efeito; dedup vira só triagem com ressalva)",
 "a_concordancia":{"R4_experimentais":G["conc_R4_experimentais"],"R4_sem_XLT1":G["conc_R4_sem_XLT1"],"R4_so_XLT1":G["conc_R4_so_XLT1"],
   "juiz1R3_x_R4j0":G["conc_juiz1R3_x_juizR4_0_cru"],"juiz1R3_x_R4j1":G["conc_juiz1R3_x_juizR4_1_cru"],
   "juiz1R3_x_R4j0_sem_XLT1":G["conc_juiz1R3_x_juizR4_0_cru_sem_XLT1"],"juiz1R3_x_R4j1_sem_XLT1":G["conc_juiz1R3_x_juizR4_1_cru_sem_XLT1"],
   "por_conjunto":AN["a_concordancia_R4"]["por_conjunto"]},
 "b_preferencia":{"pythiaT1_sobre_XLT1":G["pref_pythiaT1_sobre_XLT1"],"dif_norm_menos_cru":AN["b_normalizacao"]["dif_norm_menos_cru_empate_0.5"],
   "XL_sobre_MG_cru":G["pref_XL_sobre_MG_cru"],"pythiaT1_sobre_p09":G["pref_pythiaT1_sobre_p09"],"previsao":AN["b_normalizacao"]["previsao"]},
 "c_dedup":{k:DD[k] for k in ("principal_todos_sem_identicos","so_experimentais","abs_delta_rep4_le_0.05","por_rodada","veredito_previsao")},
 "controles":G["controles"],"coerencia_unica_media_por_conjunto":G["coerencia_unica_media_por_conjunto"],
 "criterio":{"concordancia_ge_0.80":True,"wilson_inf_gt_0.5_nos_2":True,"pref_norm_ge_0.85":True,"dedup_supera_bruta_IC_exclui_0":True,
   "previsoes":{"a_conc_ge_0.80":"sim (0,866) mas 0,718 sem os 121 itens triviais XLT1","b":"sim (1,00; Wilson inf 0,939 nos 2)","c_dedup_ge_0.75":"não (0,740)","c_bruta_le_0.60":"sim (0,576)","c_combinada_ge_0.80":"não (0,50)"}}}
D=R["D-pares-e-voto"]
out["itens"]["r4_D-pares-e-voto"]={"veredito":"nao_promove (nulas confirmadas; D segue congelado; pen_0.5 fecha)",
 "a_pares_rep_igual":D,"b_voto_canonico":VC,
 "guarda_retokenizacao":"0 fusões em 100 posições x 2000 amostras (sem exemplos a conferir); conferi que a chave de bytes funde ' the cat' [279,8415] com [259,383,8415] -> chave correta, a ausência de fusão é real.",
 "criterio":{"b_reabre_D":False,"a_pen05_ge_0.60_IC_exclui_0.5":False,"a_previsao_pen05_lt_0.60":True,"a_previsao_XL_gt_MG":True,"baixo_poder":"pen 10 pares/6 prompts/9 não-empates; XL-MG 8 pares/6 prompts/11 não-empates"}}
out["itens"]["r4_G-deriva-geracao"]={"veredito":"promove como diagnóstico ('não é acúmulo de erro'); acumulação falsificada; D congelado",
 "reconferencia":R["G-deriva-geracao"],
 "registrado_principal":{"gpt2":{k:DG[k] for k in DG},"pythia410m":{k:DP[k] for k in DP}},
 "criterio":{"acumulacao_nos_2":False,"local_estrito":{"gpt2":"razão ini/fin 1,21 [1,02;1,43], inclinação -0,026 [-0,073;+0,017] -> local","pythia410m":"razão 1,30 [1,13;1,51], inclinação -0,057 [-0,103;-0,012] -> IC não contém 0, mas negativo (lacuna encolhe); 'local' pela razão e ≤+0,02"},
   "XL_vs_humano":{"gpt2":"razão 1,06 [0,91;1,22], incl -0,011 [-0,055;+0,035]","pythia410m":"razão 1,16 [1,00;1,35], incl -0,048 [-0,095;+0,001]"},
   "guardas":"rep4 por bloco: XL 0,5%, Pythia 4,2%, humano 1,2% (G-T1); 64 tokens dos dois lados; 2 pontuadores concordam na direção. LONGO: 44-51% dos blocos do CALM excluídos por rep4 -> só descritivo."}}
json.dump(out,open("<RAIZ_LINUX>/experimentos/_laco/rodada4/analise_juizes_geracao.json","w"),ensure_ascii=False,indent=1)
print("ok")
