import json
B="<RAIZ_LINUX>/experimentos/_laco/rodada3/"
calc=json.load(open(B+"_analise_n0_e_juizes/saida.json"))
out={"meta":{"rodada":3,"grupo":"n0-e-juizes","analista":"W2 r3 (modo noturno)","data":"2026-12-07T03:40-03:00",
 "script":"_laco/rodada3/_analise_n0_e_juizes/analisar.py (CPU, so JSONs existentes; bootstrap por prompt 5000)",
 "alerta_juizes":"notas_juizes.json tem juiz1 completo (236/236) e juiz2 com só 3 itens válidos + placeholder (não terminou). Concordância do lote r3 não calculável (3/3 nos itens comuns); todas as conclusões do lote r3 são de UM juiz. Concordância de referência na R2: 0,862."},
 "itens":{
 "r3_B-grade-ids-verdadeiros":{"veredito":"nao_promove (diagnóstico misto: 1a falsificada, 1b/1c confirmadas, 2 falsificada, 3a confirmada, 3b falsificada no sentido oposto)",
   "numeros":{"R_T1":{"m":[1.207,[0.919,1.550]],"l":[1.084,[0.776,1.459]],"xl":[1.234,[0.906,1.698]]},
     "R_T1_sobre_R_humano_pareado_reconf":calc["B_reconf_vies_pos4_T1_vs_humano"],
     "R_vot_m_sobre_R_T1_m":[2.171,[1.577,3.066]],"R_vot_agregado_m":[2.62,[2.11,3.26]],"R_humano_prompts16":[1.02,[0.75,1.39]],
     "D_surpresa_pos234_menos_pos1_m":[-0.034,[-0.444,0.364]],"embaralhado_D_controle":[-4.97,[-5.44,-4.48]],
     "inclinacao_deficit_m":[-0.602,[-0.695,-0.516]],"inclinacao_xl_sobre_m":[1.222,[1.089,1.379]],
     "deficit_pos1_m_xl":[-0.96,-0.29],"deficit_pos4_m_xl":[-2.82,-2.57],"fracao_piso_rb_m_pos1a4":[0.27,0.37,0.44,0.51]}},
 "r3_C-previsibilidade-copia":{"veredito":"falsificada","numeros":{"principal_reconf":calc["C_reconf_rho_parcial_passo16"],"rho_sem_rep4_n35":-0.154,"nulo_p95":0.214}},
 "r3_G-T1-exato-referencia":{"veredito":"promove (parte juiz; 1 juiz) / secundária lacuna 1 inconclusiva",
   "numeros":{k:calc["W2_lote_r3"][k] for k in ("G-P1puro-XLT1","G-P1puro-Pp09","G-nulo-XLs0s1")},"holm":calc["W2_holm_G_juiz1"],
   "lacuna1":{"R_P_pythia":[0.834,[0.669,0.999]],"R_calm_T1":{"m":0.175,"l":0.268,"xl":0.340},"razao_embaralhado":{"m":[0.738,[0.654,0.838]],"l":[0.847,[0.745,0.969]],"xl":[1.010,[0.928,1.103]]}}},
 "r3_D-juizes-confundidores":{"veredito":"nao_promove (pen_0.5 não vai a N2; ramo D segue congelado) — mas XL>M vira cardinal e o juiz segue Δrep4 mesmo no nulo",
   "numeros":{"N0_R2_reconf":calc["D_N0_reconf_R2"],"N0_pen05_ajustada":[0.684,[0.543,0.830]],"N0_XLM_ajustada":[0.845,[0.759,0.925]],
     "N0_acuracia_confundidores_coer_ge2":[0.763,[0.704,0.814]],
     "lote_r3":{k:calc["W2_lote_r3"][k] for k in ("CTRL-nulo-MG-MD","D-filtro-oficial","XL-MG","CTRL-humano-loop","CTRL-identico")}}}},
 "calculos_completos":calc}
json.dump(out,open(B+"analise_n0_e_juizes.json","w"),ensure_ascii=False,indent=1)
print("ok")
