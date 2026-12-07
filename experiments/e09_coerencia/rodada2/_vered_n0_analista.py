import json,datetime
R2="<RAIZ_LINUX>/experimentos/_laco/rodada2"
bruta=json.load(open(R2+"/_reanalise_n0_bruta.json"))
itens=[
{"id":"B-ruido-z-mi","veredito":"inconclusivo","importante":True,
 "achado":"Spark N=227 (vale; Linux N=100 concorda): razão de excesso de MI do ruído isotrópico em σ*=4,82 = 0,0055 [0,0040; 0,0072] (IC pos.; doc 0,0038–0,0074) e a 3,4σ = 0,099 [0,084; 0,114], contra cabeça 0,317 [0,253; 0,387]. Diferença pareada ruído−cabeça: σ* −0,312 [−0,381; −0,248]; 3,4σ −0,218 [−0,290; −0,153]. Pelo critério registrado ('razão em σ* bem abaixo de 0,2' → inconclusivo) a leitura é INCONCLUSIVO: nem H_d (previa 0,20–0,45 com IC contendo 0,314) nem H_c (≥0,6) se confirmam. O que se pode afirmar: z verdadeiro + ruído isotrópico NÃO reproduz 0,31 — destrói 3× (a mesma distância) a 60× (mesma acurácia) mais dependência que a cabeça; os erros da cabeça preservam estrutura intra-bloco (anisotrópicos, em direção a outros blocos plausíveis).",
 "efeito_coerencia_juiz":"Não se aplica (N0, sem gerações novas).",
 "guardas":"Todas passam: razão a 0σ = 1,000 (≥0,9); acc_tok em σ* = 0,105 (faixa 0,096–0,118); excesso de MI de R > 0 (1,82 [1,69; 1,95]); mesmo N entre D e R. 'monotonica_N500: False' é só porque 0 e 0,5σ empatam em 1,000 (não-estrita), não é violação.",
 "ressalvas":"O ESTADO_LACO resume como 'falsifica dispersão → é a cabeça'; isso vai além do critério: o resultado falsifica só a dispersão ISOTRÓPICA como explicação quantitativa; H_c (≥0,6) também falhou. Ruído anisotrópico (forma da nuvem real da cabeça) não foi testado e poderia dar 0,31. σ* iguala acc contra o bloco-fonte, enquanto 0,107 da cabeça é contra o bloco verdadeiro (inclui incerteza condicional) → σ* superestima o ruído; o teste de 3,4σ (mesma distância) não tem esse viés e dá a mesma conclusão. Referência condiciona só no token anterior.",
},
{"id":"C-excesso-loop","veredito":"promove","importante":False,
 "achado":"n=91 loops (442 gerações únicas, 0 sem controle, 20 prompts): d = 0,921 [0,528; 1,304] (bootstrap por loop), [0,413; 1,445] por cluster de prompt; mediana 0,578 [0,418; 1,099]; média aparada 10% 0,893 [0,513; 1,294]; 69% d>0. Critério (d ≥0,4, IC exclui 0, n≥30) cumprido → promove como 'alarme de loop'. MAS o placebo em e−2 também passa o critério registrado: 0,622 [0,148; 1,117] (cluster [0,151; 1,091]) → pela regra registrada, registrar que o sinal antecede a entrada (alarme precoce/trajetória, não pico na entrada). Diferença pareada entrada−placebo 0,367 [−0,106; 0,829]: não se demonstra pico na entrada.",
 "efeito_coerencia_juiz":"Não se aplica (N0); o sinal ainda não foi usado como guarda em geração julgada.",
 "guardas":"Definição de loop igual à r1 (lacos.py sem mudança) ✓; sem E03/E05 ✓; n=91 ≥30 ✓; placebo e−2 passa o critério (ver ressalva); DiD (entrada≥2) 0,633 [0,197; 1,054] por loop, mas IC por cluster de prompt [−0,006; 1,189] toca 0.",
 "ressalvas":"O placebo é puxado por caudas (mediana 0,03 [−0,10; 0,35]; aparada 0,41 [−0,04; 0,92]), enquanto o principal é robusto (mediana e aparada excluem 0) — há indício de um extra na entrada, mas o teste pareado não o demonstra. Possível mecanicidade: no passo de entrada o bloco já copia texto do contexto, e a concentração alta pode ser consequência da cópia, não causa. 49/91 loops vêm do r1_E-contexto-longo (heterogeneidade por fonte; A-prompt-limpo d=0,13 com IC contendo 0).",
},
{"id":"F-brinquedo-ES-vs-CE","veredito":"falsificada","importante":True,
 "achado":"ES puro reproduz o déficit: razão 0,448 [0,429; 0,468] (≤0,5 ✓; sementes 0,445/0,468/0,432). A previsão de que ES+λ·CE corrige é FALSIFICADA: λ=0,1 0,452 [0,441; 0,464], diferença pareada +0,004 [−0,018; +0,026]; λ=1 0,399 [0,379; 0,417], diferença −0,050 [−0,080; −0,022] (PIORA). Nenhum braço chega a ≥0,8 nem a +0,3. Pelo critério, o pedido de N3 'fine-tune ES+λ·CE' perde sustentação.",
 "efeito_coerencia_juiz":"Não se aplica (brinquedo sintético, sem texto).",
 "guardas":"Referência a 0 ruído 1,006 ✓; acc_tok λ=0,1 vs ES −1,4 p.p. ✓ (λ=1 −0,004 p.p. ✓); ES de validação: λ=0,1 piora 3,7% ✓, mas λ=1 piora 20% (viola a guarda de 10%; o código só checou o 'melhor' braço). λ=1 também colapsa a diversidade (≈75 blocos distintos em 2000 vs ≈1455 no ES puro; TV marginal 0,79 vs 0,38).",
 "ressalvas":"Passos reduzidos (cabeça 2000 em vez de 4000; adendo registrado antes) — o ES estabiliza aos ~500 passos, então subtreino não parece explicar. O próprio ES puro também erra as marginais (TV 0,38; só 22% dos blocos decodificados são moldes), logo 'ensina marginais e não a conjunta' é só parcialmente verdade. CE por token permanece 7,6–10,2 nats (> log 64 = 4,16): CE de um bloco amostrado de alvo multimodal empurra para a média/colapso, o que explica a piora — sugere testar outra forma (CE contra a mistura, temperatura do decoder, ruído ε da cabeça) e não 'ES+λ·CE' ingênuo. Brinquedo (latente 16, V=64) longe do CALM; resultado negativo não exclui efeito em escala.",
},
{"id":"B-posicao-the-escala","veredito":"falsificada","importante":True,
 "achado":"O viés de ' the' na 4ª posição NÃO cai com a escala: R (P(pos4)/média pos1–3) M 2,36, L 2,71, XL 2,66; R_XL/R_M = 1,13 com IC [0,68; 1,61] por bootstrap pareado por prompt (5 prompts; [0,77; 1,69] pareado por texto; o original, independente por escala, [0,75; 1,67]). A previsão R_XL ≤0,6·R_M fica fora do IC → falsificada. P(the|pos4) XL = 0,237 [0,16; 0,32] (previsto ≤0,15 ✗). Humano na mesma grade: max/min 1,15 [1,06; 1,36] (≤1,3 ✓ pontual), mas P ≈0,06 (fora da faixa 0,07–0,11 prevista; previsão de calibração). Decisão registrada: 'não cai' → abre hipótese de viés de treino na grade.",
 "efeito_coerencia_juiz":"Não se aplica (N0, reanálise das gerações do E8).",
 "guardas":"≥300 blocos por escala ✓ (622/635/633; humano 4608); mesma retokenização ✓; validação da retokenização (r1_B-thethe): ids verdadeiros R=3,00 vs retokenizados 2,65, P(pos4) 0,285 vs 0,270 ✓; subconjunto alinhado a 64 tokens no M dá R=3,59 (viés não é artefato da grade).",
 "ressalvas":"Achado exploratório (não registrado) que muda a leitura da decisão: com T=1 o viés some nas três escalas (R M 1,03, L 1,24, XL 0,92, ICs contendo 1) e só aparece com votação T<1/N≥2000 (R_vot/R_T1 ≈2,5–3,1, IC exclui 1). Logo o viés vem da regra de votação (modo do bloco), não da distribuição do modelo nem de 'treino na grade' — o A-fase-grade deve considerar isso. Só 5 prompts → IC por prompt frágil. 'the the' cai ~5× M→XL e este viés não: são fenômenos distintos.",
},
]
out={"meta":{"rodada":2,"fase":"julgamento/analista grupo n0","data":datetime.datetime.now().isoformat(timespec="seconds"),
 "script_reanalise":R2+"/reanalise_n0_analista.py","saida_bruta":R2+"/_reanalise_n0_bruta.json",
 "bootstrap":"10.000 reamostras; B-ruido por posição e por documento (razão de somas); C por loop, por cluster de prompt, mediana e média aparada; F por contexto (mesmos contextos nas 3 sementes); B-posição pareado por prompt e por texto entre escalas",
 "nota":"Todos os números do resumo original reproduzidos; IC recalculados independentemente."},
 "itens":itens,"reanalise":bruta}
json.dump(out,open(R2+"/analise_n0.json","w"),ensure_ascii=False,indent=1)
json.dump(itens,open("/tmp/itens_n0.json","w"),ensure_ascii=False)
print("ok")
