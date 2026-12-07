# Piloto do juiz de coerência (rodada 1, ramo G, nível N0)

**Pergunta.** Subagentes Claude, às cegas, distinguem coerência de forma confiável nas continuações do CALM?
**Hipótese/previsão.** Nos 10 controles fortes (humano × salada/XL/L, L × salada, 2 idênticos) o juiz acerta ≥ 9/10
(idênticos → empate); nos 3 de loop prefere o texto sem loop em ≥ 2/3; nos 3 XL × M (controle fraco) não há gabarito duro.
**Métrica principal.** Acurácia nos controles fortes; guarda: taxa de empate nos idênticos e viés de posição (A vs B).
**Desenho.** 16 pares em `pares.jsonl` (só par, prompt, A, B); gabarito em `_chave/chave.json` (não mostrar aos juízes).
Gerado por `gerar_pares.py` (semente 20261206; posição A/B e ordem sorteadas). Fontes: E8 M/L/XL e continuação humana
WikiText-103 emendada no ponto de corte do prompt efetivo. Normalização igual para todos; corte em 48 palavras.
**Limitação conhecida.** Textos do CALM com muitos tokens curtos ("U.S.") ficam com 30–36 palavras (64 tokens) contra 48
do humano: o comprimento pode ser pista. Os 3 textos humanos se repetem em mais de um par (só há 3 prompts WikiText).
**Custo.** Sem GPU.
