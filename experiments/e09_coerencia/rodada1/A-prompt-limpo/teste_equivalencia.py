"""Verifica que g3_comum.gerar_lote + fazer_passo_oficial reproduz o generate() oficial com a temperatura
do calm_t6 (mesma semente => mesmos tokens). Uso: python teste_equivalencia.py [N] [novos_tokens]"""
import sys, types, json
import torch
from transformers import set_seed
import g3_comum as G
from calm_t6.temperatura import temperatura_em_lote
from calm_t6.upstream import carregar_calm, carregar_tokenizer

N = int(sys.argv[1]) if len(sys.argv) > 1 else 200
T = int(sys.argv[2]) if len(sys.argv) > 2 else 16
dev = G.dispositivo()
tok = carregar_tokenizer("m"); mod = carregar_calm("m", device=dev)
ids = G.ids_cortados(tok, G.prompts_e8()[0][1])
res = {}
for s in (0, 1):
    def amostragem(self, h, temperature=None, num_samples=None):
        return temperatura_em_lote(self, h, 2, N, 1250, 256)[0]
    mod.temperature_sampling = types.MethodType(amostragem, mod)
    set_seed(s)
    x = torch.tensor([ids] * 2, device=dev)
    ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if dev == "cuda" else torch.autocast("cpu", enabled=False)
    with torch.no_grad(), ctx:
        of = mod.generate(x, max_length=len(ids) + T, temperature=0.5)[:, len(ids):].tolist()
    set_seed(s)
    meu, _, _ = G.gerar_lote(mod, ids, 2, T, G.fazer_passo_oficial(mod, 2, N), dev)
    res[s] = {"oficial": of, "g3": meu, "iguais": of == meu}
    print(s, of == meu, of[0][:8], meu[0][:8])
json.dump(res, open(sys.argv[3] if len(sys.argv) > 3 else "/dev/null", "w"))
