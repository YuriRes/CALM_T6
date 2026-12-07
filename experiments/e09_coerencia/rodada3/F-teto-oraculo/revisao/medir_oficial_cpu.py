# revisor r3: mede o custo da etapa "oficial em CPU" do rodar.py (carga do CALM-M + forward de 512 tokens + 3 posições x 64 amostras)
import time, torch, sys
torch.set_num_threads(8)
t0=time.time()
from calm_t6.upstream import carregar_calm
from calm_t6.brier import estados_ocultos
m=carregar_calm("m", device="cpu"); t1=time.time(); print("carga", round(t1-t0,1), flush=True)
cab=m.generative_head
with torch.no_grad():
  for r in range(3):
    t=time.time(); ids=torch.randint(1000,20000,(1,512)); h=estados_ocultos(m, ids)[0]
    for j in (10,50,100):
      ruido=torch.rand((1,64,cab.noise_size))-0.5; ne=cab.norm_noise(cab.noise_embd(ruido))
      hs=cab.norm_hidden(cab.hidden_embd(h[j-1][None])).unsqueeze(1).expand(-1,64,-1)
      for b in cab.mlp_blocks: ne=b(ne,hs)
      X=cab.final_layer(ne)
    print("doc", round(time.time()-t,2), flush=True)
