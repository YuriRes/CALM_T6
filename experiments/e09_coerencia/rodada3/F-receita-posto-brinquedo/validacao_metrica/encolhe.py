"""Validação adversarial (lente métrica): encolher as amostras do controle reproduz o ganho de moldes/TV do passos16k/ruido4?"""
import sys, json, numpy as np, torch
sys.path.insert(0, sys.argv[1]); import brinquedo_r3 as R; B = R.B
B.DEV = "cuda"
ger, H = R.base_comum(); ae = R.carregar_ae(sys.argv[2]); ref = R.montar_referencia(ger, 2000)
cod = ger.moldes @ (R.V ** np.arange(R.K))
def med(zfun, sem):
    g = torch.Generator(device=H.device).manual_seed(20_000 + sem); out = []
    for c in range(R.N_CTX):
        z = zfun(c, g); b = ae.logits(z).argmax(-1).cpu().numpy()
        code = b @ (R.V ** np.arange(R.K)); hit = np.isin(code, cod)
        # cobertura dos moldes: TV entre a frequência de cada molde (entre os acertos) e pesos[c]
        idx = np.array([np.where(cod == x)[0][0] for x in code[hit]]) if hit.any() else np.array([], int)
        f = np.bincount(idx, minlength=len(cod)) / max(1, hit.sum())
        out.append([hit.mean(), R.tv_conjunta(ger, c, b), float(-np.log(R.p_gerador(ger, c, b)).mean()),
                    len(np.unique(b, axis=0)), 0.5 * np.abs(f - ger.pesos[c]).sum(), float(np.exp(-(f[f>0]*np.log(f[f>0])).sum()))])
    return np.mean(out, 0)
res = {}
with torch.no_grad():
    fg = []
    for c in range(R.N_CTX):
        b = ref[c]["blocos_mi"]; code = b @ (R.V ** np.arange(R.K)); hit = np.isin(code, cod)
        idx = np.array([np.where(cod == x)[0][0] for x in code[hit]]); f = np.bincount(idx, minlength=len(cod)) / hit.sum()
        fg.append([0.5 * np.abs(f - ger.pesos[c]).sum(), float(np.exp(-(f[f>0]*np.log(f[f>0])).sum())), float(np.exp(-(ger.pesos[c][ger.pesos[c]>0]*np.log(ger.pesos[c][ger.pesos[c]>0])).sum()))])
    res["gerador_cobertura[tv_moldes,nef_moldes,nef_pesos]"] = np.mean(fg, 0).tolist()
for braco in ["es", "ruido4"]:
    cfg = R.cfg_braco(braco); cab, _, _ = R.treinar_cabeca(ae, ger, H, cfg, 0, lambda s: None)
    with torch.no_grad():
        for s in [1.0, 0.8, 0.6, 0.4]:
            m = med(lambda c, g: (lambda z: z.mean(0, keepdim=True) + s * (z - z.mean(0, keepdim=True)))(R.amostrar(cab, H, c, 2000, g)), 0)
            res[f"{braco}_encolhe_z_{s}"] = m.tolist()
        if braco == "es":
            for s in [0.6, 0.3]:
                def fz(c, g, s=s):
                    u = (torch.rand((2000, 1, cab.ruido), generator=g, device=H.device) - 0.5) * s
                    x = cab.norm_noise(cab.noise_embd(u)); y = cab.norm_hidden(cab.hidden_embd(H[[c]])).unsqueeze(0).expand(2000, -1, -1)
                    for bl in cab.blocos: x = bl(x, y)
                    return cab.final(x)[:, 0] if hasattr(cab, "final") else None
                try: res[f"es_encolhe_u_{s}"] = med(fz, 0).tolist()
                except Exception as e: res[f"es_encolhe_u_{s}"] = str(e)
print("colunas: moldes, tv_conj, nll, distintos, tv_cobertura_moldes, n_efetivo_moldes")
for k, v in res.items(): print(k, np.round(v, 3) if not isinstance(v, str) else v)
json.dump(res, open(sys.argv[3], "w"), indent=1, default=float)
