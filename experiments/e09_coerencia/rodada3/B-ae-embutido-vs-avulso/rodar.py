"""r3_B-ae-embutido-vs-avulso (N0): compara ae_model.* dos checkpoints M/L/XL com o CALM-Autoencoder avulso.

Uso: python rodar.py --modelos m l [--saida X.json] [--rapido]
Só CPU. Carrega um state_dict por vez (mmap). Se algum tensor diferir >1e-4, faz a reconstrução cruzada (2000 blocos).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import time
from pathlib import Path

import torch
from safetensors.torch import load_file

from calm_t6.registro import metadados, salvar_json
from calm_t6.upstream import caminho_checkpoint, revisao_checkpoint

LIMIAR = 1e-4


def sha(t: torch.Tensor) -> str:
    t = t.detach().contiguous().cpu()
    if t.dtype == torch.bfloat16:
        t = t.view(torch.int16)  # numpy não tem bf16; hash dos mesmos bytes
    return hashlib.sha256(t.numpy().tobytes()).hexdigest()[:16]


def carregar_bin(pasta: Path) -> dict:
    sd = torch.load(pasta / "pytorch_model.bin", map_location="cpu", mmap=True, weights_only=True)
    return {k[len("ae_model."):]: v for k, v in sd.items() if k.startswith("ae_model.")}


def comparar(a: dict, b: dict) -> dict:
    so_a, so_b = sorted(set(a) - set(b)), sorted(set(b) - set(a))
    por, pior = {}, 0.0
    for k in sorted(set(a) & set(b)):
        x, y = a[k].float(), b[k].float()
        if x.shape != y.shape:
            por[k] = {"forma_a": list(x.shape), "forma_b": list(y.shape)}; pior = float("inf"); continue
        d = (x - y).abs()
        m = float(d.max()) if d.numel() else 0.0
        por[k] = {"max_abs": m, "rel": float(d.norm() / (y.norm() + 1e-30)), "igual": bool(torch.equal(a[k], b[k])),
                  "dtype_a": str(a[k].dtype), "dtype_b": str(b[k].dtype)}
        pior = max(pior, m)
    return {"so_no_a": so_a, "so_no_b": so_b, "n_comuns": len(set(a) & set(b)), "max_abs_global": pior,
            "todos_iguais": all(v.get("igual", False) for v in por.values()) and not so_a and not so_b,
            "n_diferentes_exato": sum(1 for v in por.values() if not v.get("igual", False)),
            "n_acima_limiar": sum(1 for v in por.values() if v.get("max_abs", float("inf")) > LIMIAR),
            "por_tensor": por}


def reconstrucao_cruzada(sd_emb: dict, n_blocos: int) -> dict:
    """Só roda se houver diferença. Encoder X -> decoder Y, μ e μ+σε, mesmos blocos e ε."""
    from calm_t6.data import blocos_wikitext
    from calm_t6.upstream import carregar_autoencoder, carregar_tokenizer
    tok = carregar_tokenizer("m")
    ids = blocos_wikitext(tok, block_size=8192).reshape(-1, 4)
    g = torch.Generator().manual_seed(0)
    ids = ids[torch.randperm(ids.shape[0], generator=g)[:n_blocos]]
    ae_av = carregar_autoencoder("autoencoder", device="cpu")
    ae_em = carregar_autoencoder("autoencoder", device="cpu")
    faltando = ae_em.load_state_dict(sd_emb, strict=False)
    out = {"load_state_dict": {"missing": list(faltando.missing_keys), "unexpected": list(faltando.unexpected_keys)}}
    eps = torch.randn(n_blocos, ae_av.config.latent_size, generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        for ne, enc in (("avulso", ae_av), ("embutido", ae_em)):
            mu_lv = enc.encoder(input_ids=ids.reshape(1, -1))  # formato do upstream
            st = mu_lv if isinstance(mu_lv, torch.Tensor) else mu_lv[0]
            st = st.reshape(n_blocos, -1)
            lat = ae_av.config.latent_size
            mu, logv = (st[:, :lat], st[:, lat:]) if st.shape[-1] == 2 * lat else (st, None)
            z_r = mu + (torch.exp(0.5 * logv) * eps if logv is not None else 0)
            for nd, dec in (("avulso", ae_av), ("embutido", ae_em)):
                for nz, z in (("mu", mu), ("mu_mais_sigma_eps", z_r)):
                    pred = dec.decoder(latent_states=z.unsqueeze(0)).argmax(-1).reshape(n_blocos, 4)
                    out[f"enc_{ne}->dec_{nd}|{nz}"] = float((pred == ids).all(-1).float().mean())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelos", nargs="+", default=["m", "l"])
    ap.add_argument("--saida", default=str(Path(__file__).resolve().parent / "resultado_n0.json"))
    ap.add_argument("--rapido", action="store_true", help="só o controle de recarga no M")
    ap.add_argument("--n-blocos", type=int, default=2000)
    a = ap.parse_args()
    t0 = time.time()
    torch.set_grad_enabled(False)
    pasta_ae = caminho_checkpoint("autoencoder")
    avulso = load_file(str(pasta_ae / "model.safetensors"))
    # pesos amarrados: o safetensors avulso guarda só decoder.lm_head_weight (= encoder.embed_tokens.weight)
    amarrado = "encoder.embed_tokens.weight" not in avulso and "decoder.lm_head_weight" in avulso
    if amarrado:
        avulso["encoder.embed_tokens.weight"] = avulso["decoder.lm_head_weight"]
    res = {"meta": metadados("r3_B-ae-embutido-vs-avulso", revisoes={m: revisao_checkpoint(m) for m in ["autoencoder", *a.modelos]}),
           "config": {"modelos": a.modelos, "limiar": LIMIAR, "n_blocos_cruzada": a.n_blocos, "rapido": a.rapido,
                      "avulso": "checkpoints/CALM-Autoencoder/model.safetensors"},
           "avulso": {"n_tensores_no_arquivo": len(avulso) - int(amarrado), "embed_amarrado_reconstruido": amarrado, "hash_por_tensor": {k: sha(v) for k, v in avulso.items()}},
           "modelos": {}}
    for m in (a.modelos[:1] if a.rapido else a.modelos):
        pasta = caminho_checkpoint(m)
        emb = carregar_bin(pasta)
        r = {"n_tensores_ae": len(emb), "hash_por_tensor": {k: sha(v) for k, v in emb.items()}}
        # lm_head do decoder amarrado ao embedding do encoder?
        if "decoder.lm_head_weight" in emb and "encoder.embed_tokens.weight" in emb:
            r["lm_head_igual_embed"] = bool(torch.equal(emb["decoder.lm_head_weight"], emb["encoder.embed_tokens.weight"]))
        recarga = carregar_bin(pasta)
        r["controle_recarga"] = {k: v for k, v in comparar(emb, recarga).items() if k != "por_tensor"}
        del recarga
        r["vs_avulso"] = comparar(emb, avulso)
        print(m, "max|Δ| =", r["vs_avulso"]["max_abs_global"], "iguais:", r["vs_avulso"]["todos_iguais"],
              "só_emb:", r["vs_avulso"]["so_no_a"][:5], "só_av:", r["vs_avulso"]["so_no_b"][:5], flush=True)
        if r["vs_avulso"]["n_acima_limiar"] > 0 and not a.rapido:
            r["reconstrucao_cruzada"] = reconstrucao_cruzada(emb, a.n_blocos)
        res["modelos"][m] = r
        del emb; gc.collect()
    hs = {m: res["modelos"][m]["hash_por_tensor"] for m in res["modelos"]}
    ms = list(hs)
    res["entre_modelos_hash_iguais"] = {f"{ms[i]}_vs_{ms[j]}": hs[ms[i]] == hs[ms[j]] for i in range(len(ms)) for j in range(i + 1, len(ms))}
    res["veredito"] = ("falsificada (Δ>1e-4)" if any(res["modelos"][m]["vs_avulso"]["n_acima_limiar"] for m in res["modelos"])
                       else "nula mantida (idênticos ≤1e-4)")
    res["veredito_exato"] = {m: res["modelos"][m]["vs_avulso"]["todos_iguais"] for m in res["modelos"]}
    res["tempo_s"] = time.time() - t0
    salvar_json(Path(a.saida), res)
    print("veredito:", res["veredito"], res["veredito_exato"], "->", a.saida)


if __name__ == "__main__":
    main()
