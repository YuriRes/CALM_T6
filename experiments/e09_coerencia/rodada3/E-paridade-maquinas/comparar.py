"""r3_E-paridade-maquinas: compara as saídas da Spark e da 3050 (N0, CPU). Uso: python comparar.py A.json B.json [--saida X.json]"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from calm_t6.registro import metadados, salvar_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a"); ap.add_argument("b")
    ap.add_argument("--saida", default=str(Path(__file__).resolve().parent / "resultado_comparacao.json"))
    x = ap.parse_args()
    ja, jb = json.loads(Path(x.a).read_text()), json.loads(Path(x.b).read_text())
    ta = torch.load(Path(x.a).with_suffix(".tensores.pt")); tb = torch.load(Path(x.b).with_suffix(".tensores.pt"))
    assert torch.equal(ta["ids"], tb["ids"]), "ids diferentes"
    dh = ta["h"] - tb["h"]
    rel = dh.norm(dim=-1) / tb["h"].norm(dim=-1)
    ident = (ta["blocos"] == tb["blocos"]).all(-1).float()
    tok_ident = (ta["blocos"] == tb["blocos"]).float().mean()
    ba, bb = ja.get("brier"), jb.get("brier")
    res = {"meta": metadados("r3_E-paridade-maquinas: comparação", id="r3_E-paridade-maquinas_comparacao"),
           "config": {"a": x.a, "b": x.b, "maquina_a": ja["config"]["maquina"], "maquina_b": jb["config"]["maquina"]},
           "mesmo_checkpoint": ja["sha256_pytorch_model_bin"] == jb["sha256_pytorch_model_bin"] if ja["sha256_pytorch_model_bin"] else None,
           "h_erro_relativo_max": float(rel.max()), "h_erro_relativo_mediano": float(rel.median()),
           "h_max_abs": float(dh.abs().max()), "blocos_identicos": float(ident.mean()), "tokens_identicos": float(tok_ident),
           "blocos_identicos_por_doc": ident.reshape(ta["h"].shape[0], -1).mean(1).tolist(),
           "linha_de_base": {ja["config"]["maquina"]: ja["linha_de_base_mesma_maquina"], jb["config"]["maquina"]: jb["linha_de_base_mesma_maquina"]},
           "flags": {ja["config"]["maquina"]: ja["config"]["flags"], jb["config"]["maquina"]: jb["config"]["flags"]},
           "brier": {"a": ba, "b": bb, "delta_media": (ba["media"] - bb["media"]) if ba and bb else None}}
    res["previsoes"] = {"h_rel_lt_1e-3": res["h_erro_relativo_max"] < 1e-3, "blocos_ge_99_5pc": res["blocos_identicos"] >= 0.995,
                        "brier_delta_le_0_06": None if res["brier"]["delta_media"] is None else abs(res["brier"]["delta_media"]) <= 0.06,
                        "falsifica": res["h_erro_relativo_max"] > 1e-2 or res["blocos_identicos"] < 0.98}
    salvar_json(Path(x.saida), res)
    print({k: v for k, v in res.items() if k not in ("meta", "flags")})


if __name__ == "__main__":
    main()
