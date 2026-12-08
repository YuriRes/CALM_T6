"""v3 (Adendo 4): cópia de treinar.py com a leitura ANCORADA no vocabulário congelado do backbone (leitura_v3).
Únicas diferenças: (1) Leitura -> leitura_v3.LeituraAncorada (E do backbone, congelada; W_up/W_down treináveis);
(2) checkpoint com sufixo _v3 (dec_{base}_v3.pt), para nunca colidir com os _v2; (3) --sem-h recusado; (4) o hash do
backbone inclui a(s) matriz(es) E usada(s) (embed_out da Pythia não está em gpt_neox). Receita, N (do dec_smoke_v2),
dados, semente, lr/agenda, lote, timebox: idênticos à v2.

dec_treino_{calm,pythia}[_semh] (PLANO §2.3–2.4): treina a leitura discreta AR sobre h calculado on the fly
(backbone congelado, eval, no_grad, autocast bf16), mesma receita nos dois braços.

Passo s usa as sequências [32s, 32s+32) do treino do braço (mesma ordem de documentos nos dois braços), em microlotes
de 8 com acumulação 4 (65 408 tokens-alvo/passo). AdamW β (0,9; 0,95), wd 0,1 (só tensores ≥ 2D: LN, bias e h_const
sem wd), clip 1, pico 3e-4, aquecimento linear 5%, cosseno até 3e-5. N vem do dec_smoke (regra registrada).
Checkpoint completo a cada 15 min em --ckpt-dir ($SAIDA/dec_ckpt, adendo 1); timebox 117 min → salva e sai com
"incompleto": true; rodar de novo (item _2) retoma até o MESMO N. Final (fp32, revisor) em --saida-pt.
Uso: python3 treinar.py --base calm|pythia [--sem-h] --dados "$SAIDA/dec_dados" --smoke "$SAIDA/dec_smoke.json"
       --saida "$SAIDA/dec_treino_calm.json" --saida-pt "$SAIDA/dec_leitura_calm.pt" --ckpt-dir "$SAIDA/dec_ckpt"
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import comum as C  # noqa: E402
import leitura_v3 as L3  # noqa: E402

VOCAB = {"calm": 128257, "pythia": 50304}
D_H = 1024
CFG_REAL = dict(d=512, camadas=6, cabecas=8, n_prefixo=4)
CFG_RAPIDO = dict(d=64, camadas=2, cabecas=4, n_prefixo=4)


class Treinador:
    def __init__(self, base: str, dados: Path, dev: str, cfg: dict, sem_h: bool, lote: int, micro: int,
                 semente: int = 0, val_max: int | None = None, carregar_backbone: bool = True, base_obj=None):
        self.b, self.dev, self.sem_h, self.lote, self.micro = base, dev, sem_h, lote, micro
        self.meta = json.loads((dados / "meta.json").read_text())
        self.seq = int(self.meta["seq"])
        self.treino = np.load(dados / f"treino_{base}.npy", mmap_mode="r")
        self.val = np.load(dados / f"val_{base}.npy", mmap_mode="r")
        if val_max:
            self.val = self.val[:val_max]
        self.bytes_treino = np.load(dados / f"bytes_alvo_treino_{base}.npy")
        self.bytes_val = np.load(dados / f"bytes_alvo_val_{base}.npy")[: len(self.val)]
        self.base = None
        if base_obj is not None and not sem_h:
            self.base = base_obj
        elif carregar_backbone and not sem_h:
            self.base = C.carregar_base(base, dev)
            self.base.descartar_cabeca()
            assert self.base.vocab == VOCAB[base] and self.base.d_h == D_H, (self.base.vocab, self.base.d_h)
        assert self.base is not None, "v3 precisa do backbone (E do vocabulário)"
        torch.manual_seed(semente)
        self.leitura = L3.criar(self.base, VOCAB[base], D_H, cfg).to(dev)
        dec = [p for n, p in self.leitura.named_parameters() if p.dim() >= 2]
        nodec = [p for n, p in self.leitura.named_parameters() if p.dim() < 2]
        kw = {"fused": True} if dev == "cuda" else {}
        self.opt = torch.optim.AdamW([{"params": dec, "weight_decay": 0.1}, {"params": nodec, "weight_decay": 0.0}],
                                     lr=3e-4, betas=(0.9, 0.95), **kw)

    def ids(self, arr, i0, n):
        return torch.from_numpy(np.asarray(arr[i0:i0 + n], dtype=np.int64)).to(self.dev, non_blocking=True)

    def h_e_alvos(self, ids):
        alvos = C.alvos_de(ids)
        if self.base is None:
            return None, alvos.reshape(-1, C.K)
        with torch.no_grad(), C.autocast(self.dev):
            h = self.base.h(ids)
        return h.reshape(-1, h.shape[-1]), alvos.reshape(-1, C.K)

    def passo(self, s: int, lr: float) -> float:
        for g in self.opt.param_groups:
            g["lr"] = lr
        self.leitura.train()
        self.opt.zero_grad(set_to_none=True)
        acum = self.lote // self.micro
        tot = 0.0
        for m in range(acum):
            ids = self.ids(self.treino, s * self.lote + m * self.micro, self.micro)
            h, alvos = self.h_e_alvos(ids)
            with C.autocast(self.dev):
                perda = self.leitura.perda(h, alvos) / acum
            perda.backward()
            tot += float(perda.detach())
        torch.nn.utils.clip_grad_norm_(self.leitura.parameters(), 1.0)
        self.opt.step()
        return tot

    @torch.no_grad()
    def validar(self) -> dict:
        self.leitura.eval()
        soma = torch.zeros(C.K, dtype=torch.float64)
        n = 0
        for i in range(0, len(self.val), self.micro):
            ids = self.ids(self.val, i, self.micro)
            h, alvos = self.h_e_alvos(ids)
            with C.autocast(self.dev):
                nt = self.leitura.nats(h, alvos)
            soma += nt.double().sum(0).cpu()
            n += nt.shape[0]
        bits = soma / math.log(2)
        return {"nats_por_token": float(soma.sum() / (n * C.K)), "bits_por_posicao": (bits / n).tolist(),
                "bpb": float(bits.sum() / self.bytes_val.sum()), "blocos": n}


class _Matriz(torch.nn.Module):
    def __init__(self, w):
        super().__init__()
        self.register_buffer("w", w, persistent=True)


def congelados(tr) -> dict:
    """Módulos congelados do backbone + as matrizes E emprestadas pela leitura (para a guarda 'backbone inalterado')."""
    mods = dict(tr.base.modulos_congelados())
    mods["leitura_E_out"] = _Matriz(tr.leitura.E_out)
    if tr.leitura.E_in is not tr.leitura.E_out:
        mods["leitura_E_in"] = _Matriz(tr.leitura.E_in)
    return mods


def lr_de(s: int, n: int, pico: float, minimo: float, aquec: float) -> float:
    a = max(1, int(round(aquec * n)))
    if s < a:
        return pico * (s + 1) / a
    fr = (s - a) / max(1, n - a)
    return minimo + (pico - minimo) * 0.5 * (1 + math.cos(math.pi * min(1.0, fr)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", choices=["calm", "pythia"], required=True)
    ap.add_argument("--sem-h", action="store_true")
    ap.add_argument("--dados", required=True)
    ap.add_argument("--smoke", default=None, help="dec_smoke.json (N fixado pela regra)")
    ap.add_argument("--passos", type=int, default=None, help="força N (só testes)")
    ap.add_argument("--saida", required=True)
    ap.add_argument("--saida-pt", required=True)
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--lote", type=int, default=32)
    ap.add_argument("--micro", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lr-min", type=float, default=3e-5)
    ap.add_argument("--aquec", type=float, default=0.05)
    ap.add_argument("--timebox-min", type=float, default=117)
    ap.add_argument("--ckpt-min", type=float, default=15)
    ap.add_argument("--semente", type=int, default=0)
    ap.add_argument("--rapido", action="store_true")
    ap.add_argument("--forcar", action="store_true", help="ignora o portão do smoke (só por decisão do orquestrador)")
    args = ap.parse_args()
    if args.sem_h:
        raise SystemExit("v3: --sem-h não faz parte do Adendo 4")
    t_ini = time.time()
    dev = C.dispositivo()
    cfg = CFG_RAPIDO if args.rapido else CFG_REAL
    rot = args.base + ("_semh" if args.sem_h else "")
    saida = Path(args.saida)
    if saida.exists():
        ant = json.loads(saida.read_text())
        if ant.get("completo"):
            C.log(f"{rot}: já completo ({saida}); nada a fazer")
            return

    # ---------------- N (regra registrada, via smoke)
    piso_aprox = False
    if args.passos:
        N = args.passos
    else:
        sm = json.loads(Path(args.smoke).read_text())
        if not sm.get("portao_ok") and not args.forcar:
            C.salvar_json(saida, {"meta": C.metadados(f"dec_treino_{rot}: NÃO RODOU (portão do smoke fechado)"),
                                  "portao": sm.get("portao"), "completo": False, "nao_rodou": True})
            raise SystemExit(3)
        N = int(sm["N"])
        if args.sem_h:
            N, piso_aprox = int(sm["N_semh"]), bool(sm["piso_aproximado"])
    tr = Treinador(args.base, Path(args.dados), dev, cfg, args.sem_h, args.lote, args.micro, args.semente)
    if len(tr.treino) < N * args.lote:
        raise SystemExit(f"treino tem {len(tr.treino)} sequências < N×lote = {N * args.lote}")
    ck_dir = Path(args.ckpt_dir)
    ck_dir.mkdir(parents=True, exist_ok=True)
    ck = ck_dir / f"dec_{rot}_v3.pt"
    pontos_val = sorted({0} | {int(round(f * N)) for f in np.linspace(0.1, 1.0, 10)})
    estado = {"passo": 0, "curva": [], "val": [], "segundos_treino": 0.0, "execucoes": [], "hash_backbone_inicio": None}
    if ck.exists():
        d = torch.load(ck, map_location="cpu", weights_only=False)
        if d["N"] != N or d["config"] != tr.leitura.config:
            raise SystemExit(f"checkpoint {ck} incompatível (N {d['N']} vs {N})")
        tr.leitura.load_state_dict(d["leitura"])
        tr.opt.load_state_dict(d["opt"])
        estado = d["estado"]
        C.log(f"{rot}: retomando do passo {estado['passo']}")
    if estado["hash_backbone_inicio"] is None and tr.base is not None:
        estado["hash_backbone_inicio"] = C.hash_modulos(congelados(tr))

    def salvar_ck():
        tmp = ck.with_suffix(".tmp")
        torch.save({"N": N, "config": tr.leitura.config, "leitura": tr.leitura.state_dict(), "opt": tr.opt.state_dict(),
                    "estado": estado}, tmp)
        tmp.replace(ck)

    def resultado(completo: bool, extra=None):
        s = estado["passo"]
        return {"meta": C.metadados(f"dec_treino_{rot}_v3: leitura AR ANCORADA no vocabulário congelado do backbone (Adendo 4)"),
                "versao": "v3_ancora_vocab",
                "config": {**vars(args), "N": N, "leitura": tr.leitura.config, "parametros": tr.leitura.contar(),
                           "pontos_val": pontos_val, "dispositivo": dev, "revisao_backbone": getattr(tr.base, "revisao", None),
                           "seq": tr.seq},
                "completo": completo, "incompleto": not completo, "piso_aproximado": piso_aprox,
                "passos_feitos": s, "N": N,
                "tokens_alvo_vistos": int(s * args.lote * (tr.seq - C.K)),
                "bytes_alvo_vistos": int(tr.bytes_treino[: s * args.lote].sum()),
                "hash_lista_docs_treino": tr.meta["hash_lista_docs_treino"],
                "docs_iniciados_nas_seqs_do_braco": tr.meta["bracos"][args.base]["docs_iniciados_nas_seqs"],
                "segundos_treino": estado["segundos_treino"],
                "segundos_por_passo": estado["segundos_treino"] / max(1, s - estado.get("passo_inicial_cronometrado", 0)),
                "curva_treino": estado["curva"], "validacao": estado["val"], "execucoes": estado["execucoes"],
                "hash_backbone_inicio": estado["hash_backbone_inicio"], **(extra or {})}

    inicio_exec = estado["passo"]
    t_ck = time.time()
    C.log(f"{rot}: N={N}, parâmetros {tr.leitura.contar()}, início no passo {inicio_exec}, dev {dev}")
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    ema = None
    s = estado["passo"]
    parou = False
    while s < N:
        if s in pontos_val and not any(v["passo"] == s for v in estado["val"]):
            v = tr.validar()
            estado["val"].append({"passo": s, **v})
            C.log(f"{rot} val passo {s}: {v}")
            C.salvar_json(saida, resultado(False))
        t0 = time.time()
        perda = tr.passo(s, lr_de(s, N, args.lr, args.lr_min, args.aquec))
        C.sinc(dev)
        estado["segundos_treino"] += time.time() - t0
        ema = perda if ema is None else 0.98 * ema + 0.02 * perda
        if s % max(1, N // 200) == 0 or s == N - 1:
            estado["curva"].append([s, perda, ema, lr_de(s, N, args.lr, args.lr_min, args.aquec)])
            C.log(f"{rot} passo {s}/{N}: perda {perda:.4f} ema {ema:.4f} ({estado['segundos_treino']:.0f}s de treino)")
        s += 1
        estado["passo"] = s
        if time.time() - t_ck > 60 * args.ckpt_min and s < N:
            salvar_ck()
            t_ck = time.time()
        if time.time() - t_ini > 60 * args.timebox_min and s < N:
            parou = True
            break
    estado["execucoes"].append({"de": inicio_exec, "ate": s, "segundos_item": time.time() - t_ini,
                                "memoria_pico_gb": (torch.cuda.max_memory_allocated() / 1e9) if dev == "cuda" else None})
    if parou:
        salvar_ck()
        C.salvar_json(saida, resultado(False, {"motivo": "timebox"}))
        C.log(f"{rot}: TIMEBOX no passo {s}/{N}; rode o item _2 (mesmo comando) para retomar")
        return
    if not any(v["passo"] == N for v in estado["val"]):
        v = tr.validar()
        estado["val"].append({"passo": N, **v})
        C.log(f"{rot} val final: {v}")
    hash_fim = C.hash_modulos(congelados(tr)) if tr.base is not None else None
    vals = [v for v in estado["val"] if v["passo"] > 0]
    guarda = None
    if len(vals) >= 2:
        prim, ult = vals[0]["nats_por_token"], vals[-1]["nats_por_token"]
        minimo_ant = min(v["nats_por_token"] for v in vals[:-1])
        guarda = {"primeiro_ponto": vals[0]["passo"], "queda_relativa": 1 - ult / prim, "queda_ok": ult <= 0.9 * prim,
                  "nao_divergiu": ult <= minimo_ant * 1.005}
        n30 = [v for v in vals if v["passo"] >= 0.7 * N]
        if len(n30) >= 2:
            guarda["inclinacao_ultimos_30pct_rel"] = (n30[-1]["nats_por_token"] - n30[0]["nats_por_token"]) / \
                n30[0]["nats_por_token"] / max(1, n30[-1]["passo"] - n30[0]["passo"])
    L3.salvar_pequeno(tr.leitura, args.saida_pt, {"base": args.base, "sem_h": args.sem_h, "N": N})
    C.salvar_json(saida, resultado(True, {"hash_backbone_fim": hash_fim,
                                          "backbone_inalterado": (hash_fim == estado["hash_backbone_inicio"]) if hash_fim else None,
                                          "guarda_curva": guarda, "saida_pt": str(Path(args.saida_pt).name)}))
    if ck.exists():
        ck.unlink()
    C.log(f"{rot}: completo, {s} passos; JSON em {saida}")


if __name__ == "__main__":
    main()
