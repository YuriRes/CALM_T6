"""v7 (Adendo 9): treino da leitura com decoder pré-treinado (leitura_v7: Llama-3.2-1B congelado + LoRA + prefixo de h),
com PARADA POR PLATÔ. Braços: calm (h do CALM-M), semh (piso: prefixo constante aprendido), llama (h = último estado
oculto de outra cópia do Llama, congelada, na posição 4j+3).

Receita (idêntica nos três braços): dados `$SAIDA/dec_dados/treino_calm.npy` e `val_calm.npy` (o tokenizer é o mesmo nos
três); o passo s usa as sequências [s·lote, (s+1)·lote), mesma ordem; fonte de h congelada (eval, no_grad, autocast bf16),
h on the fly. AdamW β (0,9; 0,999), wd 0, clip 1,0; aquecimento linear de --aquec passos e depois lr CONSTANTE
(--lr-lora no LoRA, --lr-proj na LN + projeção + h_const; 2e-4 nos dois = candidato C1, escolhido pelo diagnóstico
do complemento do Adendo 9, `_saida_teste/v7/diag_lr_v7*.json`). Autocast bf16, CE em fp32.
Validação (decoder bf16, projeção final e CE em fp32) nas primeiras --val-max sequências de val, no passo 0 e a cada
--val-cada passos.
Parada (Adendo 9): depois de cada validação da fase constante, no passo s:
  platô        bits(s − janela·val_cada) − bits(s) < --plato-min (média das 4 posições; só com s − janela·val_cada ≥ val_cada)
  teto_passos  s ≥ --passos-max − --resfriamento
  teto_tempo   (a qualquer passo) GPU acumulada (treino + validação, somando as retomadas) > --teto-gpu-min
Em qualquer dos três o treino entra no RESFRIAMENTO: --resfriamento passos com a lr caindo linearmente até
--lr-final-frac, uma validação final, e fim. O JSON grava `parada`. O .pt guarda o melhor ponto de validação (o usado
na avaliação) e o final, só os pesos treináveis (fp32).
Retomada: checkpoint em --ckpt-dir a cada --ckpt-min; timebox interno --timebox-min (salva e sai com "incompleto");
rodar a MESMA linha retoma. Uma linha com o braço completo sai na hora.
Uso: python3 treinar_v7.py --braco calm|semh|llama --dados "$SAIDA/dec_dados" --saida "$SAIDA/dec_leit7_calm.json"
       --saida-pt "$SAIDA/dec_leit7_calm.pt" --ckpt-dir "$SAIDA/dec_ckpt_v7"
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import comum as C  # noqa: E402
import leitura_v7 as L7  # noqa: E402

LN2 = math.log(2)
D_H = {"calm": 1024, "calm_l": 1536, "calm_xl": 2560, "semh": 1024, "llama": 2048}


def leitura_dh_ok(braco, fonte, d_h) -> bool:
    """(complemento 6) o braço calm_l/calm_xl tem de estar lendo mesmo o checkpoint L/XL."""
    if braco in L7.MODELO_CALM:
        return int(fonte.modelo.config.hidden_size) == d_h == D_H[braco]
    return True
CHAVES_CKPT = ("braco", "lote", "micro", "seq_max", "val_max", "lr_lora", "lr_proj", "aquec", "val_cada", "plato_janela",
               "plato_min", "passos_max", "resfriamento", "lr_final_frac", "teto_gpu_min", "semente", "rapido")


@torch.no_grad()
def hash_congelados(leitura) -> str:
    """sha1 dos pesos CONGELADOS do decoder (tudo que não é treinável)."""
    h = hashlib.sha1()
    for n, p in sorted(leitura.named_parameters(), key=lambda t: t[0]):
        if not p.requires_grad:
            h.update(n.encode())
            h.update(p.detach().float().cpu().numpy().tobytes())
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--braco", choices=["calm", "calm_l", "calm_xl", "semh", "llama"], required=True)
    ap.add_argument("--dados", required=True)
    ap.add_argument("--saida", required=True)
    ap.add_argument("--saida-pt", required=True)
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--lote", type=int, default=2, help="sequências por passo (Adendo 9: 2 × 511 blocos)")
    ap.add_argument("--micro", type=int, default=2)
    ap.add_argument("--seq-max", type=int, default=None, help="corta as sequências (só testes)")
    ap.add_argument("--val-max", type=int, default=64)
    ap.add_argument("--lr-lora", type=float, default=2e-4)
    ap.add_argument("--lr-proj", type=float, default=2e-4)
    ap.add_argument("--aquec", type=int, default=100)
    ap.add_argument("--val-cada", type=int, default=250)
    ap.add_argument("--plato-janela", type=int, default=3)
    ap.add_argument("--plato-min", type=float, default=0.03)
    ap.add_argument("--passos-max", type=int, default=2000)
    ap.add_argument("--resfriamento", type=int, default=250)
    ap.add_argument("--lr-final-frac", type=float, default=0.1)
    ap.add_argument("--teto-gpu-min", type=float, default=70.0)
    ap.add_argument("--timebox-min", type=float, default=24)
    ap.add_argument("--ckpt-min", type=float, default=8)
    ap.add_argument("--semente", type=int, default=0)
    ap.add_argument("--rapido", action="store_true", help="decoder minúsculo ALEATÓRIO (só exercita o código)")
    args = ap.parse_args()
    t_ini = time.time()
    dev = C.dispositivo()
    rot = args.braco
    saida = Path(args.saida)
    if saida.exists() and json.loads(saida.read_text()).get("completo"):
        C.log(f"{rot}: já completo ({saida}); nada a fazer")
        return
    dados = Path(args.dados)
    meta = json.loads((dados / "meta.json").read_text())
    treino = np.load(dados / "treino_calm.npy", mmap_mode="r")
    val = np.load(dados / "val_calm.npy", mmap_mode="r")[: args.val_max]
    seq = int(meta["seq"]) if not args.seq_max else min(int(meta["seq"]), args.seq_max)
    assert seq % C.K == 0
    lote, micro = args.lote, min(args.micro, args.lote)
    assert lote % micro == 0
    if len(treino) < args.passos_max * lote:
        raise SystemExit(f"treino tem {len(treino)} sequências < passos_max×lote = {args.passos_max * lote}")
    bytes_val = None
    if not args.seq_max and (dados / "bytes_alvo_val_calm.npy").exists():
        bytes_val = float(np.load(dados / "bytes_alvo_val_calm.npy")[: len(val)].sum())

    fonte = L7.carregar_fonte(args.braco, dev, args.rapido)
    d_h = D_H[args.braco] if fonte is None else int(fonte.d_h)
    if not args.rapido:
        assert d_h == D_H[args.braco], (d_h, args.braco)
    assert leitura_dh_ok(args.braco, fonte, d_h)
    torch.manual_seed(args.semente)
    leitura = L7.criar(dev, d_h, sem_h=(args.braco == "semh"), rapido=args.rapido)
    p_lora, p_proj = leitura.grupos()
    opt = torch.optim.AdamW([{"params": p_lora, "lr": args.lr_lora, "base": args.lr_lora, "nome": "lora"},
                             {"params": p_proj, "lr": args.lr_proj, "base": args.lr_proj, "nome": "projecao"}],
                            betas=(0.9, 0.999), weight_decay=0.0, **({"fused": True} if dev == "cuda" else {}))
    todos = p_lora + p_proj

    def ids(arr, i0, n):
        x = torch.from_numpy(np.asarray(arr[i0:i0 + n, :seq], dtype=np.int64)).to(dev, non_blocking=True)
        assert int(x.max()) <= L7.ID_MAX_DADOS, f"id {int(x.max())} > {L7.ID_MAX_DADOS}: fora do vocabulário comum"
        return x

    def h_e_alvos(x):
        al = C.alvos_de(x).reshape(-1, C.K)
        if fonte is None:
            return None, al
        with torch.no_grad(), C.autocast(dev):
            h = fonte.h(x)
        return h.reshape(-1, h.shape[-1]), al

    @torch.no_grad()
    def validar() -> dict:
        leitura.eval()
        soma = torch.zeros(C.K, dtype=torch.float64)
        n = 0
        for i in range(0, len(val), micro):
            h, al = h_e_alvos(ids(val, i, micro))
            with C.autocast(dev):
                nt = leitura.nats(h, al, exato=True)
            soma += nt.double().sum(0).cpu()
            n += nt.shape[0]
        bits = (soma / LN2 / n).tolist()
        v = {"bits_por_posicao": bits, "bits_media": float(np.mean(bits)), "blocos": n}
        if bytes_val:
            v["bpb"] = float(soma.sum() / LN2 / bytes_val)
        return v

    ck_dir = Path(args.ckpt_dir)
    ck_dir.mkdir(parents=True, exist_ok=True)
    ck = ck_dir / f"dec_leit7_{rot}.pt"
    chaves = {k: getattr(args, k) for k in CHAVES_CKPT}
    chaves["seq"] = seq
    estado = {"passo": 0, "fase": "constante", "passo_resf": None, "parada": None, "curva": [], "val": [],
              "decisoes": [], "segundos_treino": 0.0, "segundos_val": 0.0, "execucoes": [],
              "hash_fonte_inicio": None, "hash_decoder_inicio": None}
    melhor = None
    if ck.exists():
        d = torch.load(ck, map_location="cpu", weights_only=False)
        if d["chaves"] != chaves:
            dif = {k: (d["chaves"].get(k), chaves.get(k)) for k in set(chaves) | set(d["chaves"]) if d["chaves"].get(k) != chaves.get(k)}
            raise SystemExit(f"checkpoint {ck} incompatível com a linha de comando: {dif}")
        leitura.carregar_treinavel(d["treinavel"])
        opt.load_state_dict(d["opt"])
        estado, melhor = d["estado"], d["melhor"]
        C.log(f"{rot}: retomando do passo {estado['passo']} (fase {estado['fase']})")
    if estado["hash_decoder_inicio"] is None:
        estado["hash_decoder_inicio"] = hash_congelados(leitura)
        if fonte is not None:
            estado["hash_fonte_inicio"] = C.hash_modulos(fonte.modulos_congelados())

    def salvar_ck():
        tmp = ck.with_suffix(".tmp")
        torch.save({"chaves": chaves, "treinavel": leitura.estado_treinavel(), "opt": opt.state_dict(),
                    "estado": estado, "melhor": melhor}, tmp)
        tmp.replace(ck)

    def gpu_min() -> float:
        return (estado["segundos_treino"] + estado["segundos_val"]) / 60

    def fator_lr(s: int) -> float:
        if estado["fase"] == "resfriamento":
            fr = min(1.0, (s + 1 - estado["passo_resf"]) / max(1, args.resfriamento))
            f = 1.0 - (1.0 - args.lr_final_frac) * fr
        else:
            f = 1.0
        return f * min(1.0, (s + 1) / max(1, args.aquec))

    def entrar_resfriamento(s: int, motivo: str, **extra):
        estado["fase"], estado["passo_resf"], estado["parada"] = "resfriamento", s, motivo
        estado["decisoes"].append({"passo": s, "parada": motivo, "gpu_min": gpu_min(), **extra})
        C.log(f"{rot}: PARADA por {motivo} no passo {s} ({extra}); resfriamento de {args.resfriamento} passos")

    def registrar_val(s: int):
        nonlocal melhor
        t0 = time.time()
        v = validar()
        C.sinc(dev)
        estado["segundos_val"] += time.time() - t0
        estado["val"].append({"passo": s, "fase": estado["fase"], "gpu_min": gpu_min(), **v})
        if melhor is None or v["bits_media"] < melhor["bits_media"]:
            melhor = {"passo": s, "bits_media": v["bits_media"], "bits_por_posicao": v["bits_por_posicao"],
                      "estado": leitura.estado_treinavel()}
        C.log(f"{rot} val passo {s}: média {v['bits_media']:.4f} bits/token; por k {[round(x, 3) for x in v['bits_por_posicao']]} "
              f"({time.time() - t0:.0f}s; GPU acumulada {gpu_min():.1f} min; melhor no passo {melhor['passo']})")

    def decidir(s: int):
        """Regra de parada do Adendo 9, avaliada só na fase constante, logo depois da validação do passo s."""
        por_passo = {v["passo"]: v["bits_media"] for v in estado["val"]}
        s_ant = s - args.plato_janela * args.val_cada
        melhora = (por_passo[s_ant] - por_passo[s]) if (s_ant >= args.val_cada and s_ant in por_passo) else None
        reg = {"passo": s, "melhora_ultimas_validacoes": melhora, "janela_passos": args.plato_janela * args.val_cada}
        if melhora is not None and melhora < args.plato_min:
            entrar_resfriamento(s, "plato", **reg)
        elif s >= args.passos_max - args.resfriamento:
            entrar_resfriamento(s, "teto_passos", **reg)
        else:
            estado["decisoes"].append({**reg, "parada": None})

    def resultado(completo: bool, extra=None):
        s = estado["passo"]
        const = [v for v in estado["val"] if v["fase"] == "constante" and v["passo"] > 0]
        ult = None
        if len(const) > args.plato_janela:
            ult = const[-1 - args.plato_janela]["bits_media"] - const[-1]["bits_media"]
        return {"meta": C.metadados(f"dec_leit7_{rot}: leitura v7 (Llama-3.2-1B congelado + LoRA + prefixo de h), braço {rot} (Adendo 9)"),
                "versao": "v7_decoder_pretreinado", "braco": rot,
                "config": {**vars(args), "seq": seq, "leitura": leitura.config, "parametros": leitura.contar(),
                           "dispositivo": dev, "revisao_fonte": getattr(fonte, "revisao", None),
                           "otimizador": "AdamW(β=(0,9; 0,999), wd 0, clip 1,0); aquecimento linear, lr constante, "
                                         "resfriamento linear até lr_final_frac depois da parada",
                           "blocos_por_passo": lote * (seq // C.K - 1)},
                "completo": completo, "incompleto": not completo, "fase": estado["fase"], "parada": estado["parada"],
                "passo_parada": estado["passo_resf"], "passos_feitos": s,
                "blocos_vistos": int(s * lote * (seq // C.K - 1)), "tokens_alvo_vistos": int(s * lote * (seq - C.K)),
                "hash_lista_docs_treino": meta.get("hash_lista_docs_treino"),
                "segundos_treino": estado["segundos_treino"], "segundos_validacao": estado["segundos_val"],
                "gpu_min_acumulada": gpu_min(), "segundos_por_passo": estado["segundos_treino"] / max(1, s),
                "melhor": {k: melhor[k] for k in ("passo", "bits_media", "bits_por_posicao")} if melhor else None,
                "melhora_ultimas_validacoes_fase_constante": ult,
                "curva_treino": estado["curva"], "validacao": estado["val"], "decisoes": estado["decisoes"],
                "execucoes": estado["execucoes"], "hash_decoder_inicio": estado["hash_decoder_inicio"],
                "hash_fonte_inicio": estado["hash_fonte_inicio"], **(extra or {})}

    inicio_exec = estado["passo"]
    seg_ini_exec = estado["segundos_treino"]
    t_ck = time.time()
    C.log(f"{rot}: lote {lote}×{seq // C.K - 1} blocos, parâmetros {leitura.contar()}, lr LoRA {args.lr_lora} / projeção "
          f"{args.lr_proj}, início no passo {inicio_exec} (fase {estado['fase']}), dev {dev}, carga {time.time() - t_ini:.0f}s")
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    ema = None
    parou_timebox = False
    while True:
        s = estado["passo"]
        fim_resf = estado["fase"] == "resfriamento" and s >= estado["passo_resf"] + args.resfriamento
        if not any(v["passo"] == s for v in estado["val"]) and (fim_resf or (estado["fase"] == "constante" and s % args.val_cada == 0)):
            registrar_val(s)
            if estado["fase"] == "constante":
                decidir(s)
                fim_resf = estado["fase"] == "resfriamento" and args.resfriamento == 0
            C.salvar_json(saida, resultado(False))
        if fim_resf:
            break
        t0 = time.time()
        f = fator_lr(s)
        for g in opt.param_groups:
            g["lr"] = g["base"] * f
        leitura.train()
        opt.zero_grad(set_to_none=True)
        tot = 0.0
        for m in range(lote // micro):
            h, al = h_e_alvos(ids(treino, s * lote + m * micro, micro))
            with C.autocast(dev):
                perda = leitura.perda(h, al) / (lote // micro)
            perda.backward()
            tot += float(perda.detach())
        norma = float(torch.nn.utils.clip_grad_norm_(todos, 1.0))
        opt.step()
        C.sinc(dev)
        estado["segundos_treino"] += time.time() - t0
        if not math.isfinite(tot):
            salvar_ck()
            raise SystemExit(f"{rot}: perda não finita no passo {s}")
        ema = tot if ema is None else 0.95 * ema + 0.05 * tot
        s += 1
        estado["passo"] = s
        if s % 25 == 0 or s - inicio_exec in (1, 5, 10):
            sp = (estado["segundos_treino"] - seg_ini_exec) / (s - inicio_exec)
            estado["curva"].append([s, tot / LN2, ema / LN2, f, norma])
            C.log(f"{rot} passo {s} ({estado['fase']}): bits/token {tot / LN2:.3f} ema {ema / LN2:.3f} lr×{f:.3f} |g| {norma:.2f} "
                  f"{sp:.2f} s/passo; GPU acumulada {gpu_min():.1f} min; {time.time() - t_ini:.0f}s no item")
        if estado["fase"] == "constante" and gpu_min() > args.teto_gpu_min:
            entrar_resfriamento(s, "teto_tempo")
        if time.time() - t_ck > 60 * args.ckpt_min:
            salvar_ck()
            t_ck = time.time()
        if time.time() - t_ini > 60 * args.timebox_min:
            parou_timebox = True
            break
    s = estado["passo"]
    estado["execucoes"].append({"de": inicio_exec, "ate": s, "segundos_item": time.time() - t_ini,
                                "segundos_por_passo_exec": (estado["segundos_treino"] - seg_ini_exec) / max(1, s - inicio_exec),
                                "memoria_pico_gb": (torch.cuda.max_memory_allocated() / 1e9) if dev == "cuda" else None})
    if parou_timebox:
        salvar_ck()
        C.salvar_json(saida, resultado(False, {"motivo": "timebox"}))
        C.log(f"{rot}: TIMEBOX no passo {s} (fase {estado['fase']}); rode a MESMA linha de novo para retomar")
        return
    hash_dec = hash_congelados(leitura)
    hash_fonte = C.hash_modulos(fonte.modulos_congelados()) if fonte is not None else None
    final = {"passo": s, "bits_media": estado["val"][-1]["bits_media"], "bits_por_posicao": estado["val"][-1]["bits_por_posicao"],
             "estado": leitura.estado_treinavel()}
    L7.salvar_pequeno(args.saida_pt, leitura.config, melhor, final,
                      {"braco": rot, "parada": estado["parada"], "passos": s, "lote": lote, "seq": seq})
    C.salvar_json(saida, resultado(True, {
        "hash_decoder_fim": hash_dec, "decoder_inalterado": hash_dec == estado["hash_decoder_inicio"],
        "hash_fonte_fim": hash_fonte, "fonte_inalterada": (hash_fonte == estado["hash_fonte_inicio"]) if fonte is not None else None,
        "final": {k: final[k] for k in ("passo", "bits_media", "bits_por_posicao")},
        "parou_por_plato": estado["parada"] == "plato", "saida_pt": Path(args.saida_pt).name}))
    if ck.exists():
        ck.unlink()
    C.log(f"{rot}: completo, {s} passos, parada por {estado['parada']}, GPU {gpu_min():.1f} min; melhor validação "
          f"{melhor['bits_media']:.4f} bits/token no passo {melhor['passo']}; JSON em {saida}")


if __name__ == "__main__":
    main()
