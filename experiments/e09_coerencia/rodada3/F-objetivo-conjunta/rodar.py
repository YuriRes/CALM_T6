"""Executor dos braços do brinquedo do G3 (rodada 3). Roda jobs (braço, semente) em paralelo, cada um num processo, pulando
os que já têm JSON; ao fim chama agregar.py e grava o agregado em --saida.
N0 na CPU (--dispositivo cpu) ou, com a CPU saturada, na RTX 3050 (--dispositivo cuda; ≤ 3 processos, < 1,5 GB de VRAM).
O controle ES puro ("es") roda em cada item no mesmo dispositivo e diretório dos braços (pareamento no mesmo dispositivo).
Uso: python rodar.py --item objetivo|receita [--dispositivo cuda] [--paralelo 3] [--dir DIR] [--saida JSON] [--rapido]
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

AQUI = Path(__file__).resolve().parent
OBJ = AQUI.parent / "F-objetivo-conjunta"
PY = sys.executable
ITENS = {
    "objetivo": ["es", "es_b0.5", "es_b0.25", "es_vs", "es_lse", "ar"],
    "receita": ["passos16k", "es", "nx32", "alvo_mu", "ruido8", "ruido4", "ruido16"],
}
THREADS_CPU = {"passos16k": 3, "nx32": 2, "ar": 2}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--item", choices=list(ITENS), required=True)
    ap.add_argument("--dispositivo", default="cpu")
    ap.add_argument("--paralelo", type=int, default=3)
    ap.add_argument("--sementes", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--bracos", nargs="+", default=None, help="subconjunto (padrão: todos do item)")
    ap.add_argument("--dir", default=None, help="diretório dos JSON por braço (padrão: <pasta do item>/_bracos_<disp>)")
    ap.add_argument("--saida", default=None, help="JSON agregado (padrão: <pasta do item>/resultado_<disp>.json)")
    ap.add_argument("--rapido", action="store_true")
    a = ap.parse_args()
    dir_ = Path(a.dir) if a.dir else AQUI / f"_bracos_{a.dispositivo}"
    if a.rapido:
        dir_ = Path(a.dir) if a.dir else AQUI / f"_teste_rodar_{a.dispositivo}"
    dir_.mkdir(parents=True, exist_ok=True)
    ae = OBJ / ("_ae/ae.pt" if not a.rapido else "_teste/ae_rapido.pt")
    bracos = a.bracos or ITENS[a.item]
    jobs = [(b, s) for b in bracos for s in a.sementes]
    if a.rapido:
        jobs = [("es", 0), (bracos[-1], 0)]
    ativos, falhas = [], []
    t0 = time.time()
    while jobs or ativos:
        for p, j in ativos:
            if p.poll() is not None and p.returncode != 0:
                falhas.append(j)
        ativos = [(p, j) for p, j in ativos if p.poll() is None]
        while jobs and len(ativos) < a.paralelo:
            b, s = jobs.pop(0)
            out = dir_ / f"{b}_s{s}.json"
            if out.exists():
                continue
            th = 1 if a.dispositivo != "cpu" else THREADS_CPU.get(b, 1)
            cmd = [PY, str(AQUI / "brinquedo_r3.py"), "--modo", "braco", "--braco", b, "--semente", str(s), "--ae", str(ae),
                   "--saida", str(out), "--threads", str(th), "--dispositivo", a.dispositivo] + (["--rapido"] if a.rapido else [])
            log = open(dir_ / f"log_{b}_s{s}.txt", "w")
            ativos.append((subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT), (b, s)))
            print(f"[{time.time() - t0:6.0f}s] iniciou {b} s{s}", flush=True)
        time.sleep(3)
    print(f"[{time.time() - t0:6.0f}s] jobs terminaram; falhas: {falhas}", flush=True)
    saida = a.saida or str(AQUI / f"resultado_{a.dispositivo}{'_rapido' if a.rapido else ''}.json")
    sem = ["0"] if a.rapido else [str(s) for s in a.sementes]
    r = subprocess.run([PY, str(AQUI / "agregar.py"), "--item", a.item, "--dir-controle", str(dir_), "--dir-bracos", str(dir_),
                        "--saida", saida, "--sementes", *sem])
    sys.exit(r.returncode or (1 if falhas else 0))


if __name__ == "__main__":
    main()
