"""dec_dados (PLANO §2.3 + adendos 1–4): Pile-uncopyrighted (partial-train/0000, 0001, ...) -> tokens dos DOIS
tokenizers, mesmos documentos na mesma ordem, empacotados em sequências de 2048 (separador BOS no Llama-3, EOT na NeoX).

Filtros (na ordem): pile_set_name == "Wikipedia (en)" fora; < 1500 caracteres fora; hash de texto igual a um documento do
inédito/WikiText teste fora; ≥ 2 13-gramas de palavras distintos em comum com o inédito OU com o WikiText teste fora.
Os 300 primeiros elegíveis = validação (truncados em 12 000 caracteres, ≤ 512 sequências por braço); o resto = treino
(truncados em 100 000 caracteres). Só tokens são gravados (uint32), nunca h.

Saídas em --saida-dir: treino_{calm,pythia}.u32 (n, seq), val_{calm,pythia}.u32, bytes_alvo_*.npy (bytes UTF-8 dos
tokens-alvo de cada sequência: posições 4..seq−1), meta.json. --saida: JSON do item (mesmo conteúdo + tempos).
Uso: python3 dados.py --ineditos .../dados_ineditos/docs.jsonl --saida-dir "$SAIDA/dec_dados" --saida "$SAIDA/dec_dados.json"
"""
from __future__ import annotations

import os

os.environ["TOKENIZERS_PARALLELISM"] = "true"

import argparse  # noqa: E402
import hashlib  # noqa: E402
import multiprocessing as mp  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import comum as C  # noqa: E402

_E = {}


def _ini(e_ined, e_wiki):
    _E["i"], _E["w"] = e_ined, e_wiki


def _checar(texto):
    h = C.hashes_13(texto)
    if not len(h):
        return 0, 0, np.zeros(0, dtype=np.uint64)
    hi = np.unique(h[np.isin(h, _E["i"], assume_unique=False)])
    hw = np.unique(h[np.isin(h, _E["w"], assume_unique=False)])
    return len(hi), len(hw), hi


class Empacotador:
    def __init__(self, caminho, n_max, seq, inicio, tab_bytes):
        self.mm = np.lib.format.open_memmap(str(caminho) + ".npy", mode="w+", dtype=np.uint32, shape=(n_max, seq)) \
            if n_max else None
        self.n_max, self.seq, self.inicio, self.tab = n_max, seq, inicio, tab_bytes
        self.buf = np.zeros(0, dtype=np.uint32)
        self.n = 0
        self.bytes_alvo = []
        self.docs_iniciados = 0           # documentos cujo início entrou em alguma sequência completa
        self._ini_doc = []                # posições (no fluxo) de início de cada documento
        self._pos_fluxo = 0
        self.tokens_texto = 0

    @property
    def cheio(self):
        return self.n >= self.n_max

    def add(self, ids):
        if self.cheio:
            return
        self._ini_doc.append(self._pos_fluxo)
        a = np.concatenate([np.array([self.inicio], dtype=np.uint32), np.asarray(ids, dtype=np.uint32)])
        self._pos_fluxo += len(a)
        self.tokens_texto += len(ids)
        self.buf = np.concatenate([self.buf, a])
        while len(self.buf) >= self.seq and not self.cheio:
            s = self.buf[: self.seq]
            self.mm[self.n] = s
            self.bytes_alvo.append(int(self.tab[s[C.K:]].sum()))
            self.n += 1
            self.buf = self.buf[self.seq:]
        if self.cheio:
            fim = self.n * self.seq
            self.docs_iniciados = sum(1 for p in self._ini_doc if p < fim)

    def fechar(self):
        if not self.cheio:
            fim = self.n * self.seq
            self.docs_iniciados = sum(1 for p in self._ini_doc if p < fim)
        if self.mm is not None:
            self.mm.flush()
            self.mm = None
        return np.array(self.bytes_alvo, dtype=np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ineditos", required=True)
    ap.add_argument("--saida-dir", required=True)
    ap.add_argument("--saida", required=True)
    ap.add_argument("--seqs-treino", type=int, default=80000, help="sequências de treino por braço (2500 passos × 32)")
    ap.add_argument("--docs-val", type=int, default=300)
    ap.add_argument("--val-max-seqs", type=int, default=512)
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--max-chars", type=int, default=100_000)
    ap.add_argument("--val-chars", type=int, default=12_000)
    ap.add_argument("--min-chars", type=int, default=1500)
    ap.add_argument("--max-shards", type=int, default=10)
    ap.add_argument("--lote", type=int, default=2000)
    ap.add_argument("--processos", type=int, default=min(16, os.cpu_count() or 4))
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--rapido", action="store_true")
    args = ap.parse_args()
    if args.rapido:
        args.seqs_treino, args.docs_val, args.val_max_seqs, args.seq = 48, 6, 8, 256
        args.max_shards, args.lote, args.processos = 1, 200, 4
    t0 = time.time()
    out = Path(args.saida_dir)
    out.mkdir(parents=True, exist_ok=True)

    # ---------------- conjuntos de avaliação (13-gramas e hashes)
    ined = C.carregar_ineditos(args.ineditos)
    wiki = C.wikitext_teste()
    e_ined = np.unique(np.concatenate([C.hashes_13(d["texto"]) for d in ined["docs"]] + [np.zeros(0, np.uint64)]))
    e_wiki = np.unique(np.concatenate([C.hashes_13(t) for t in wiki] + [np.zeros(0, np.uint64)]))
    hashes_aval = {C.hash_texto(d["texto"]) for d in ined["docs"]} | {C.hash_texto(t) for t in wiki}
    C.log(f"13-gramas: inédito {len(e_ined)}, WikiText teste {len(e_wiki)}")
    pool = mp.get_context("fork").Pool(args.processos, initializer=_ini, initargs=(e_ined, e_wiki))

    toks = {b: C.carregar_tokenizer_base(b) for b in ("calm", "pythia")}
    tabs = {b: C.tabela_bytes(toks[b]) for b in toks}
    emp = {b: Empacotador(out / f"treino_{b}", args.seqs_treino, args.seq, C.inicio_de(b), tabs[b]) for b in toks}
    val_txt = []
    contagem = {"lidos": 0, "wikipedia": 0, "curtos": 0, "hash_aval": 0, "ngrama_ined": 0, "ngrama_wiki": 0,
                "elegiveis": 0, "truncados": 0}
    resid_ined = set()
    lista_docs = hashlib.sha256()
    docs_treino = 0
    subconj = {}
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq
    arquivos = []
    for sh in range(args.max_shards):
        if all(e.cheio for e in emp.values()):
            break
        arq = C.pile_arq(sh)
        caminho = hf_hub_download(repo_id=C.PILE_REPO, filename=arq, repo_type="dataset", revision=C.PILE_REV,
                                  cache_dir=args.cache_dir)
        arquivos.append(arq)
        pf = pq.ParquetFile(caminho)
        linha0 = 0
        for lote in pf.iter_batches(batch_size=args.lote, columns=["text", "meta"]):
            if all(e.cheio for e in emp.values()):
                break
            textos = lote.column(0).to_pylist()
            metas = lote.column(1).to_pylist()
            cand = []
            for r, (t, m) in enumerate(zip(textos, metas)):
                contagem["lidos"] += 1
                nome = (m or {}).get("pile_set_name", "?") if isinstance(m, dict) else "?"
                if nome == "Wikipedia (en)":
                    contagem["wikipedia"] += 1
                    continue
                if not t or len(t) < args.min_chars:
                    contagem["curtos"] += 1
                    continue
                cand.append((f"{sh}:{linha0 + r}", t, nome))
            linha0 += len(textos)
            em_val = len(val_txt) < args.docs_val
            lim = args.max_chars
            truncs = [t[:lim] for _, t, _ in cand]
            res = pool.map(_checar, truncs, chunksize=max(1, len(truncs) // (4 * args.processos)))
            aceitos = []
            for (ident, t, nome), tt, (ni, nw, hi) in zip(cand, truncs, res):
                if C.hash_texto(tt) in hashes_aval:
                    contagem["hash_aval"] += 1
                    continue
                if ni >= 2:
                    contagem["ngrama_ined"] += 1
                    continue
                if nw >= 2:
                    contagem["ngrama_wiki"] += 1
                    continue
                contagem["elegiveis"] += 1
                if len(val_txt) < args.docs_val:
                    val_txt.append((ident, t[: args.val_chars]))
                    continue
                contagem["truncados"] += len(t) > lim
                resid_ined.update(int(x) for x in hi)
                aceitos.append((ident, tt, nome))
            if aceitos:
                for b in toks:
                    if emp[b].cheio:
                        continue
                    enc = toks[b]([t for _, t, _ in aceitos], add_special_tokens=False)["input_ids"]
                    for ids in enc:
                        emp[b].add(ids)
                for ident, _, nome in aceitos:
                    lista_docs.update((ident + "\n").encode())
                    subconj[nome] = subconj.get(nome, 0) + 1
                docs_treino += len(aceitos)
            if em_val and len(val_txt) >= args.docs_val:
                C.log(f"validação: {len(val_txt)} documentos")
            C.log(f"[{time.time() - t0:5.0f}s] shard {sh} linha {linha0}: seqs calm {emp['calm'].n}/{args.seqs_treino}, "
                  f"pythia {emp['pythia'].n}/{args.seqs_treino}, docs treino {docs_treino}")
    pool.close()
    bytes_alvo = {b: emp[b].fechar() for b in toks}
    for b in toks:
        if not emp[b].cheio:
            raise SystemExit(f"dados insuficientes no braço {b}: {emp[b].n}/{args.seqs_treino} sequências")
        np.save(out / f"bytes_alvo_treino_{b}.npy", bytes_alvo[b])

    # ---------------- validação (mesmos documentos, empacotados por braço)
    val_info = {}
    for b in toks:
        ev = Empacotador(out / f"val_{b}", args.val_max_seqs, args.seq, C.inicio_de(b), tabs[b])
        enc = toks[b]([t for _, t in val_txt], add_special_tokens=False)["input_ids"]
        for ids in enc:
            ev.add(ids)
        ba = ev.fechar()
        n = ev.n
        if n < args.val_max_seqs:   # encolhe o arquivo para as sequências completas
            arr = np.array(np.load(out / f"val_{b}.npy", mmap_mode="r")[:n])
            np.save(out / f"val_{b}.npy", arr)
        np.save(out / f"bytes_alvo_val_{b}.npy", ba)
        val_info[b] = {"seqs": int(n), "docs_iniciados": ev.docs_iniciados, "bytes_alvo": int(ba.sum()),
                       "tokens_alvo": int(n * (args.seq - C.K))}

    resid = len(resid_ined & set(int(x) for x in e_ined))
    meta = {
        "meta": C.metadados("dec_dados: Pile-uncopyrighted tokenizado nos dois tokenizers (experimento decisivo)"),
        "config": vars(args), "seq": args.seq, "arquivos_pile": [f"{C.PILE_REPO}@{C.PILE_REV}:{a}" for a in arquivos],
        "contagem": contagem, "subconjuntos_treino": subconj,
        "hash_lista_docs_treino": lista_docs.hexdigest(), "hash_lista_docs_val": hashlib.sha256(
            "\n".join(i for i, _ in val_txt).encode()).hexdigest(),
        "docs_treino_aceitos": docs_treino, "docs_val": len(val_txt),
        "bracos": {b: {"seqs_treino": emp[b].n, "docs_iniciados_nas_seqs": emp[b].docs_iniciados,
                       "tokens_texto_lidos": emp[b].tokens_texto, "bytes_alvo_treino": int(bytes_alvo[b].sum()),
                       "tokens_alvo_treino": int(emp[b].n * (args.seq - C.K)),
                       "bytes_por_token_alvo": float(bytes_alvo[b].sum() / (emp[b].n * (args.seq - C.K))),
                       "inicio": C.inicio_de(b), "vocab_tokenizer": len(toks[b])} for b in toks},
        "validacao": val_info,
        "contaminacao": {"ngramas_ined": int(len(e_ined)), "ngramas_wikitext": int(len(e_wiki)),
                         "ngramas_ined_presentes_no_treino": resid,
                         "fracao_ined_no_treino": resid / max(1, len(e_ined)),
                         "guarda_fracao_ok": resid / max(1, len(e_ined)) <= 0.001,
                         "regra": "remove doc com hash igual ou ≥2 13-gramas distintos em comum com inédito ou WikiText teste",
                         "ineditos": ined["conferencia"]},
        "segundos": time.time() - t0,
    }
    C.salvar_json(out / "meta.json", meta)
    C.salvar_json(args.saida, meta)
    C.log(f"ok em {time.time() - t0:.0f}s: {meta['bracos']}")


if __name__ == "__main__":
    main()
