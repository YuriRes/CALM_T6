"""Comum ao experimento decisivo: backbones congelados (CALM-M e Pythia-410m), h por bloco, inédito, bytes, bootstrap.

Alinhamento (PLANO §2.1, guarda 3d):
  CALM:   ids = [BOS, t1, t2, ...] (L múltiplo de 4); h = calm_t6.brier.estados_ocultos(modelo, ids) -> (B, L/4−1, 1024);
          h_j vê os blocos 0..j e prevê alvos[:, j] = ids[:, 4(j+1):4(j+2)].
  Pythia: ids = [EOT, t1, ...]; h_j = last_hidden_state[:, 4j+3] (depois da final_layer_norm, entrada do embed_out);
          mesmos alvos ids[:, 4(j+1):4(j+2)], j = 0..L/4−2.
Geração/KV cache: iniciar(ids) -> (h da última posição, cache); avancar(bloco (B,4), cache) -> (h, cache). No CALM o bloco
volta pelo caminho oficial (embed_tokens + embed_proj), como d_comum.gerar_lote_multi.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import random
import re
import sys
from pathlib import Path

import numpy as np
import torch

AQUI = Path(__file__).resolve().parent
K = 4
PYTHIA = "EleutherAI/pythia-410m"
PYTHIA_160 = "EleutherAI/pythia-160m"
BOS_LLAMA = 128000
EOT_NEOX = 0
PILE_REPO, PILE_REV = "monology/pile-uncopyrighted", "refs/convert/parquet"
DATA_MIN = "2026-01-01"


def pile_arq(i: int) -> str:
    return f"default/partial-train/{i:04d}.parquet"


def dispositivo() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def autocast(dev: str, ativo: bool = True):
    if dev == "cuda" and ativo:
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def sinc(dev):
    if dev == "cuda":
        torch.cuda.synchronize()


# --------------------------------------------------------------------------------------------- backbones
class BaseCALM:
    nome = "calm"

    def __init__(self, dev: str, modelo: str = "m"):
        from calm_t6.upstream import carregar_calm, carregar_tokenizer, revisao_checkpoint
        self.tok = carregar_tokenizer(modelo)
        self.modelo = carregar_calm(modelo, device=dev).eval()
        for p in self.modelo.parameters():
            p.requires_grad_(False)
        self.dev = dev
        self.inicio = BOS_LLAMA
        self.vocab = int(self.modelo.config.vocab_size)
        self.d_h = int(self.modelo.config.hidden_size)
        self.revisao = revisao_checkpoint(modelo)

    @torch.no_grad()
    def h(self, ids):
        from calm_t6.brier import estados_ocultos
        return estados_ocultos(self.modelo, ids)

    def _emb(self, blocos):
        b, n = blocos.shape
        return self.modelo.embed_proj(self.modelo.transformer.embed_tokens(blocos).reshape(b, n // K, -1))

    @torch.no_grad()
    def iniciar(self, ids):
        out = self.modelo.transformer(inputs_embeds=self._emb(ids), use_cache=True)
        return out[0][:, -1, :], out.past_key_values

    @torch.no_grad()
    def avancar(self, blocos, cache):
        out = self.modelo.transformer(inputs_embeds=self._emb(blocos), past_key_values=cache, use_cache=True)
        return out[0][:, -1, :], out.past_key_values

    def modulos_congelados(self):
        return {"transformer": self.modelo.transformer, "embed_proj": self.modelo.embed_proj}

    def descartar_cabeca(self):
        """Para o treino: libera a cabeça e o AE da GPU (não são usados)."""
        self.modelo.generative_head = None
        self.modelo.ae_model = None
        if self.dev == "cuda":
            torch.cuda.empty_cache()


def carregar_pythia(nome: str, dev: str):
    from transformers import AutoTokenizer, GPTNeoXForCausalLM
    tok = AutoTokenizer.from_pretrained(nome)
    try:
        m = GPTNeoXForCausalLM.from_pretrained(nome, torch_dtype=torch.float32, attn_implementation="sdpa")
    except Exception:  # noqa: BLE001
        m = GPTNeoXForCausalLM.from_pretrained(nome, torch_dtype=torch.float32)
    m = m.to(dev).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return tok, m


def fp32(dev: str):
    """(v2, 07/12) desliga o autocast: o backbone da Pythia roda sempre em fp32 (dimensões de grande magnitude não
    suportam bf16: relerr 0,19 no dec_smoke original)."""
    if dev == "cuda":
        return torch.autocast(device_type="cuda", enabled=False)
    return contextlib.nullcontext()


class BasePythia:
    nome = "pythia"

    def __init__(self, dev: str, nome: str = PYTHIA):
        self.tok, self.modelo = carregar_pythia(nome, dev)
        self.dev = dev
        self.inicio = EOT_NEOX
        self.vocab = int(self.modelo.config.vocab_size)
        self.d_h = int(self.modelo.config.hidden_size)
        self.revisao = getattr(self.modelo.config, "_commit_hash", None)

    @torch.no_grad()
    def h(self, ids):
        with fp32(self.dev):
            out = self.modelo.gpt_neox(input_ids=ids).last_hidden_state
        return out[:, K - 1:-1:K]

    @torch.no_grad()
    def iniciar(self, ids):
        with fp32(self.dev):
            out = self.modelo.gpt_neox(input_ids=ids, use_cache=True)
        return out.last_hidden_state[:, -1, :], out.past_key_values

    @torch.no_grad()
    def avancar(self, blocos, cache):
        with fp32(self.dev):
            out = self.modelo.gpt_neox(input_ids=blocos, past_key_values=cache, use_cache=True)
        return out.last_hidden_state[:, -1, :], out.past_key_values

    def modulos_congelados(self):
        return {"gpt_neox": self.modelo.gpt_neox}

    def descartar_cabeca(self):
        pass


def carregar_base(nome: str, dev: str):
    return BaseCALM(dev) if nome == "calm" else BasePythia(dev)


def carregar_tokenizer_base(nome: str):
    if nome == "calm":
        from calm_t6.upstream import carregar_tokenizer
        return carregar_tokenizer("m")
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(PYTHIA)


def inicio_de(nome: str) -> int:
    return BOS_LLAMA if nome == "calm" else EOT_NEOX


def alvos_de(ids):
    """ids (B, L) -> alvos (B, L/4−1, 4): alvos[:, j] = ids[:, 4(j+1):4(j+2)]."""
    b, n = ids.shape
    return ids[:, K:].reshape(b, n // K - 1, K)


@torch.no_grad()
def hash_modulos(mods: dict) -> str:
    h = hashlib.sha1()
    for nome, m in sorted(mods.items()):
        for k, v in sorted(m.state_dict().items()):
            h.update(f"{nome}.{k}".encode())
            h.update(v.detach().float().cpu().numpy().tobytes())
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------- bytes
def tabela_bytes(tok) -> np.ndarray:
    """Bytes UTF-8 de cada id (BPE byte-level: cada caractere do token = 1 byte; especiais = 0)."""
    from transformers.models.gpt2.tokenization_gpt2 import bytes_to_unicode
    inv = {c: b for b, c in bytes_to_unicode().items()}
    n = max(len(tok), max(tok.get_vocab().values()) + 1)
    t = np.zeros(n + 8, dtype=np.int32)
    especiais = set(tok.all_special_ids) | set(getattr(tok, "added_tokens_decoder", {}).keys())
    for s, i in tok.get_vocab().items():
        if i in especiais:
            continue
        t[i] = len(s) if all(c in inv for c in s) else len(s.encode("utf-8"))
    return t


# ------------------------------------------------------------------------------------------------ inédito
def sha256_arquivo(caminho) -> str:
    return hashlib.sha256(Path(caminho).read_bytes()).hexdigest()


def _campo(d: dict, *nomes, padrao=None):
    for n in nomes:
        if n in d and d[n] not in (None, ""):
            return d[n]
    return padrao


def carregar_ineditos(caminho, manifesto=None, n_ger: int = 64, por_fonte: int = 16) -> dict:
    """Lê o JSONL combinado (id, texto, fonte, data [, uso]) e confere o manifesto (sha256 do arquivo e por documento,
    quando presentes). Divide em 'geracao' (64) e 'bpb' pela regra do adendo 6."""
    caminho = Path(caminho)
    docs = []
    for l in caminho.read_text(encoding="utf-8").splitlines():
        if not l.strip():
            continue
        d = json.loads(l)
        docs.append({"id": str(_campo(d, "id", "doc_id")), "texto": _campo(d, "texto", "text", "texto_limpo"),
                     "fonte": str(_campo(d, "fonte", "source", padrao="?")), "data": str(_campo(d, "data", "date", padrao="")),
                     "uso": _campo(d, "uso", "papel", "split"), "sha256": _campo(d, "sha256")})
    sha = sha256_arquivo(caminho)
    conf = {"arquivo": caminho.name, "sha256_arquivo": sha, "n_docs": len(docs), "manifesto": None}
    man = Path(manifesto) if manifesto else caminho.parent / "manifesto.json"
    if man.exists():
        m = json.loads(man.read_text(encoding="utf-8"))
        texto_m = json.dumps(m)
        por_doc_ok = None
        docs_m = m.get("documentos") or m.get("docs") if isinstance(m, dict) else None
        if isinstance(docs_m, list) and docs_m and isinstance(docs_m[0], dict):
            mapa = {str(_campo(x, "id", "doc_id")): _campo(x, "sha256", "sha256_texto") for x in docs_m}
            ruins = [d["id"] for d in docs
                     if mapa.get(d["id"]) and mapa[d["id"]] != hashlib.sha256(d["texto"].encode("utf-8")).hexdigest()]
            por_doc_ok = {"conferidos": sum(1 for d in docs if mapa.get(d["id"])), "divergentes": ruins[:20],
                          "ok": not ruins}
        conf["manifesto"] = {"arquivo": man.name, "sha256_manifesto": sha256_arquivo(man),
                             "sha256_arquivo_citado_no_manifesto": sha in texto_m, "por_documento": por_doc_ok}
    datas = [d["data"][:10] for d in docs]
    conf["datas_ok"] = all(x >= DATA_MIN for x in datas if x) and all(datas)
    conf["data_min_encontrada"] = min(datas) if datas else None
    conf["fontes"] = {f: sum(d["fonte"] == f for d in docs) for f in sorted({d["fonte"] for d in docs})}
    ger, bpb = dividir_ineditos(docs, n_ger, por_fonte)
    conf["n_geracao"], conf["n_bpb"] = len(ger), len(bpb)
    return {"docs": docs, "geracao": ger, "bpb": bpb, "conferencia": conf}


def dividir_ineditos(docs, n_ger: int = 64, por_fonte: int = 16, semente: int = 0):
    if any(d["uso"] for d in docs):
        e_ger = lambda d: str(d["uso"]).startswith(("ger", "prompt"))  # noqa: E731
        return [d for d in docs if e_ger(d)], [d for d in docs if not e_ger(d)]
    rng = random.Random(semente)
    fontes = sorted({d["fonte"] for d in docs})
    escolhidos = []
    for f in fontes:
        ids = sorted(d["id"] for d in docs if d["fonte"] == f)
        escolhidos += rng.sample(ids, min(por_fonte, len(ids)))
    if len(escolhidos) < n_ger:
        resto = sorted(d["id"] for d in docs if d["id"] not in set(escolhidos))
        escolhidos += resto[: n_ger - len(escolhidos)]
    esc = set(escolhidos[:n_ger])
    return [d for d in docs if d["id"] in esc], [d for d in docs if d["id"] not in esc]


# ---------------------------------------------------------------------------------------------- 13-gramas
def palavras(texto: str) -> list[str]:
    return re.findall(r"\w+", texto.lower())


def hashes_13(texto: str) -> np.ndarray:
    """Hash determinístico (uint64) de cada 13-grama de palavras."""
    import zlib
    w = np.array([zlib.crc32(x.encode("utf-8")) for x in palavras(texto)], dtype=np.uint64)
    if len(w) < 13:
        return np.zeros(0, dtype=np.uint64)
    with np.errstate(over="ignore"):
        h = np.zeros(len(w) - 12, dtype=np.uint64)
        for i in range(13):
            h = h * np.uint64(1000003) + w[i:len(w) - 12 + i]
    return h


def hash_texto(texto: str) -> str:
    return hashlib.sha1(" ".join(texto.split()).encode("utf-8")).hexdigest()


def wikitext_teste() -> list[str]:
    from calm_t6.paths import WIKITEXT_TESTE
    return [json.loads(l)["text"] for l in WIKITEXT_TESTE.read_text(encoding="utf-8").splitlines() if l.strip()]


# ------------------------------------------------------------------------------------------------ texto
def truncar_bytes(texto: str, n: int, fronteira: str = "palavra") -> str:
    b = texto.encode("utf-8")
    if len(b) <= n:
        return texto
    t = b[:n].decode("utf-8", "ignore")
    if fronteira == "paragrafo" and "\n" in t[len(t) // 2:]:
        return t[: t.rfind("\n")].rstrip()
    i = t.rfind(" ")
    return t[:i] if i > 0 else t


def segmentos_wikitext(docs: list[str], max_bytes: int = 6000) -> list[tuple[int, str]]:
    """(doc, segmento) cortando nas quebras de linha, cada segmento ≤ max_bytes."""
    out = []
    for i, d in enumerate(docs):
        atual = ""
        for linha in d.split("\n"):
            cand = atual + linha + "\n"
            if len(cand.encode("utf-8")) > max_bytes and atual.strip():
                out.append((i, atual))
                atual = linha + "\n"
            else:
                atual = cand
            while len(atual.encode("utf-8")) > max_bytes:
                corte = truncar_bytes(atual, max_bytes)
                out.append((i, corte))
                atual = atual[len(corte):]
        if len(atual.strip().encode("utf-8")) > 200:
            out.append((i, atual))
    return out


def normalizar_texto(s: str) -> str:
    s = s.replace(" @-@ ", "-").replace(" @,@ ", ",").replace(" @.@ ", ".")
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n\s*\n+", "\n\n", s)
    return s.strip()


# --------------------------------------------------------------------------------------------- estatística
def bootstrap_razoes(num: dict, den: dict, n: int = 5000, semente: int = 0) -> dict:
    """num/den: {nome: array por documento} (bits, bytes). Devolve BPB por modelo com IC e a função de razão."""
    rng = np.random.default_rng(semente)
    nomes = list(num)
    m = len(next(iter(num.values())))
    idx = rng.integers(0, m, size=(n, m))
    bpb = {k: float(num[k].sum() / den[k].sum()) for k in nomes}
    reams = {k: num[k][idx].sum(1) / den[k][idx].sum(1) for k in nomes}
    ic = {k: [float(np.percentile(reams[k], 2.5)), float(np.percentile(reams[k], 97.5))] for k in nomes}
    return bpb, ic, reams


def ic_razao(reams, a, b, bpb):
    r = reams[a] / reams[b]
    return {"valor": bpb[a] / bpb[b], "ic95": [float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))]}


def metadados(descricao: str, **extra):
    try:
        from calm_t6.registro import metadados as md
        return md(descricao, **extra)
    except Exception as e:  # noqa: BLE001
        return {"descricao": descricao, "erro_metadados": repr(e), **extra}


def salvar_json(caminho, obj):
    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    tmp = caminho.with_suffix(caminho.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=_conv), encoding="utf-8")
    tmp.replace(caminho)


def _conv(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def log(*a):
    print(*a, flush=True, file=sys.stdout)
