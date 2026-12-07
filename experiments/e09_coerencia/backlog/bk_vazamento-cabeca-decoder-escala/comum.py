"""Peças comuns do G1 da rodada 5 (cópia idêntica em r5_B-cabeca-vs-decoder e r5_B-decodificacao-conjunta).

- `posicoes_60(tl)`: as 60 posições abertas do controle de métrica do r4_C-vazamento-reverso (mesma regra do
  `_validacao_metrica/controle.py`: abertas com cauda válida, `default_rng(1).choice(·, 60)`), conferidas contra o
  `controle.json` salvo.
- `amostras_r4(...)`: as 64 amostras da cabeça do r4_C (ruído uniforme do gerador cuda semeado em 7000 + doc, com a forma
  (nº de posições do doc entre as 500, 64, noise)); conferência contra os blocos do M salvos pela Spark.
- `codificar`, `decodificar`, `logits_dec`, `amostrar_cabeca`, `Pontuador` (Pythia-1b via `pontuar.pontuar_blocos`), OOV e bootstrap.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import torch

AQUI = Path(__file__).resolve().parent
LACO = AQUI.parents[1]
EXP = LACO.parent
sys.path.insert(0, str(AQUI))
from amostrador_lm import preparar_cauda  # noqa: E402
from posicoes_c import carregar_conferido  # noqa: E402

CONTROLE_R4 = LACO / "rodada4/r4_C-vazamento-reverso/_validacao_metrica/controle.json"
CALM_R4 = EXP / "_spark/calm-fila/r4_C-vazamento-reverso_calm.json"
PALAVRA = re.compile(r"[A-Za-z]+")
ESP = 128000


def posicoes_todas(tl):
    itens, h_pos = carregar_conferido(tl)
    pos = []
    for it in itens:
        ids = it["ids"]
        dec = lambda k, ids=ids: tl.decode(ids[:k], skip_special_tokens=True, clean_up_tokenization_spaces=False)
        for j, est in zip(it["posicoes"], it["estratos"]):
            pos.append({"doc": it["doc"], "j": j, "estrato": est, "ids_doc": ids, "dec": dec,
                        "y": list(ids[4 * j:4 * j + 4]), "js_doc": it["posicoes"]})
    return pos, h_pos


def posicoes_60(tl, n=60):
    pos, h_pos = posicoes_todas(tl)
    ab = []
    for p in pos:
        if p["estrato"] != "aberta":
            continue
        cauda, _ = preparar_cauda(tl, p["ids_doc"][:4 * p["j"]], p["dec"])
        if cauda is None:
            continue
        ab.append(p)
    rng = np.random.default_rng(1)
    sel = [ab[i] for i in sorted(rng.choice(len(ab), n, replace=False))]
    conf = None
    if CONTROLE_R4.exists() and n == 60:
        ref = [(o["doc"], o["j"]) for o in json.load(open(CONTROLE_R4))]
        conf = ref == [(p["doc"], p["j"]) for p in sel]
        if not conf:
            raise SystemExit("as 60 posições não batem com o controle.json do r4_C")
    for p in sel:
        p["ctx"] = p["dec"](4 * p["j"])
    return sel, pos, h_pos, conf


def posicoes_cobertura(pos, n=60, semente=2):
    """n posições dos estratos intermediário + topo (onde a cobertura n=128 não é ~0)."""
    cand = [p for p in pos if p["estrato"] != "aberta"]
    rng = np.random.default_rng(semente)
    sel = [cand[i] for i in sorted(rng.choice(len(cand), n, replace=False))]
    for p in sel:
        p["ctx"] = p["dec"](4 * p["j"])
    return sel


@torch.no_grad()
def amostrar_cabeca(cab, h, ruido, pedaco=8):
    """Igual a MLPGenerator.sample com ruído dado. h (P, H), ruido (P, n, noise) -> (P, n, D)."""
    saidas = []
    for i in range(0, h.shape[0], pedaco):
        ne = cab.norm_noise(cab.noise_embd(ruido[i:i + pedaco]))
        hs = cab.norm_hidden(cab.hidden_embd(h[i:i + pedaco])).unsqueeze(1).expand(-1, ruido.shape[1], -1)
        for bloco in cab.mlp_blocks:
            ne = bloco(ne, hs)
        saidas.append(cab.final_layer(ne))
    return torch.cat(saidas).float()


@torch.no_grad()
def h_por_doc(modelo, docs_ids, dev):
    from calm_t6.brier import estados_ocultos
    return {d: estados_ocultos(modelo, torch.tensor([ids], device=dev))[0].float() for d, ids in docs_ids.items()}


@torch.no_grad()
def amostras_r4(cab, H, sel, dev, n=64):
    """As 64 amostras do r4_C para cada posição de `sel` (reproduz o ruído por doc)."""
    out = {}
    por_doc = {}
    for p in sel:
        por_doc.setdefault(p["doc"], (p["js_doc"], []))[1].append(p["j"])
    for d, (js_doc, js) in por_doc.items():
        g = torch.Generator(device=dev).manual_seed(7000 + d)
        ruido = torch.rand((len(js_doc), n, cab.noise_size), generator=g, device=dev) - 0.5
        rows = [js_doc.index(j) for j in js]
        X = amostrar_cabeca(cab, H[d][[j - 1 for j in js]], ruido[rows])
        for j, x in zip(js, X):
            out[(d, j)] = x
    return out


def blocos_r4_m():
    if not CALM_R4.exists():
        return None
    C = json.load(open(CALM_R4))
    return {(l["doc"], l["j"]): l["blocos"] for l in C["resultado"]["m"]}


@torch.no_grad()
def codificar(ae, blocos, dev, pedaco=8192):
    """blocos: tensor/lista (N, 4) -> (mu, log_sigma) (N, D) fp32 no dev. Encoder em eval fp32 (r5_C-alvo-modo-treino: nulo)."""
    b = torch.as_tensor(blocos, device=dev).long()
    mus, lss = [], []
    for i in range(0, len(b), pedaco):
        lat = ae.encoder(input_ids=b[i:i + pedaco].reshape(1, -1))[0].float()
        m, ls = torch.chunk(lat, 2, dim=-1)
        mus.append(m); lss.append(ls)
    return torch.cat(mus), torch.cat(lss)


@torch.no_grad()
def logits_dec(ae, z):
    return ae.decoder(latent_states=z.unsqueeze(0))[0].reshape(z.shape[0], 4, -1).float()


@torch.no_grad()
def decodificar(ae, z, pedaco=1024):
    out = []
    for i in range(0, len(z), pedaco):
        out.append(logits_dec(ae, z[i:i + pedaco]).argmax(-1))
    return torch.cat(out) if out else torch.zeros((0, 4), dtype=torch.long, device=z.device)


def lexico():
    lex = set()
    try:
        lex |= {w.strip().lower() for w in open("/usr/share/dict/american-english", encoding="utf-8", errors="ignore")}
    except OSError:
        pass
    from calm_t6.paths import WIKITEXT_TESTE
    for l in WIKITEXT_TESTE.read_text(encoding="utf-8").splitlines():
        lex |= {w.lower() for w in PALAVRA.findall(json.loads(l)["text"])}
    return lex


def palavras_completas(ctx_texto, txt):
    ws = [(m.start(), m.end(), m.group()) for m in PALAVRA.finditer(txt)]
    if ws and ws[0][0] == 0 and ctx_texto and ctx_texto[-1].isalpha():
        ws = ws[1:]
    if ws and ws[-1][1] == len(txt):
        ws = ws[:-1]
    return [w for _, _, w in ws]


class Pontuador:
    """Pythia-1b (fp16) com o pontuar_blocos validado do r4_C. Cache por (posição, texto)."""

    def __init__(self, dev):
        from amostrador_lm import AmostradorLM
        self.sc = AmostradorLM("EleutherAI/pythia-1b", dev)
        self.val = self.sc.validar_neox("The quick brown fox jumps over the lazy dog. It was", [257, 1077, 285, 13])

    def pontuar(self, tl, ctx, bracos):
        """bracos: {nome: lista de blocos (4 ids)} -> {nome: dict(lp=[...] (None p/ inválido), ntok=[...], txt=[...])}."""
        from pontuar import pontuar_blocos
        txts = {}
        for nome, bl in bracos.items():
            t = []
            for b in bl:
                b = [int(x) for x in b]
                if any(x >= ESP for x in b):
                    t.append(None); continue
                s = tl.decode(b, clean_up_tokenization_spaces=False)
                t.append(s if s.strip() else None)
            txts[nome] = t
        unicos = list(dict.fromkeys(s for t in txts.values() for s in t if s is not None))
        lps, toks = pontuar_blocos(self.sc, ctx, unicos) if unicos else ([], [])
        mapa = {s: (lp, len(tk)) for s, lp, tk in zip(unicos, lps, toks)}
        return {nome: {"lp": [mapa[s][0] if s is not None else None for s in t],
                       "ntok": [mapa[s][1] if s is not None else None for s in t], "txt": t} for nome, t in txts.items()}


def boot_docs(docs, B=5000, semente=0):
    docs = np.asarray(docs)
    ud = np.unique(docs)
    idx = {d: np.where(docs == d)[0] for d in ud}
    rng = np.random.default_rng(semente)
    pesos = []
    for _ in range(B):
        w = np.zeros(len(docs))
        for d, c in zip(*np.unique(rng.choice(ud, len(ud)), return_counts=True)):
            w[idx[d]] = c
        pesos.append(w)
    pesos = np.array(pesos)

    def media(v):
        v = np.asarray(v, float)
        ok = np.isfinite(v).astype(float)
        vv = np.nan_to_num(v)
        f = lambda w: (w * ok * vv).sum() / max((w * ok).sum(), 1e-12)
        reps = np.array([f(w) for w in pesos])
        return {"ponto": float(f(np.ones(len(docs)))), "ic95": [float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5))],
                "mediana": float(np.nanmedian(v)) if ok.any() else None, "n": int(ok.sum())}

    def razao(a, b):
        a, b = np.asarray(a, float), np.asarray(b, float)
        f = lambda w: (w * a).sum() / max((w * b).sum(), 1e-12)
        reps = np.array([f(w) for w in pesos])
        return {"ponto": float(f(np.ones(len(docs)))), "ic95": [float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5))]}

    def mediana(v):
        v = np.asarray(v, float)
        reps = []
        for w in pesos[:2000]:
            reps.append(np.median(np.repeat(v, w.astype(int))))
        return {"ponto": float(np.median(v)), "ic95": [float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5))]}
    return media, razao, mediana


def rep4(t):
    w = [x.lower() for x in t.split()]
    vistos, rep, tot = set(), 0, 0
    for i in range(len(w) - 3):
        g = tuple(w[i:i + 4]); rep += g in vistos; vistos.add(g); tot += 1
    return rep / max(tot, 1)
