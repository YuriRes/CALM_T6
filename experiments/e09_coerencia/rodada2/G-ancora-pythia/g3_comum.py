"""G3 (rodada 1 do laço): generate instrumentado do CALM, com ganchos por passo.

Cópia idêntica em cada pasta do grupo G3 (experimentos/_laco/rodada1/<id>/g3_comum.py), para que cada
experimento seja autocontido. Não altera nada do CALM_T6: usa só calm_t6 (upstream, temperatura,
registro) e o código oficial em external/calm.

O laço `gerar_lote` reproduz o generate() oficial (CALM.generate em external/calm/models/modeling_calm.py):
cache KV, um vetor por passo, prompt com comprimento múltiplo de K. A diferença é que o passo de
amostragem é uma função `passo_fn(h, ids_ate_agora, passo) -> (blocos (B, K), infos por linha)`, o que
permite trocar o filtro de candidatos, a regra de escolha e a regra de decodificação, e registrar os ids
por bloco. Não há corte por EOS durante a geração (como o oficial faz preenchendo com pad); o texto é
cortado no primeiro EOS ao decodificar.

A regra oficial de temperatura é `calm_t6.temperatura.escolher_com_temperatura` (algoritmo 2 do paper).
As amostras da cabeça são sorteadas em pedaços de 1250, como no E8 (só muda a ordem de consumo do RNG).
"""

from __future__ import annotations

import json
import math
import random
import re
import time
from collections import Counter

import numpy as np
import torch

from calm_t6.paths import WIKITEXT_TESTE
from calm_t6.temperatura import escolher_com_temperatura

PROMPTS_LIVRES = [   # os mesmos do E1c/E8
    "Supervised learning is the machine learning task of",
    "The city of Goiânia, in central Brazil, is known for",
]
PALAVRAS_POR_PROMPT = 60
N_WIKITEXT = 3


# ----------------------------------------------------------------------------------------------- dados
def documentos() -> list[str]:
    return [json.loads(l)["text"] for l in WIKITEXT_TESTE.read_text(encoding="utf-8").splitlines()]


def indices_docs_e8(n: int = N_WIKITEXT) -> list[int]:
    total = len(documentos())
    return list(range(0, total, max(1, total // n)))[:n]


def prompts_e8() -> list[tuple[str, str]]:
    """(origem, texto) dos 5 prompts do E8: 3 começos do WikiText-103 teste (crus) + 2 livres."""
    docs = documentos()
    wiki = [" ".join(docs[i].split()[:PALAVRAS_POR_PROMPT]) for i in indices_docs_e8()]
    return [("WikiText-103 (teste)", p) for p in wiki] + [("prompt livre", p) for p in PROMPTS_LIVRES]


def prompts_4() -> list[tuple[str, str]]:
    """Os 4 prompts do grupo G3: os 3 do WikiText + o 1º livre."""
    return prompts_e8()[:4]


def ids_cortados(tokenizer, texto: str, k: int = 4, bos: bool = False) -> list[int]:
    """Tokeniza sem tokens especiais (como o E8) e corta o fim até múltiplo de K. bos=True põe BOS na frente."""
    ids = tokenizer(texto, add_special_tokens=False).input_ids
    if bos:
        ids = [tokenizer.bos_token_id] + ids
    return ids[: len(ids) - len(ids) % k]


def detok_wikitext(texto: str) -> str:
    """Desfaz a tokenização do WikiText-103 e restaura títulos e parágrafos.

    ' @-@ ' -> '-', ' @,@ ' -> ',', ' @.@ ' -> '.', pontuação colada, aspas, "'s", "n't";
    '= Título =' -> 'Título' + linha em branco; '= = Seção = =' -> linha em branco + 'Seção' + linha em branco;
    parágrafos (linhas do original) separados por linha em branco.
    """
    linhas = [l.strip() for l in texto.split("\n")]
    blocos = []
    for l in linhas:
        if not l:
            continue
        m = re.fullmatch(r"(=+) (.+?) \1", l)
        if m:
            blocos.append(_detok_linha(m.group(2)))
        else:
            blocos.append(_detok_linha(l))
    return "\n\n".join(blocos)


def _detok_linha(s: str) -> str:
    s = s.replace(" @-@ ", "-").replace(" @,@ ", ",").replace(" @.@ ", ".")
    s = re.sub(r" ([.,;:!?%])", r"\1", s)
    s = re.sub(r" (['’](s|re|ve|d|ll|m)\b)", r"\1", s)
    s = s.replace(" n't", "n't")
    s = re.sub(r"\( ", "(", s)
    s = re.sub(r" \)", ")", s)
    s = re.sub(r'" ([^"]*?) "', r'"\1"', s)
    s = re.sub(r"\$ (\d)", r"$\1", s)
    return re.sub(r"  +", " ", s).strip()


# ----------------------------------------------------------------------------------------- amostragem
@torch.no_grad()
def amostrar_z(modelo, h: torch.Tensor, n: int, pedaco: int = 1250) -> torch.Tensor:
    """h (B, H) -> z (B, n, D): n amostras da cabeça oficial por linha (em pedaços, como calm_t6)."""
    partes = []
    for inicio in range(0, n, pedaco):
        m = min(pedaco, n - inicio)
        partes.append(modelo.generative_head.sample(h.unsqueeze(1).repeat(1, m, 1)))
    return torch.cat(partes, dim=1)


@torch.no_grad()
def decodificar(ae, z: torch.Tensor, pedaco: int = 256, top2: bool = False) -> dict:
    """z (M, D) -> {'argmax': (M, K)} e, com top2, 'segundo' (M, K), 'p1', 'p2' (M, K) (probabilidades)."""
    k = ae.patch_size
    am, sg, p1, p2 = [], [], [], []
    for i in range(0, z.shape[0], pedaco):
        logits = ae.decoder(latent_states=z[i:i + pedaco].unsqueeze(0))[0]          # (m*K, V)
        if not top2:
            am.append(logits.argmax(-1).reshape(-1, k))
            continue
        lf = logits.float()
        lse = torch.logsumexp(lf, dim=-1)
        top = lf.topk(2, dim=-1)
        am.append(top.indices[:, 0].reshape(-1, k))
        sg.append(top.indices[:, 1].reshape(-1, k))
        p1.append(torch.exp(top.values[:, 0] - lse).reshape(-1, k))
        p2.append(torch.exp(top.values[:, 1] - lse).reshape(-1, k))
        del lf, lse, top
    saida = {"argmax": torch.cat(am)}
    if top2:
        saida.update(segundo=torch.cat(sg), p1=torch.cat(p1), p2=torch.cat(p2))
    return saida


def escolher_oficial(blocos: list[tuple], inv_temp: int) -> tuple[tuple, dict]:
    """A regra oficial (calm_t6). Com inv_temp = 1, devolve o primeiro bloco (uma amostra, como o oficial)."""
    if inv_temp == 1:
        return blocos[0], {}
    return escolher_com_temperatura(blocos, inv_temp)


def resumo_contagem(blocos: list[tuple]) -> dict:
    c = Counter(blocos)
    maior = max(c.values())
    return {"fracao_bloco_mais_votado": maior / len(blocos), "maior_contagem": maior, "blocos_distintos": len(c)}


@torch.no_grad()
def gerar_lote(modelo, prompt_ids: list[int], continuacoes: int, novos_tokens: int, passo_fn, device: str,
               autocast: bool = True) -> tuple[list[list[int]], list[list[dict]], float]:
    """Generate instrumentado. Devolve (tokens novos por linha, infos[passo][linha], segundos)."""
    k = modelo.patch_size
    if len(prompt_ids) % k:
        raise ValueError("prompt precisa ter comprimento múltiplo de K")
    ids = torch.tensor([prompt_ids] * continuacoes, dtype=torch.long, device=device)
    b = ids.shape[0]
    past, atual, registros = None, ids, []
    ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if (autocast and device == "cuda") \
        else torch.autocast(device_type="cpu", enabled=False)
    sincronizar(device)
    t0 = time.time()
    with ctx:
        for passo in range(novos_tokens // k):
            emb = modelo.transformer.embed_tokens(atual).reshape(b, atual.shape[1] // k, -1)
            emb = modelo.embed_proj(emb)
            out = modelo.transformer(inputs_embeds=emb, past_key_values=past, use_cache=True)
            past = out.past_key_values
            h = out[0][:, -1, :]
            blocos, infos = passo_fn(h, ids, passo)
            blocos = blocos.to(device=device, dtype=torch.long)
            ids = torch.cat([ids, blocos], dim=1)
            atual = blocos
            registros.append(infos)
    sincronizar(device)
    novos = ids[:, len(prompt_ids):].tolist()
    return novos, registros, time.time() - t0


def sincronizar(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()


# -------------------------------------------------------------------------------------------- métricas
def texto_de(tokenizer, tokens: list[int]) -> str:
    eos = tokenizer.eos_token_id
    if eos in tokens:
        tokens = tokens[: tokens.index(eos)]
    return tokenizer.decode(tokens, skip_special_tokens=True)


def repeticao_4gramas(tokens: list[int]) -> float:
    vistos, repetidos, total = set(), 0, 0
    for i in range(len(tokens) - 3):
        g = tuple(tokens[i:i + 4])
        repetidos += g in vistos
        vistos.add(g)
        total += 1
    return repetidos / max(total, 1)


def primeiro_4grama_repetido_bloco(tokens: list[int], k: int = 4) -> int:
    """Bloco (índice i // K) onde começa a 1ª repetição de um 4-grama; len // K se não há (censurado)."""
    vistos = set()
    for i in range(len(tokens) - 3):
        g = tuple(tokens[i:i + 4])
        if g in vistos:
            return i // k
        vistos.add(g)
    return len(tokens) // k


def distinct_2(listas: list[list[int]]) -> float:
    bigramas = [tuple(t[i:i + 2]) for t in listas for i in range(len(t) - 1)]
    return len(set(bigramas)) / max(len(bigramas), 1)


def the_the_por_100(texto: str) -> float:
    return 100 * len(re.findall(r"\bthe the\b", texto, re.I)) / max(len(texto.split()), 1)


def duplicacoes_por_posicao(tokens: list[int], ultimo_prompt: int | None, tokenizer=None) -> dict:
    """Duplicações adjacentes t[i] == t[i-1] contadas pela posição de t[i] no bloco (i % 4; 0 = fronteira).

    tokens começa num início de bloco (o prompt tem comprimento múltiplo de K). 'alfa' conta só tokens
    alfabéticos (como o N0 de fronteira); 'the' só o token ' the'.
    """
    seq = ([ultimo_prompt] if ultimo_prompt is not None else []) + tokens
    off = 1 if ultimo_prompt is not None else 0
    todas, alfa, the = [0] * 4, [0] * 4, [0] * 4
    the_id = tokenizer(" the", add_special_tokens=False).input_ids[0] if tokenizer is not None else None
    for j in range(1, len(seq)):
        if seq[j] == seq[j - 1]:
            pos = (j - off) % 4
            todas[pos] += 1
            if tokenizer is not None:
                if tokenizer.decode([seq[j]]).strip().isalpha():
                    alfa[pos] += 1
                if seq[j] == the_id:
                    the[pos] += 1
    return {"todas": todas, "alfa": alfa, "the": the}


@torch.no_grad()
def carregar_juiz(device: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained("gpt2")
    juiz = AutoModelForCausalLM.from_pretrained("gpt2").to(device).eval()
    return juiz, tok


@torch.no_grad()
def perplexidade(juiz, tok_juiz, prompt: str, continuacao: str, device: str) -> float:
    """ppl GPT-2 dos tokens novos, condicionada ao prompt (igual ao E8). Prompt longo é cortado à esquerda."""
    if not continuacao.strip():
        return float("nan")
    p = tok_juiz(prompt).input_ids
    c = tok_juiz(continuacao).input_ids
    p = p[-(1024 - len(c)):] if len(p) + len(c) > 1024 else p
    ids = torch.tensor([p + c], device=device)
    rotulos = ids.clone()
    rotulos[:, :len(p)] = -100
    return float(torch.exp(juiz(ids, labels=rotulos).loss))


def preencher_ppl(geracoes: list[dict], device: str, chave_prompt: str = "prompt_texto") -> dict:
    juiz, tok = carregar_juiz(device)
    for g in geracoes:
        g["ppl_gpt2"] = perplexidade(juiz, tok, g[chave_prompt], g["texto"], device)
    info = {"nome": "gpt2", "commit_hf": getattr(juiz.config, "_commit_hash", None)}
    del juiz
    return info


# ------------------------------------------------------------------------------------------ estatística
def bootstrap_media(valores, n: int = 5000, semente: int = 0) -> dict:
    v = np.asarray([x for x in valores if x == x], dtype=float)
    if len(v) == 0:
        return {"media": None, "ic95": [None, None], "n": 0}
    rng = np.random.default_rng(semente)
    medias = v[rng.integers(0, len(v), size=(n, len(v)))].mean(axis=1)
    return {"media": float(v.mean()), "ic95": [float(np.percentile(medias, 2.5)), float(np.percentile(medias, 97.5))],
            "n": int(len(v))}


def bootstrap_grupos(grupos: dict, n: int = 5000, semente: int = 0) -> dict:
    """Bootstrap por grupo (cluster): grupos = {chave: [valores]}; reamostra grupos e faz a média de tudo."""
    chaves = [c for c, v in grupos.items() if len(v)]
    if not chaves:
        return {"media": None, "ic95": [None, None], "n_grupos": 0}
    arr = [np.asarray(grupos[c], dtype=float) for c in chaves]
    rng = np.random.default_rng(semente)
    medias = []
    for _ in range(n):
        idx = rng.integers(0, len(arr), size=len(arr))
        medias.append(np.concatenate([arr[i] for i in idx]).mean())
    tudo = np.concatenate(arr)
    return {"media": float(tudo.mean()), "ic95": [float(np.percentile(medias, 2.5)), float(np.percentile(medias, 97.5))],
            "n_grupos": len(arr), "n": int(len(tudo))}


def ic_binomial(sucessos: int, total: int) -> list:
    """Wilson 95%."""
    if total == 0:
        return [None, None]
    z, p = 1.96, sucessos / total
    centro = (p + z * z / (2 * total)) / (1 + z * z / total)
    meia = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / (1 + z * z / total)
    return [centro - meia, centro + meia]


def diferencas_pareadas(geracoes: list[dict], metrica: str, cond_a: str, cond_b: str,
                        chave=("prompt_id", "semente", "continuacao"), grupo="prompt_id") -> dict:
    """Diferença a − b pareada por (prompt, semente, continuação), IC por bootstrap de prompts (cluster)."""
    idx = {}
    for g in geracoes:
        idx[(g["condicao"],) + tuple(g[c] for c in chave)] = g
    grupos = {}
    for (cond, *resto), g in idx.items():
        if cond != cond_a:
            continue
        outro = idx.get((cond_b, *resto))
        if outro is None or g.get(metrica) is None or outro.get(metrica) is None:
            continue
        grupos.setdefault(g[grupo], []).append(g[metrica] - outro[metrica])
    planos = [x for v in grupos.values() for x in v]
    return {"a": cond_a, "b": cond_b, "metrica": metrica, "por_geracao": bootstrap_media(planos),
            "por_prompt_cluster": bootstrap_grupos(grupos)}


def pares_para_juiz(geracoes: list[dict], cond_a: str, cond_b: str, semente_embaralhar: int = 1234,
                    chave=("prompt_id", "semente", "continuacao"), campo_texto: str = "texto_juiz") -> list[dict]:
    """Pares cegos (A/B em ordem aleatória) para o workflow de julgamento. 'gabarito' diz qual é qual."""
    rng = random.Random(semente_embaralhar)
    idx = {(g["condicao"],) + tuple(g[c] for c in chave): g for g in geracoes}
    pares = []
    for (cond, *resto), g in idx.items():
        if cond != cond_a or (cond_b, *resto) not in idx:
            continue
        o = idx[(cond_b, *resto)]
        trocar = rng.random() < 0.5
        x, y = (o, g) if trocar else (g, o)
        pares.append({"par_id": f"{cond_a}|{cond_b}|" + "|".join(map(str, resto)),
                      "prompt": g.get("prompt_juiz", g.get("prompt_texto")),
                      "texto_A": x.get(campo_texto, x["texto"]), "texto_B": y.get(campo_texto, y["texto"]),
                      "gabarito": {"A": x["condicao"], "B": y["condicao"]}})
    return pares


def resumir_condicoes(geracoes: list[dict], passos: list[dict], condicoes: list[str]) -> dict:
    """Médias por condição (geração e passo) e dp entre sementes."""
    saida = {}
    for c in condicoes:
        gs = [g for g in geracoes if g["condicao"] == c]
        if not gs:
            continue
        r = {"n_geracoes": len(gs)}
        for m in ("repeticao_4gramas", "the_the_por_100_palavras", "primeiro_4grama_repetido_bloco",
                  "tokens_por_segundo", "segundos_por_token"):
            vals = [g[m] for g in gs if m in g]
            if vals:
                r[m] = float(np.mean(vals))
        if all("ppl_gpt2" in g for g in gs):
            r["ppl_gpt2_geometrica"] = float(np.exp(np.nanmean([np.log(g["ppl_gpt2"]) for g in gs])))
        grupos = {}
        for g in gs:
            grupos.setdefault((g["prompt_id"], g["semente"]), []).append(g["tokens"])
        r["distinct_2"] = float(np.mean([distinct_2(v) for v in grupos.values()]))
        ps = [p for p in passos if p["condicao"] == c]
        if ps:
            r["passos"] = len(ps)
            for m in ("fallback_total", "fracao_bloco_mais_votado", "blocos_distintos", "maior_contagem"):
                vals = [p[m] for p in ps if m in p]
                if vals:
                    r[m + ("_mediana" if m.startswith("fracao") or m == "maior_contagem" else "_media")] = \
                        float(np.median(vals) if (m.startswith("fracao") or m == "maior_contagem") else np.mean(vals))
        saida[c] = r
    return saida


def registrar_geracoes(tokenizer, novos, registros, segundos, base: dict, prompt_ids: list[int],
                       geracoes: list, passos: list, k: int = 4) -> None:
    """Converte a saída de gerar_lote em registros de geração (com ids por bloco) e de passo."""
    for j, toks in enumerate(novos):
        txt = texto_de(tokenizer, toks)
        geracoes.append({**base, "continuacao": j, "tokens": toks,
                         "blocos": [toks[i:i + k] for i in range(0, len(toks), k)], "texto": txt,
                         "segundos_lote": segundos, "tokens_por_segundo": len(novos) * len(toks) / segundos,
                         "segundos_por_token": segundos / max(len(toks), 1),
                         "repeticao_4gramas": repeticao_4gramas(toks),
                         "primeiro_4grama_repetido_bloco": primeiro_4grama_repetido_bloco(toks, k),
                         "the_the_por_100_palavras": the_the_por_100(txt),
                         "duplicacoes": duplicacoes_por_posicao(toks, prompt_ids[-1] if prompt_ids else None,
                                                                tokenizer)})
    for p, infos in enumerate(registros):
        for j, info in enumerate(infos):
            if info:
                passos.append({**{c: base[c] for c in ("condicao", "prompt_id", "semente")}, "continuacao": j,
                               "passo": p, **info})


def fazer_passo_oficial(modelo, inv_temp: int, n: int, pedaco_cabeca: int = 1250, pedaco_dec: int = 256):
    """passo_fn com a regra oficial (T = 1/inv_temp, N = n; inv_temp = 1 usa 1 amostra)."""
    n_efetivo = 1 if inv_temp == 1 else n

    def passo(h, ids, p):
        z = amostrar_z(modelo, h, n_efetivo, pedaco_cabeca)
        b = z.shape[0]
        blocos = decodificar(modelo.ae_model, z.reshape(b * n_efetivo, -1), pedaco_dec)["argmax"]
        escolhidos, infos = [], []
        for linha in blocos.reshape(b, n_efetivo, -1).tolist():
            bloco, info = escolher_oficial([tuple(x) for x in linha], inv_temp)
            escolhidos.append(bloco)
            infos.append(info)
        return torch.tensor(escolhidos), infos
    return passo


def mediana_por_geracao(geracoes: list[dict], passos: list[dict], campo: str = "fracao_bloco_mais_votado") -> None:
    """Acrescenta a cada geração a mediana (sobre passos) de `campo` e o log dela."""
    idx = {}
    for p in passos:
        if campo in p:
            idx.setdefault((p["condicao"], p["prompt_id"], p["semente"], p["continuacao"]), []).append(p[campo])
    for g in geracoes:
        v = idx.get((g["condicao"], g["prompt_id"], g["semente"], g["continuacao"]))
        if v:
            g[campo + "_mediana"] = float(np.median(v))
            g["log_" + campo + "_mediana"] = float(np.log(np.median(v)))
            g[campo + "_media"] = float(np.mean(v))


def dispositivo() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


# ------------------------------------------------------------------------------- calibração (posterior)
@torch.no_grad()
def blocos_humanos(tokenizer, n_blocos: int = 4000, k: int = 4, excluir: tuple = ()) -> torch.Tensor:
    """Blocos de K tokens de documentos do WikiText-103 teste (crus, um a cada 7 blocos), fora de `excluir`."""
    docs = documentos()
    saida = []
    for i, d in enumerate(docs):
        if i in excluir:
            continue
        ids = tokenizer(" ".join(d.split()), add_special_tokens=False).input_ids
        ids = ids[: len(ids) - len(ids) % k]
        saida.extend(ids[j:j + k] for j in range(0, len(ids), 7 * k))
        if len(saida) >= n_blocos:
            break
    return torch.tensor(saida[:n_blocos], dtype=torch.long)


@torch.no_grad()
def posterior(ae, blocos: torch.Tensor, pedaco: int = 1024) -> tuple[torch.Tensor, torch.Tensor]:
    """blocos (M, K) -> mu, sigma (M, D) do encoder (fp32)."""
    mus, sigmas = [], []
    with torch.autocast(device_type=blocos.device.type, enabled=False):
        for i in range(0, blocos.shape[0], pedaco):
            mus_i, sig_i = _posterior_pedaco(ae, blocos[i:i + pedaco])
            mus.append(mus_i)
            sigmas.append(sig_i)
    return torch.cat(mus), torch.cat(sigmas)


def _posterior_pedaco(ae, blocos):
    lat = ae.encoder(input_ids=blocos).float()                           # (m, 1, 2D)
    mu, log_std = torch.chunk(lat.squeeze(1), 2, dim=-1)
    return mu, torch.exp(log_std)


@torch.no_grad()
def r_ciclo(ae, z: torch.Tensor, tokens: torch.Tensor | None = None, pedaco: int = 1024) -> torch.Tensor:
    """r = ||(z − mu_enc(dec(z))) / sigma_enc(dec(z))||. tokens = dec(z) por argmax, se já calculado."""
    if tokens is None:
        tokens = decodificar(ae, z)["argmax"]
    mu, sigma = posterior(ae, tokens, pedaco)
    return torch.linalg.norm((z.float() - mu) / sigma, dim=-1)
