"""Regras para escolher o próximo bloco de K tokens ao gerar texto com o CALM (E5).

O laço `gerar` faz a mesma conta do generate() oficial (modeling_calm.py): prompt em blocos de K,
cache de atenção, estado oculto do último bloco, cabeça geradora, decodificação por argmax. Só a
REGRA que escolhe o bloco muda. Com as regras "amostra" e "lote", o resultado é idêntico ao oficial
com a mesma semente (conferido por experiments/e05_amostragem/gerar.py --conferir).

Regras (Bishop §12.3.2, "Sampling strategies", adaptadas a um modelo sem softmax):
  amostra  uma amostra da cabeça por passo: T = 1 (oficial).
  lote     a aproximação oficial da temperatura T = 1/n: N amostras; entre os blocos que se
           repetem >= n vezes, escolhe com peso C(contagem, n); se nenhum, tenta n − 1, …, 1.
  prefixo  NOVA. As N amostras estimam, token a token, p(x_i | x_<i) pelas contagens entre as
           amostras que concordam com o prefixo já escolhido. Sobre essa estimativa aplica
           temperatura (mesmo peso C(contagem, n)), busca gulosa ou top-p, como um LM comum faz
           com o softmax (eq. 12.35). O bloco final é sempre uma das amostras.
  medoide  a amostra z com a menor soma de distâncias às outras: a mais "central" do lote.
  media    decodifica a MÉDIA das N amostras. Controle negativo: é a previsão que a perda
           quadrática daria (§4.2), e a média de modos cai entre eles (§6.5).
Em todas, `alfa` multiplica o ruído uniforme da cabeça: 1 é o oficial, 0 torna a cabeça
determinística (análogo ao "truque de truncamento" dos GANs).
"""

from __future__ import annotations

import math
import random
import time
from collections import Counter
from dataclasses import asdict, dataclass

import torch

from .brier import decodificar_argmax


@dataclass(frozen=True)
class Metodo:
    nome: str                      # identificador curto (chave nos JSONs)
    rotulo: str                    # nome para tabelas e figuras
    regra: str                     # amostra | lote | prefixo | medoide | media
    n_amostras: int = 1            # N amostras da cabeça por passo
    inv_temp: int | None = None    # n em T = 1/n (lote e prefixo); None no prefixo = guloso ou top-p
    top_p: float | None = None     # só no prefixo
    alfa: float = 1.0              # escala do ruído da cabeça

    def como_dict(self) -> dict:
        return asdict(self)


METODOS = [
    Metodo("t1", "T = 1 (oficial)", "amostra"),
    Metodo("lote_t2_n200", "lote oficial, T = 1/2, N = 200", "lote", 200, inv_temp=2),
    Metodo("lote_t2_n1000", "lote oficial, T = 1/2, N = 1000", "lote", 1000, inv_temp=2),
    Metodo("prefixo_t2", "prefixo, T = 1/2, N = 200", "prefixo", 200, inv_temp=2),
    Metodo("prefixo_guloso", "prefixo guloso, N = 200", "prefixo", 200),
    Metodo("prefixo_top_p", "prefixo top-p 0,9, N = 200", "prefixo", 200, top_p=0.9),
    Metodo("ruido_0.5", "ruído × 0,5", "amostra", alfa=0.5),
    Metodo("ruido_0", "ruído × 0 (determinístico)", "amostra", alfa=0.0),
    Metodo("medoide", "medoide de N = 200", "medoide", 200),
    Metodo("media", "média de N = 200 (controle)", "media", 200),
]
POR_NOME = {m.nome: m for m in METODOS}


def cabeca_com_ruido(cabeca, h: torch.Tensor, ruido: torch.Tensor) -> torch.Tensor:
    """A conta de MLPGenerator.sample com um ruído dado (permite escalar ou fixar o ruído)."""
    x = cabeca.norm_noise(cabeca.noise_embd(ruido))
    y = cabeca.norm_hidden(cabeca.hidden_embd(h))
    for bloco in cabeca.mlp_blocks:
        x = bloco(x, y)
    return cabeca.final_layer(x)


def amostrar_latentes(cabeca, h: torch.Tensor, n: int, alfa: float = 1.0) -> torch.Tensor:
    """h: (1, H) -> z: (n, latente). Com alfa = 1 chama a função oficial (mesmos sorteios)."""
    hs = h.expand(n, -1).contiguous()
    if alfa == 1.0:
        return cabeca.sample(hs)
    ruido = torch.rand((n, cabeca.noise_size), dtype=hs.dtype, device=hs.device) - 0.5
    return cabeca_com_ruido(cabeca, hs, alfa * ruido)


def _escolher_com_temperatura(contagens: Counter, n: int) -> tuple[object, int]:
    """Regra do temperature_sampling oficial sobre um Counter: devolve (valor, n usado)."""
    for m in range(n, 0, -1):
        candidatos = {v: c for v, c in contagens.items() if c >= m}
        if candidatos:
            pesos = [math.comb(c, m) for c in candidatos.values()]
            return random.choices(list(candidatos), weights=pesos, k=1)[0], m
    raise ValueError("contagens vazias")


def escolha_lote(blocos: list[tuple], n: int) -> tuple[tuple, dict]:
    escolhido, usado = _escolher_com_temperatura(Counter(blocos), n)
    return escolhido, {"n_usado": usado}


def escolha_prefixo(blocos: list[tuple], inv_temp: int | None, top_p: float | None) -> tuple[tuple, dict]:
    """Escolhe token a token, restringindo as amostras às que concordam com o prefixo escolhido."""
    grupo, usados = blocos, []
    for pos in range(len(blocos[0])):
        contagens = Counter(b[pos] for b in grupo)
        if inv_temp is not None:
            token, usado = _escolher_com_temperatura(contagens, inv_temp)
            usados.append(usado)
        elif top_p is not None:
            ordenados = contagens.most_common()
            total, acumulado, nucleo = sum(contagens.values()), 0, []
            for valor, c in ordenados:
                nucleo.append((valor, c))
                acumulado += c
                if acumulado >= top_p * total:
                    break
            token = random.choices([v for v, _ in nucleo], weights=[c for _, c in nucleo], k=1)[0]
        else:  # guloso; empates sorteados
            maior = max(contagens.values())
            token = random.choice([v for v, c in contagens.items() if c == maior])
        grupo = [b for b in grupo if b[pos] == token]
    info = {"tamanho_final_do_grupo": len(grupo)}
    if usados:
        info["n_usado_por_token"] = usados
    return grupo[0], info


@torch.no_grad()
def escolher_bloco(modelo, h: torch.Tensor, metodo: Metodo) -> tuple[torch.Tensor, dict]:
    """h: (1, H) -> (bloco de K tokens, informações do passo)."""
    ae = modelo.ae_model
    z = amostrar_latentes(modelo.generative_head, h, metodo.n_amostras, metodo.alfa)
    if metodo.regra == "media":
        z = z.mean(dim=0, keepdim=True)
    elif metodo.regra == "medoide":
        distancias = torch.cdist(z.float(), z.float())
        z = z[distancias.sum(dim=1).argmin()].unsqueeze(0)
    blocos = decodificar_argmax(ae, z)                                   # (N, K)
    if metodo.regra in ("amostra", "media", "medoide"):
        return blocos[0], {}
    tuplas = [tuple(b) for b in blocos.tolist()]
    if metodo.regra == "lote":
        escolhido, info = escolha_lote(tuplas, metodo.inv_temp)
    elif metodo.regra == "prefixo":
        escolhido, info = escolha_prefixo(tuplas, metodo.inv_temp, metodo.top_p)
    else:
        raise ValueError(f"regra desconhecida: {metodo.regra}")
    info["blocos_distintos"] = len(set(tuplas))
    return torch.tensor(escolhido, dtype=torch.long, device=h.device), info


@torch.no_grad()
def gerar(modelo, prompt_ids: torch.Tensor, metodo: Metodo, n_novos: int, parar_no_eos: bool = True) -> dict:
    """Gera n_novos tokens (múltiplo de K) depois do prompt (1, L), com L múltiplo de K."""
    k = modelo.patch_size
    if prompt_ids.shape[1] % k or n_novos % k:
        raise ValueError(f"prompt e n_novos precisam ser múltiplos de K = {k}")
    eos = modelo.config.eos_token_id
    entrada, cache, novos, infos = prompt_ids, None, [], []
    inicio = time.time()
    for _ in range(n_novos // k):
        emb = modelo.transformer.embed_tokens(entrada).reshape(1, entrada.shape[1] // k, -1)
        saida = modelo.transformer(inputs_embeds=modelo.embed_proj(emb), past_key_values=cache, use_cache=True)
        cache = saida.past_key_values
        bloco, info = escolher_bloco(modelo, saida[0][:, -1, :], metodo)
        novos.append(bloco)
        infos.append(info)
        if parar_no_eos and bool((bloco == eos).any()):
            break
        entrada = bloco.view(1, k)
    tokens = torch.cat(novos).tolist()
    parou = eos in tokens
    if parou:
        tokens = tokens[:tokens.index(eos)]
    return {"tokens": tokens, "parou_no_eos": parou, "segundos": time.time() - inicio, "passos": infos}
