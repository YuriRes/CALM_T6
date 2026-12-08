"""E5 (parte 1): gera continuações com cada regra de amostragem do CALM e com um LM discreto.

Prompts: 64 tokens do WikiText-103 (teste), duas janelas por documento (início e meio), nos
primeiros 50 documentos: 100 prompts. A continuação humana (os 64 tokens seguintes) fica guardada
como referência. Cada método gera 64 tokens novos (16 passos de K = 4), com set_seed(indice do
prompt) antes de cada geração.

Antes de tudo, o script confere que o laço de src/calm_t6/amostragem.py reproduz o generate()
oficial token a token (regras "amostra" e "lote") nos primeiros prompts; se não reproduzir, para.

Referência discreta: Pythia-410M (EleutherAI), treinado no mesmo corpus do CALM (The Pile), com
amostragem pura (T = 1) e T = 1/2 de verdade (softmax, Bishop eq. 12.35). Recebe o prompt como
texto e gera 64 tokens do SEU tokenizador.

A avaliação (juiz externo, repetição, diversidade) fica em julgar.py.

Uso: python experiments/e05_amostragem/gerar.py [--metodos t1 prefixo_t2 ...] [--sem-pythia]
"""

from __future__ import annotations

import argparse
import json
import statistics
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

from calm_t6.amostragem import METODOS, POR_NOME, gerar
from calm_t6.paths import RESULTADOS, WIKITEXT_TESTE
from calm_t6.registro import metadados, salvar_json, salvar_texto
from calm_t6.upstream import caminho_checkpoint, carregar_calm, carregar_tokenizer, revisao_checkpoint

TOKENS_PROMPT = 64
NOVOS_TOKENS = 64
N_DOCUMENTOS = 50
N_CONFERIDOS = 3                                        # prompts usados na conferência com o oficial
CONFERIDOS = {"t1": 1.0, "lote_t2_n200": 0.5}           # método -> temperatura no generate() oficial
PYTHIA = {"pythia_t1": 1.0, "pythia_t2": 0.5}           # nome -> temperatura do softmax
ROTULOS_PYTHIA = {"pythia_t1": "Pythia-410M, T = 1", "pythia_t2": "Pythia-410M, T = 1/2"}
PROMPTS_NOS_EXEMPLOS = [0, 1, 6, 7, 20, 21]             # índices mostrados em exemplos.md


def montar_prompts(tokenizer, n_documentos: int) -> list[dict]:
    documentos = [json.loads(linha)["text"] for linha in WIKITEXT_TESTE.read_text(encoding="utf-8").splitlines()]
    prompts, usados = [], 0
    for d, texto in enumerate(documentos):
        ids = tokenizer(texto).input_ids                 # começa com <|begin_of_text|>, como no E1
        if len(ids) < 2 * (TOKENS_PROMPT + NOVOS_TOKENS):  # curto demais para as duas janelas
            continue
        if usados == n_documentos:
            break
        usados += 1
        meio = (len(ids) // 2) // 4 * 4
        for janela, inicio in (("início", 0), ("meio", meio)):
            fim = inicio + TOKENS_PROMPT
            prompts.append({"indice": len(prompts), "documento": d, "janela": janela, "posicao": inicio,
                            "ids": ids[inicio:fim], "referencia_ids": ids[fim:fim + NOVOS_TOKENS],
                            "texto": tokenizer.decode(ids[inicio:fim], skip_special_tokens=True),
                            "referencia": tokenizer.decode(ids[fim:fim + NOVOS_TOKENS], skip_special_tokens=True)})
    return prompts


def limpar_oficial(tokens: list[int], eos: int, pad: int) -> list[int]:
    """Saída do generate() oficial depois do prompt: tira o [PAD] final e corta no EOS."""
    tokens = [t for t in tokens if t != pad]
    return tokens[:tokens.index(eos)] if eos in tokens else tokens


def conferir(modelo, prompts: list[dict], device: str, ctx) -> list[dict]:
    eos, pad = modelo.config.eos_token_id, modelo.config.pad_token_id
    resultado = []
    for p in prompts[:N_CONFERIDOS]:
        ids = torch.tensor([p["ids"]], device=device)
        for nome, temperatura in CONFERIDOS.items():
            set_seed(p["indice"])
            with ctx:
                oficial = modelo.generate(ids, max_length=ids.shape[1] + NOVOS_TOKENS, temperature=temperatura)
            oficial = limpar_oficial(oficial[0, ids.shape[1]:].tolist(), eos, pad)
            set_seed(p["indice"])
            with ctx:
                nosso = gerar(modelo, ids, POR_NOME[nome], NOVOS_TOKENS)["tokens"]
            resultado.append({"prompt": p["indice"], "metodo": nome, "igual": oficial == nosso,
                              "tokens_oficial": len(oficial), "tokens_nosso": len(nosso)})
            print(f"  conferência prompt {p['indice']} {nome}: {'igual' if oficial == nosso else 'DIFERENTE'}")
    return resultado


def resumir_passos(passos: list[dict], metodo) -> dict:
    """Estatísticas de uma geração: com que frequência a temperatura de fato atuou, etc."""
    if metodo.regra == "lote":
        return {"temperatura_aplicada": statistics.mean(i["n_usado"] == metodo.inv_temp for i in passos),
                "blocos_distintos": statistics.mean(i["blocos_distintos"] for i in passos)}
    if metodo.regra == "prefixo":
        resumo = {"blocos_distintos": statistics.mean(i["blocos_distintos"] for i in passos),
                  "grupo_final": statistics.mean(i["tamanho_final_do_grupo"] for i in passos)}
        if metodo.inv_temp is not None:
            usados = [u for i in passos for u in i["n_usado_por_token"]]
            resumo["temperatura_aplicada"] = statistics.mean(u == metodo.inv_temp for u in usados)
        return resumo
    return {}


def gerar_calm(args, prompts, metodos, device, ctx, tokenizer) -> tuple[list[dict], list[dict], float]:
    modelo = carregar_calm(args.modelo, device=device)
    print("conferindo o laço contra o generate() oficial…")
    conferencia = conferir(modelo, prompts, device, ctx)
    if not all(c["igual"] for c in conferencia):
        raise SystemExit("o laço de amostragem não reproduz o generate() oficial; nada foi salvo")
    geracoes, inicio = [], time.time()
    for p in prompts:
        ids = torch.tensor([p["ids"]], device=device)
        for metodo in metodos:
            set_seed(args.semente + p["indice"])
            with ctx:
                r = gerar(modelo, ids, metodo, args.novos_tokens)
            geracoes.append({"prompt": p["indice"], "metodo": metodo.nome,
                             "texto": tokenizer.decode(r["tokens"], skip_special_tokens=True),
                             "tokens": " ".join(map(str, r["tokens"])), "n_tokens": len(r["tokens"]),
                             "parou_no_eos": r["parou_no_eos"], "segundos": r["segundos"],
                             **resumir_passos(r["passos"], metodo)})
        feitos = p["indice"] + 1
        decorrido = time.time() - inicio
        print(f"  {feitos}/{len(prompts)} prompts, {decorrido / 60:.1f} min "
              f"(faltam ~{decorrido / feitos * (len(prompts) - feitos) / 60:.1f} min)", flush=True)
    memoria = torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else None
    del modelo
    if device == "cuda":
        torch.cuda.empty_cache()
    return geracoes, conferencia, memoria


def gerar_pythia(args, prompts, device, ctx) -> list[dict]:
    pasta = caminho_checkpoint("pythia")
    tok = AutoTokenizer.from_pretrained(str(pasta))
    lm = AutoModelForCausalLM.from_pretrained(str(pasta), torch_dtype=torch.float32).to(device).eval()
    geracoes = []
    for p in prompts:
        codificado = tok(p["texto"], return_tensors="pt").to(device)
        ids = codificado.input_ids
        for nome, temperatura in PYTHIA.items():
            set_seed(args.semente + p["indice"])
            t0 = time.time()
            with ctx, torch.no_grad():
                saida = lm.generate(ids, attention_mask=codificado.attention_mask, do_sample=True,
                                    temperature=temperatura, top_k=0, top_p=1.0,
                                    max_new_tokens=args.novos_tokens, pad_token_id=tok.eos_token_id)
            novos = saida[0, ids.shape[1]:].tolist()
            parou = tok.eos_token_id in novos
            if parou:
                novos = novos[:novos.index(tok.eos_token_id)]
            geracoes.append({"prompt": p["indice"], "metodo": nome,
                             "texto": tok.decode(novos, skip_special_tokens=True),
                             "tokens": " ".join(map(str, novos)), "n_tokens": len(novos),
                             "parou_no_eos": parou, "segundos": time.time() - t0})
    del lm
    return geracoes


def exemplos_md(prompts, geracoes, rotulos) -> str:
    por_chave = {(g["prompt"], g["metodo"]): g["texto"] for g in geracoes}
    linhas = ["# E5: exemplos de continuações", "",
              f"{NOVOS_TOKENS} tokens novos depois de {TOKENS_PROMPT} tokens do WikiText-103 (teste). "
              "Métricas em `metricas.md`; todas as gerações em `geracoes.json`.", ""]
    for i in [i for i in PROMPTS_NOS_EXEMPLOS if i < len(prompts)]:
        p = prompts[i]
        linhas += [f"## Prompt {i} (documento {p['documento']}, {p['janela']})", "",
                   f"**Prompt:** {' '.join(p['texto'].split())}", "",
                   f"- **humano (continuação real):** {' '.join(p['referencia'].split())}", ""]
        for nome, rotulo in rotulos.items():
            if (i, nome) in por_chave:
                linhas += [f"- **{rotulo}:** {' '.join(por_chave[(i, nome)].split())}", ""]
    return "\n".join(linhas)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--modelo", default="m")
    parser.add_argument("--metodos", nargs="+", default=[m.nome for m in METODOS], choices=list(POR_NOME))
    parser.add_argument("--n-documentos", type=int, default=N_DOCUMENTOS)
    parser.add_argument("--novos-tokens", type=int, default=NOVOS_TOKENS)
    parser.add_argument("--semente", type=int, default=0, help="semente do prompt i = semente + i")
    parser.add_argument("--sem-pythia", action="store_true")
    args = parser.parse_args()
    inicio = time.time()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if device == "cuda" else torch.no_grad()
    tokenizer = carregar_tokenizer(args.modelo)
    prompts = montar_prompts(tokenizer, args.n_documentos)
    metodos = [POR_NOME[n] for n in args.metodos]
    print(f"{len(prompts)} prompts × {len(metodos)} métodos do CALM")

    geracoes, conferencia, memoria = gerar_calm(args, prompts, metodos, device, ctx, tokenizer)
    if not args.sem_pythia:
        print("gerando com o Pythia-410M…")
        geracoes += gerar_pythia(args, prompts, device, ctx)

    rotulos = {m.nome: m.rotulo for m in metodos}
    if not args.sem_pythia:
        rotulos.update(ROTULOS_PYTHIA)
    meta = metadados("E5: regras de amostragem do CALM (geração)",
                     revisao_hf={"modelo": revisao_checkpoint(args.modelo),
                                 "autoencoder": revisao_checkpoint("autoencoder"),
                                 "pythia": None if args.sem_pythia else revisao_checkpoint("pythia")},
                     dispositivo=device, memoria_pico_gb=memoria, segundos_total=time.time() - inicio)
    config = {
        **vars(args),
        "prompts": f"{TOKENS_PROMPT} tokens; janelas 'início' (posição 0, com <|begin_of_text|>) e 'meio' "
                   f"(metade do documento, múltiplo de 4) dos primeiros {args.n_documentos} documentos com pelo menos "
                   f"{2 * (TOKENS_PROMPT + NOVOS_TOKENS)} tokens do "
                   "WikiText-103 (teste); referência humana = os tokens seguintes",
        "metodos": [m.como_dict() for m in metodos],
        "rotulos": rotulos,
        "pythia": None if args.sem_pythia else {
            "repositorio": "EleutherAI/pythia-410m", "temperaturas": PYTHIA,
            "entrada": "o prompt decodificado em texto, retokenizado pelo Pythia",
            "amostragem": "do_sample, top_k = 0, top_p = 1, max_new_tokens = --novos-tokens (tokens do Pythia)"},
        "semente": "set_seed(semente + indice do prompt) antes de cada geração, igual para todos os métodos",
        "conferencia": f"primeiros {N_CONFERIDOS} prompts, métodos {list(CONFERIDOS)}, contra o generate() oficial",
        "eos": "a geração para no bloco que contém o EOS; o texto é cortado no EOS",
        "pesos": "fp32",
        "calculo": "autocast bf16" if device == "cuda" else "fp32",
    }
    saida = RESULTADOS / "e05_amostragem"
    salvar_json(saida / "geracoes.json", {"meta": meta, "config": config, "conferencia": conferencia,
                                          "prompts": [{k: v for k, v in p.items() if not k.endswith("ids")}
                                                      | {"ids": " ".join(map(str, p["ids"])),
                                                         "referencia_ids": " ".join(map(str, p["referencia_ids"]))}
                                                      for p in prompts],
                                          "geracoes": geracoes})
    salvar_texto(saida / "exemplos.md", exemplos_md(prompts, geracoes, rotulos))
    print(f"\nsalvo em {saida} ({(time.time() - inicio) / 60:.1f} min)")


if __name__ == "__main__":
    main()
