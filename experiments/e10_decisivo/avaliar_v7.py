"""v7 (Adendo 9): avaliação da leitura com decoder pré-treinado. Mesmos 141 documentos do inédito 2026 ('bpb') e
WikiText-103 teste, mesmos trechos e bytes da v3 (funções importadas de avaliar_v3.py, sem alteração).

Modelos pontuados (todos no tokenizer do CALM = Llama-3, exatamente os MESMOS tokens):
  calm_v7              h do CALM-M + leitura v7 (dec_leit7_calm.pt, melhor ponto de validação)
  calm_v7_outro_doc    a mesma leitura com o h de OUTRO documento (SANIDADE que decide a validade: sem nenhuma informação
                       do documento, tem de cair para o piso ou pior) — complemento 2 do Adendo 9 (revisão do orquestrador)
  calm_v7_embaralhado  a mesma leitura com h EMBARALHADO entre as posições do MESMO segmento (descritivo: o h embaralhado
                       ainda carrega o assunto do documento; mede quanto de F é "assunto" e quanto é específico da posição)
  pythia70m, pythia1b  réguas extras de tamanho (Pythias completas, pontuadas aqui; opcionais, não derrubam o item)
  semh_v7              piso: prefixo constante aprendido (dec_leit7_semh.pt)
  llama_v7             (opcional, --leitura-llama) h = último estado do Llama-3.2-1B na posição 4j+3 + leitura v7
  llama_completo       TETO: Llama-3.2-1B normal, contexto completo do segmento (sem treino)
Réguas importadas de --anterior (dec_aval_v3.json), com conferência de documento e bytes por segmento:
  pythia410m, pythia160m, calm_leitura_v3, pythia_leitura_v3.
Métrica principal (Adendo 9): F_x = (BPB_semh − BPB_x) / (BPB_semh − BPB_teto), razão de somas por documento, IC 95% por
bootstrap PAREADO por documento (as mesmas 5000 reamostras em todos os termos). Regra de leitura registrada (campo
`decisao`): F_calm ≥ 0,80 → A (h rico); ≤ 0,50 → B (h pobre); entre → intermediário; fronteira, frágil, sanidades e a
comparação com F_llama como no Adendo 9.
Uso: python3 avaliar_v7.py --ineditos .../textos.jsonl --leitura-calm "$SAIDA/dec_leit7_calm.pt"
       --leitura-semh "$SAIDA/dec_leit7_semh.pt" [--leitura-llama "$SAIDA/dec_leit7_llama.pt"] [--brier]
       --anterior "$SAIDA/dec_aval_v3.json" --saida "$SAIDA/dec_aval_v7.json"
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import comum as C  # noqa: E402
import avaliar_v3 as A3  # noqa: E402  (dividir_trecho, ids_segmento, registro, encolher_para_caber, brier_*)
import leitura_v7 as L7  # noqa: E402

LIM_A, LIM_B, LIM_EMB = 0.80, 0.50, 0.10
PISO, TETO = "semh_v7", "llama_completo"
REGUAS = {"pythia410m": "pythia410m", "pythia160m": "pythia160m", "calm_leitura": "calm_leitura_v3",
          "pythia_leitura": "pythia_leitura_v3"}


def classe_de(f: float) -> str:
    return "A (h rico)" if f >= LIM_A else ("B (h pobre)" if f <= LIM_B else "intermediário")


def fronteira_de(f: float, ic) -> bool:
    lo, hi = ic
    if f >= LIM_A:
        return lo < LIM_A
    if f <= LIM_B:
        return hi > LIM_B
    return lo <= LIM_B or hi >= LIM_A


def pct(x):
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def agregar(segs: list[dict], modelos: list[str], n_boot: int, semente: int = 0) -> dict:
    """segs: [{'doc': d, modelo: registro}] -> BPB, bits por k, F e diferenças, com bootstrap pareado por documento."""
    docs = sorted({s["doc"] for s in segs}, key=str)
    pos = {d: i for i, d in enumerate(docs)}
    n = len(docs)
    bits = {m: np.zeros(n) for m in modelos}
    byt = {m: np.zeros(n) for m in modelos}
    bk = {m: np.zeros((n, C.K)) for m in modelos}
    nk = {m: np.zeros((n, C.K)) for m in modelos}
    tok = {m: 0 for m in modelos}
    for s in segs:
        i = pos[s["doc"]]
        for m in modelos:
            r = s[m]
            bits[m][i] += r["bits"]
            byt[m][i] += r["bytes"]
            bk[m][i] += r["bits_k"]
            nk[m][i] += r["n_k"]
            tok[m] += r["tokens"]
    idx = np.random.default_rng(semente).integers(0, n, size=(n_boot, n))
    bpb = {m: float(bits[m].sum() / byt[m].sum()) for m in modelos}
    R = {m: bits[m][idx].sum(1) / byt[m][idx].sum(1) for m in modelos}
    bitsk = {m: bk[m].sum(0) / np.maximum(nk[m].sum(0), 1) for m in modelos}
    Rk = {m: bk[m][idx].sum(1) / np.maximum(nk[m][idx].sum(1), 1) for m in modelos}      # (n_boot, 4)
    out = {"n_docs": n, "n_segmentos": len(segs),
           "modelos": {m: {"bpb": bpb[m], "ic95": pct(R[m]), "bits": float(bits[m].sum()), "bytes": float(byt[m].sum()),
                           "tokens": tok[m], "bytes_por_token": float(byt[m].sum() / max(1, tok[m])),
                           "bits_por_token": float(bits[m].sum() / max(1, tok[m])),
                           "bits_por_token_k": bitsk[m].tolist(),
                           "ic95_bits_por_token_k": [pct(Rk[m][:, k]) for k in range(C.K)]} for m in modelos}}
    if PISO in bpb and TETO in bpb:
        den, Rden = bpb[PISO] - bpb[TETO], R[PISO] - R[TETO]
        out["F"] = {m: {"F": (bpb[PISO] - bpb[m]) / den, "ic95": pct((R[PISO] - R[m]) / Rden),
                        "bpb": bpb[m], "ganho_sobre_piso_bpb": bpb[PISO] - bpb[m]}
                    for m in modelos if m not in (PISO, TETO)}
        out["F"]["_piso_teto"] = {"piso": PISO, "bpb_piso": bpb[PISO], "teto": TETO, "bpb_teto": bpb[TETO],
                                  "piso_menos_teto": den, "ic95_piso_menos_teto": pct(Rden)}
        # F por posição k (descritivo): só para os modelos da v7 (mesmos tokens => mesmas contagens por k)
        v7 = [m for m in modelos if m.endswith("_v7") or m in ("calm_v7_embaralhado", "calm_v7_outro_doc")]
        denk, Rdenk = bitsk[PISO] - bitsk[TETO], Rk[PISO] - Rk[TETO]
        out["F_por_k"] = {m: {"F_k": ((bitsk[PISO] - bitsk[m]) / denk).tolist(),
                              "ic95": [pct(((Rk[PISO] - Rk[m]) / Rdenk)[:, k]) for k in range(C.K)]}
                          for m in v7 if m != PISO}
        dif = {}
        for a, b, nome in (("calm_v7", TETO, "calm_menos_teto"), (PISO, "calm_v7", "piso_menos_calm"),
                           ("calm_v7_embaralhado", PISO, "embaralhado_menos_piso"), ("calm_v7_outro_doc", PISO, "outro_doc_menos_piso"),
                           ("calm_v7", "calm_v7_embaralhado", "calm_menos_embaralhado"), ("llama_v7", TETO, "llama_menos_teto"),
                           (PISO, "llama_v7", "piso_menos_llama"), ("calm_v7", "llama_v7", "calm_menos_llama"),
                           ("calm_v7", "pythia410m", "calm_menos_pythia410m"), ("calm_v7", "calm_leitura_v3", "calm_v7_menos_v3")):
            if a in bpb and b in bpb:
                d = R[a] - R[b]
                ic = pct(d)
                dif[nome] = {"valor_bpb": bpb[a] - bpb[b], "ic95": ic, "ic_exclui_0": bool(ic[0] > 0 or ic[1] < 0)}
        if "calm_v7" in bpb and "llama_v7" in bpb:
            d = (R["llama_v7"] - R["calm_v7"]) / Rden          # = F_calm − F_llama
            dif["F_calm_menos_F_llama"] = {"valor": (bpb["llama_v7"] - bpb["calm_v7"]) / den, "ic95": pct(d)}
        out["diferencas"] = dif
    return out


def decidir(res: dict, treinos: dict) -> dict:
    """Regra de leitura do Adendo 9 (valor pontual no inédito 2026)."""
    ined = res["ineditos_2026"]
    if "F" not in ined or "calm_v7" not in ined["F"]:
        return {"classe": None, "motivo": "faltam piso, teto ou braço calm"}
    F = ined["F"]
    fc, ic = F["calm_v7"]["F"], F["calm_v7"]["ic95"]
    dif = ined["diferencas"]
    d = {"F_calm": fc, "ic95_F_calm": ic, "classe": classe_de(fc), "fronteira": fronteira_de(fc, ic),
         "limiares": {"A_se_F_ge": LIM_A, "B_se_F_le": LIM_B, "outro_doc_F_le": LIM_EMB}}
    # sanidades (INVÁLIDO se falharem)
    # (complemento 2) a sanidade que DECIDE a validade usa o h de OUTRO documento; o embaralhado dentro do segmento fica
    # descritivo (carrega o assunto do documento, que é informação legítima de contexto)
    od = F.get("calm_v7_outro_doc")
    d["sanidade_outro_doc"] = {"F_outro_doc": od["F"] if od else None, "ic95": od["ic95"] if od else None,
                               "ok": bool(od and od["F"] <= LIM_EMB)}
    emb = F.get("calm_v7_embaralhado")
    d["embaralhado_mesmo_doc_descritivo"] = {"F_embaralhado": emb["F"] if emb else None, "ic95": emb["ic95"] if emb else None,
                                             "le_0_10": bool(emb and emb["F"] <= LIM_EMB)}
    ordem = dif.get("calm_menos_teto", {}).get("ic95", [0, 0])[0] > 0 and dif.get("piso_menos_calm", {}).get("ic95", [0, 0])[0] > 0
    d["sanidade_ordem_teto_calm_piso"] = bool(ordem)
    d["valido"] = bool(d["sanidade_outro_doc"]["ok"] and ordem)
    # sensibilidade
    sens = {"wikitext103_teste": res.get("wikitext103_teste", {}).get("F", {}).get("calm_v7"),
            "ineditos_sem_wikipedia_2026": ined.get("sensibilidade_fonte", {}).get("sem_wikipedia_2026", {}).get("F", {}).get("calm_v7")}
    d["sensibilidade"] = {k: ({"F_calm": v["F"], "ic95": v["ic95"], "classe": classe_de(v["F"])} if v else None)
                          for k, v in sens.items()}
    d["fragil"] = any(v and v["classe"] != d["classe"] for v in d["sensibilidade"].values())
    # comparação com o braço llama (qualifica, não muda a classe)
    if "llama_v7" in F:
        fl = F["llama_v7"]["F"]
        dd = dif["F_calm_menos_F_llama"]
        q = ("calm_entrega_tanto_quanto_um_vetor_de_LM_comum (reforça A; um B vira 'B do formato')" if fc >= fl - 0.05
             else ("reforca_B" if fc <= fl - 0.20 else "nao_qualifica"))
        d["comparacao_llama"] = {"F_llama": fl, "ic95_F_llama": F["llama_v7"]["ic95"], "F_calm_menos_F_llama": dd["valor"],
                                 "ic95_dif": dd["ic95"], "qualificacao": q}
    else:
        d["comparacao_llama"] = None
    # parada dos treinos (platô × teto)
    par = {b: ({"parada": t.get("parada"), "passos": t.get("passos_feitos"), "completo": t.get("completo"),
                "melhora_ultimas_validacoes_fase_constante": t.get("melhora_ultimas_validacoes_fase_constante"),
                "melhor": t.get("melhor"), "gpu_min": t.get("gpu_min_acumulada")} if t else None) for b, t in treinos.items()}
    d["treinos"] = par

    def caindo(b):
        t = par.get(b)
        return bool(t and t["parada"] != "plato" and (t["melhora_ultimas_validacoes_fase_constante"] or 0) >= 0.03)

    d["ressalva_F_limite_inferior"] = bool(caindo("calm") and d["classe"] != "A (h rico)")
    d["ressalva_F_superestimado"] = bool(caindo("semh") and not caindo("calm"))
    d["veredito"] = ("INVÁLIDO (sanidade falhou)" if not d["valido"] else
                     d["classe"] + (" (fronteira)" if d["fronteira"] else "") + (" [frágil]" if d["fragil"] else "")
                     + (" [F = limite inferior: leitura do CALM ainda melhorando]" if d["ressalva_F_limite_inferior"] else "")
                     + (" [F superestimado: piso ainda melhorando]" if d["ressalva_F_superestimado"] else ""))
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ineditos", required=True)
    ap.add_argument("--manifesto", default=None)
    ap.add_argument("--leitura-calm", required=True)
    ap.add_argument("--leitura-semh", required=True)
    ap.add_argument("--leitura-llama", default=None)
    ap.add_argument("--qual", default="melhor", choices=["melhor", "final"], help="ponto do .pt (Adendo 9: melhor)")
    ap.add_argument("--anterior", default=None, help="dec_aval_v3.json (réguas Pythia-410m/160m e leitura v3)")
    ap.add_argument("--brier", action="store_true", help="BrierLM da leitura v7 (protocolo calm_t6) e recálculo do oficial")
    ap.add_argument("--saida", required=True)
    ap.add_argument("--n-bootstrap", type=int, default=5000)
    ap.add_argument("--max-bytes", type=int, default=6000)
    ap.add_argument("--semente-embaralhar", type=int, default=20261208)
    ap.add_argument("--modelo-calm", default="m", choices=["m", "l", "xl"],
                    help="(complemento 6) checkpoint do CALM de onde sai h; a leitura --leitura-calm tem de ser do braço correspondente")
    ap.add_argument("--reguas-extras", default="pythia70m=EleutherAI/pythia-70m,pythia1b=EleutherAI/pythia-1b",
                    help="nome=repo,... de Pythias completas a pontuar como réguas de tamanho ('' desliga)")
    ap.add_argument("--rapido", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    dev = C.dispositivo()
    ined = C.carregar_ineditos(args.ineditos, args.manifesto, *((4, 1) if args.rapido else (64, 16)))
    conj = {"ineditos_2026": [(d["id"], C.truncar_bytes(d["texto"], args.max_bytes, "paragrafo")) for d in ined["bpb"]],
            "wikitext103_teste": C.segmentos_wikitext(C.wikitext_teste(), args.max_bytes)}
    if args.rapido:
        conj = {k: v[:3] for k, v in conj.items()}
        args.n_bootstrap = 200
    tok = C.carregar_tokenizer_base("calm")
    toks_todos = [tok, C.carregar_tokenizer_base("pythia")]       # os dois, como na v3: mesmos cortes de segmento
    conj = {k: list(zip([d for d, _ in v], A3.encolher_para_caber([t for _, t in v], toks_todos))) for k, v in conj.items()}
    segs = {k: [{"doc": d, "bytes_trecho": len(A3.dividir_trecho(t)[1].encode("utf-8"))} for d, t in v] for k, v in conj.items()}
    tab = C.tabela_bytes(tok)
    IDS = {k: [A3.ids_segmento(tok, t, C.BOS_LLAMA) for _, t in v] for k, v in conj.items()}
    for v in IDS.values():
        for ids, _, _ in v:
            assert max(ids) <= L7.ID_MAX_DADOS
    modelos, extra = [], {"leituras": {}}

    def registrar(nome, k, i, nats):
        ids, s0, n_real = IDS[k][i]
        segs[k][i][nome] = A3.registro(tok, ids, s0, n_real, nats, tab, segs[k][i]["bytes_trecho"])

    def fechar(*nomes):
        modelos.extend(nomes)
        C.log(f"[{time.time() - t0:.0f}s] pontuado: {', '.join(nomes)}")

    def carregar(caminho, rotulo):
        m, d = L7.carregar_pequeno(caminho, dev, args.qual)
        extra["leituras"][rotulo] = {"arquivo": Path(caminho).name, "config": d["config"], "braco": d.get("braco"),
                                     "parada": d.get("parada"), "passos": d.get("passos"),
                                     "ponto": {k: d[args.qual][k] for k in ("passo", "bits_media", "bits_por_posicao")}}
        return m, d

    def nats_leitura(leitura, h, x):
        with C.autocast(dev):
            nt = leitura.nats(h, C.alvos_de(x).reshape(-1, C.K))
        return nt.reshape(-1).double().cpu().numpy()

    def liberar():
        gc.collect()
        if dev == "cuda":
            torch.cuda.empty_cache()

    # ---------------- CALM: leitura v7 com h real e com h embaralhado
    base = C.BaseCALM(dev, args.modelo_calm)
    assert base.tok.get_vocab() == tok.get_vocab(), "tokenizer do CALM escolhido difere do CALM-M"
    lc, d_lc = carregar(args.leitura_calm, "calm")
    assert d_lc.get("braco") == L7.BRACO_DO_MODELO[args.modelo_calm], (d_lc.get("braco"), args.modelo_calm)
    extra["modelo_calm"] = {"modelo": args.modelo_calm, "d_h": base.d_h, "revisao": base.revisao}
    def h_de(k, i):
        with C.autocast(dev):
            return base.h(torch.tensor([IDS[k][i][0]], device=dev)).reshape(-1, base.d_h)

    extra["outro_doc"] = {}
    with torch.no_grad():
        for k in conj:
            # hist: h mais recente dos dois últimos documentos distintos; começa com o ÚLTIMO segmento do conjunto
            hist = [(segs[k][-1]["doc"], h_de(k, len(IDS[k]) - 1))]
            sem_outro = 0
            for i, (ids, _, _) in enumerate(IDS[k]):
                x = torch.tensor([ids], device=dev)
                h = h_de(k, i)
                doc = segs[k][i]["doc"]
                registrar("calm_v7", k, i, nats_leitura(lc, h, x))
                perm = np.random.default_rng([args.semente_embaralhar, i]).permutation(h.shape[0])
                registrar("calm_v7_embaralhado", k, i, nats_leitura(lc, h[torch.from_numpy(perm).to(h.device)], x))
                outros = [ho for d_, ho in reversed(hist) if d_ != doc]
                if outros:
                    ho = outros[0]
                else:                       # conjunto com um só documento (só em testes): cai no h do último segmento
                    ho, sem_outro = hist[-1][1], sem_outro + 1
                idx = torch.arange(h.shape[0], device=h.device) % ho.shape[0]
                registrar("calm_v7_outro_doc", k, i, nats_leitura(lc, ho[idx], x))
                if hist[-1][0] == doc:
                    hist[-1] = (doc, h)
                else:
                    hist = (hist + [(doc, h)])[-2:]
            extra["outro_doc"][k] = {"segmentos_sem_outro_documento": sem_outro}
    fechar("calm_v7", "calm_v7_embaralhado", "calm_v7_outro_doc")
    # ---------------- piso sem h
    ls, d_ls = carregar(args.leitura_semh, "semh")
    assert d_ls.get("braco") == "semh", d_ls.get("braco")
    with torch.no_grad():
        for k in conj:
            for i, (ids, _, _) in enumerate(IDS[k]):
                registrar("semh_v7", k, i, nats_leitura(ls, None, torch.tensor([ids], device=dev)))
    fechar("semh_v7")
    del ls
    liberar()
    # ---------------- teto (Llama-3.2-1B completo) e braço llama (h do mesmo forward)
    # o teto usa o MESMO tipo de decoder das leituras (o real, salvo em testes com leituras de decoder minúsculo);
    # --rapido só encurta os conjuntos, não troca o modelo do teto
    dec_aleatorio = {d["config"]["decoder"].get("origem") == "aleatorio" for d in (d_lc, d_ls)}
    assert len(dec_aleatorio) == 1, "as leituras calm e semh usam decoders diferentes"
    fonte = L7.FonteLlama(dev, rapido=dec_aleatorio.pop())
    extra["teto"] = fonte.info
    ll = None
    if args.leitura_llama:
        ll, d_ll = carregar(args.leitura_llama, "llama")
        assert d_ll.get("braco") == "llama", d_ll.get("braco")
        assert d_ll["config"]["decoder"].get("origem") == d_lc["config"]["decoder"].get("origem"), "decoder do braço llama difere"
    with torch.no_grad():
        for k in conj:
            for i, (ids, _, _) in enumerate(IDS[k]):
                x = torch.tensor([ids], device=dev)
                with C.autocast(dev):
                    nt, h = fonte.nats_completo(x)
                registrar(TETO, k, i, nt.reshape(-1).double().cpu().numpy())
                if ll is not None:
                    registrar("llama_v7", k, i, nats_leitura(ll, h.reshape(-1, h.shape[-1]), x))
    fechar(TETO, *(["llama_v7"] if ll is not None else []))
    del fonte, ll
    liberar()

    # ---------------- (complemento 2) réguas extras de tamanho: Pythias completas pontuadas aqui, nos mesmos trechos e
    # bytes (função da v3, fp32). Opcionais: qualquer falha (ex.: sem rede para baixar) só registra o erro.
    reguas_extras = [r.split("=", 1) for r in args.reguas_extras.split(",") if "=" in r]
    if reguas_extras:
        tok_p = C.carregar_tokenizer_base("pythia")
        tab_p = C.tabela_bytes(tok_p)
        for nome_r, repo in reguas_extras:
            try:
                _, mp = C.carregar_pythia(repo, dev)
                regs = {}
                for k, v in conj.items():
                    for i, (_, texto) in enumerate(v):
                        ids_p, s0, n_real = A3.ids_segmento(tok_p, texto, C.EOT_NEOX)
                        regs[(k, i)] = A3.registro(tok_p, ids_p, s0, n_real, A3.nats_ar(mp, ids_p, dev), tab_p,
                                                   segs[k][i]["bytes_trecho"])
                for (k, i), r in regs.items():      # só entra se TODOS os segmentos foram pontuados
                    segs[k][i][nome_r] = r
                fechar(nome_r)
                extra.setdefault("reguas_extras", {})[nome_r] = repo
                del mp
                liberar()
            except Exception as e:  # noqa: BLE001
                extra.setdefault("reguas_extras_erro", {})[nome_r] = repr(e)[:400]
                C.log(f"régua extra {nome_r} ({repo}) falhou e foi pulada: {e!r:.300}")

    # ---------------- réguas da v3 (Pythia-410m/160m completas, leituras v3), mesmos segmentos e bytes
    if args.anterior:
        ant = json.loads(Path(args.anterior).read_text())
        casa = all(len(segs[k]) <= len(ant["por_segmento"][k]) and all(
            s["doc"] == sa["doc"] and s["bytes_trecho"] == sa.get("bytes_trecho") for s, sa in zip(segs[k], ant["por_segmento"][k]))
            for k in conj)
        if not casa and not args.rapido:
            raise SystemExit("os segmentos do --anterior não casam (documento ou bytes) com os da v7")
        extra["anterior"] = {"arquivo": Path(args.anterior).name, "segmentos_casam": casa, "versao": ant.get("versao")}
        if casa:
            for k in conj:
                for s, sa in zip(segs[k], ant["por_segmento"][k]):
                    for m_ant, m_novo in REGUAS.items():
                        if isinstance(sa.get(m_ant), dict):
                            s[m_novo] = sa[m_ant]
            modelos += [m_novo for m_ant, m_novo in REGUAS.items() if isinstance(ant["por_segmento"]["ineditos_2026"][0].get(m_ant), dict)]
            extra["guarda_tokens_v3"] = {k: sum(1 for s in segs[k] if "calm_leitura_v3" in s and s["calm_leitura_v3"]["tokens"] != s["calm_v7"]["tokens"])
                                         for k in conj}

    res = {k: agregar(segs[k], modelos, args.n_bootstrap) for k in conj}
    fonte_de = {d["id"]: d["fonte"] for d in ined["bpb"]}
    filtros = [("sem_wikipedia_2026", lambda f: f != "wikipedia_2026")]
    filtros += [(f"so_{g}", (lambda g_: (lambda f: f == g_))(g)) for g in sorted(set(fonte_de.values()))]
    res["ineditos_2026"]["sensibilidade_fonte"] = {
        nome: agregar(ss, modelos, args.n_bootstrap) for nome, filtro in filtros
        if (ss := [s for s in segs["ineditos_2026"] if filtro(fonte_de.get(s["doc"]))])}
    treinos = {}
    for b, p in (("calm", args.leitura_calm), ("semh", args.leitura_semh), ("llama", args.leitura_llama)):
        j = Path(p).with_suffix(".json") if p else None
        treinos[b] = json.loads(j.read_text()) if j and j.exists() else None
    decisao = decidir(res, treinos)
    m = res["ineditos_2026"]["modelos"]
    F = res["ineditos_2026"].get("F", {})
    resumo = {"conjunto": "ineditos_2026", "veredito": decisao.get("veredito"),
              "bpb": {x: m[x]["bpb"] for x in m}, "ic95_bpb": {x: m[x]["ic95"] for x in m},
              "bits_por_token_k": {x: m[x]["bits_por_token_k"] for x in m},
              "F": {x: F[x]["F"] for x in F if not x.startswith("_")}, "ic95_F": {x: F[x]["ic95"] for x in F if not x.startswith("_")},
              "referencias_registradas": {"calm_leitura_v3": 1.459, "pythia410m": 0.828, "pythia160m": 0.944}}
    saida = {"versao": "v7_decoder_pretreinado",
             "meta": C.metadados("dec_aval_v7 (Adendo 9): leitura com decoder pré-treinado (Llama-3.2-1B + LoRA + prefixo de h); "
                                 "BPB inédito 2026 + WikiText-103 teste; F = fração piso→teto"),
             "config": {**vars(args), "dispositivo": dev}, "conferencia_ineditos": ined["conferencia"],
             "guarda_4_datas_ok": ined["conferencia"]["datas_ok"], "resumo": resumo, "decisao": decisao,
             "por_conjunto": res, **extra,
             "guarda_mesmo_trecho": {k: {"segmentos": len(segs[k]), "divergencias_decode": sum(
                 1 for x in segs[k] for mm in modelos if x[mm].get("bytes_decode", x["bytes_trecho"]) != x["bytes_trecho"])}
                 for k in segs},
             "por_segmento": {k: segs[k] for k in segs}, "segundos": time.time() - t0}
    C.salvar_json(args.saida, saida)
    C.log(f"ok em {time.time() - t0:.0f}s: veredito {decisao.get('veredito')}; "
          f"BPB {json.dumps({x: round(v, 4) for x, v in resumo['bpb'].items()})}; F {json.dumps({x: round(v, 3) for x, v in resumo['F'].items()})}")
    # ---------------- BrierLM da leitura v7 (secundário; não derruba o item)
    if args.brier:
        try:
            from transformers import set_seed  # noqa: F401
            mb = 1 if args.rapido else None
            saida["brierlm"] = {"calm_leitura_v7": A3.brier_leitura(base, lc, dev, max_blocos=mb),
                                "calm_oficial_recalculado": A3.brier_oficial(base, dev, max_blocos=mb),
                                "oficial_registrado": {"brierlm": 5.699, "ic": "±0,055 (840 sementes)"},
                                "calm_leitura_v3_registrado": 4.49}
            C.log("BrierLM:", {k: (v.get("brierlm") if isinstance(v, dict) else v) for k, v in saida["brierlm"].items()})
        except Exception as e:  # noqa: BLE001
            saida["brierlm"] = {"erro": repr(e)[:800]}
            C.log(f"BrierLM falhou (resultado principal já salvo): {e!r}")
        saida["segundos"] = time.time() - t0
        C.salvar_json(args.saida, saida)


if __name__ == "__main__":
    main()
