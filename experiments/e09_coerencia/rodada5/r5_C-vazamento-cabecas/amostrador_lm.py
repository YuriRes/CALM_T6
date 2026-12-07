"""Amostrador de continuações de um LM discreto (GPT-2, Pythia) retokenizadas em blocos de 4 tokens Llama-3.

Cópia idêntica em rodada3/E-escala-cabeca-XL e rodada3/F-teto-oraculo.
- O contexto é o TEXTO do prefixo (decodificação dos ids Llama até o início do bloco), tokenizado pelo LM com BOS
  e cortado nos últimos `ctx_max` tokens. Uma passada de prefill; o cache KV é repetido para um pedaço de `pedaco`
  amostras; `g` tokens novos por amostra (T = 1, top-p opcional).
- Retokenização: texto_cauda + continuação é tokenizado pelo Llama-3 (sem BOS), onde texto_cauda é o texto dos
  últimos tokens Llama do contexto (8, recuando de 8 em 8 até a cauda sozinha reproduzir os ids originais).
  A amostra é VÁLIDA se os primeiros tokens reproduzem exatamente os ids da cauda e sobram ≥ 4 tokens; o bloco
  são os 4 tokens seguintes. Inválidas (fusão com a última palavra do contexto ou continuação curta) são contadas.
"""
from __future__ import annotations

import torch


class AmostradorLM:
    def __init__(self, nome_hf: str, dev: str, dtype=torch.float16):
        self.dtype = dtype
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(nome_hf)
        self.modelo = AutoModelForCausalLM.from_pretrained(nome_hf, torch_dtype=dtype).to(dev).eval()
        self.dev = dev
        self.bos = self.tok.bos_token_id

    @torch.no_grad()
    def amostrar(self, ctx_texto: str, n: int, g: int, ctx_max: int, pedaco: int, gerador: torch.Generator,
                 variantes: tuple = (None,)) -> dict:
        """-> {variante: [texto continuação] * n}; variante = top-p (None = T 1 puro). Mesmo prefill para todas."""
        ids = [self.bos] + self.tok(ctx_texto)["input_ids"]
        ids = ids[-ctx_max:]
        if self.modelo.config.model_type == "gpt_neox":
            return self._amostrar_neox(ids, n, g, pedaco, gerador, variantes)
        out = self.modelo(input_ids=torch.tensor([ids], device=self.dev), use_cache=True)
        pkv = out.past_key_values
        if hasattr(pkv, "to_legacy_cache"):
            pkv = pkv.to_legacy_cache()
        ult = out.logits[0, -1].float()
        res = {}
        for var in variantes:
            textos = []
            for i in range(0, n, pedaco):
                c = min(pedaco, n - i)
                past = tuple((k.expand(c, *k.shape[1:]).contiguous(), v.expand(c, *v.shape[1:]).contiguous()) for k, v in pkv)
                logits = ult.expand(c, -1)
                toks = []
                for passo in range(g):
                    nxt = self._sortear(logits, var, gerador)
                    toks.append(nxt)
                    if passo == g - 1:
                        break
                    o = self.modelo(input_ids=nxt[:, None], past_key_values=past, use_cache=True)
                    past, logits = o.past_key_values, o.logits[:, -1].float()
                textos += self.tok.batch_decode(torch.stack(toks, 1).tolist(), skip_special_tokens=False,
                                                clean_up_tokenization_spaces=False)
                del past
            res[var] = textos
        return res

    @torch.no_grad()
    def _amostrar_neox(self, ids, n, g, pedaco, gerador, variantes):
        """GPT-NeoX (Pythia) com prefixo COMPARTILHADO: o KV do contexto (1 cópia) é lido por broadcast e só o KV dos
        tokens novos é por amostra. Mesma conta do modeling_gpt_neox (4.43): rotary nas primeiras rotary_ndims
        dimensões, atenção em fp32 com escala 1/sqrt(head), resíduo paralelo. Validado contra o forward HF
        (`validar_neox`)."""
        m = self.modelo.gpt_neox
        L = len(ids)
        out = self.modelo(input_ids=torch.tensor([ids], device=self.dev), use_cache=True)
        pkv = out.past_key_values
        if hasattr(pkv, "to_legacy_cache"):
            pkv = pkv.to_legacy_cache()
        pref = [(k[0].float(), v[0].float()) for k, v in pkv]            # (nh, L, hd)
        ult = out.logits[0, -1].float()
        del out, pkv
        # todas as variantes no mesmo lote: linhas [v·n, (v+1)·n) são da variante v; pedaços de `pedaco` linhas
        linhas = [(vi, var) for vi, var in enumerate(variantes) for _ in range(n)]
        textos = {var: [] for var in variantes}
        for i in range(0, len(linhas), pedaco):
            parte = linhas[i:i + pedaco]
            c = len(parte)
            grupos = {}
            for r, (vi, var) in enumerate(parte):
                grupos.setdefault(var, []).append(r)
            logits = ult.expand(c, -1)
            novos = [([], []) for _ in m.layers]
            toks = []
            for passo in range(g):
                nxt = torch.empty(c, dtype=torch.long, device=self.dev)
                for var, rs in grupos.items():
                    rs_t = torch.tensor(rs, device=self.dev)
                    nxt[rs_t] = self._sortear(logits[rs_t], var, gerador)
                toks.append(nxt)
                if passo == g - 1:
                    break
                logits = self._passo_neox(nxt, L + passo, pref, novos)
            dec = self.tok.batch_decode(torch.stack(toks, 1).tolist(), skip_special_tokens=False,
                                        clean_up_tokenization_spaces=False)
            for (vi, var), t in zip(parte, dec):
                textos[var].append(t)
        return textos

    def _passo_neox(self, nxt, pos, pref, novos):
        m = self.modelo.gpt_neox
        h = m.embed_in(nxt)                                                # (c, H)
        c = h.shape[0]
        for li, camada in enumerate(m.layers):
            at = camada.attention
            nh, hd, rd = at.num_attention_heads, at.head_size, at.rotary_ndims
            qkv = at.query_key_value(camada.input_layernorm(h)).view(c, nh, 3 * hd)
            q, k, v = qkv[..., :hd].float(), qkv[..., hd:2 * hd].float(), qkv[..., 2 * hd:].float()
            inv = at.rotary_emb.inv_freq.float()
            fr = pos * inv
            emb = torch.cat((fr, fr))
            cos, sin = emb.cos(), emb.sin()
            def rot(x):
                xr, xp = x[..., :rd], x[..., rd:]
                x1, x2 = xr[..., :rd // 2], xr[..., rd // 2:]
                return torch.cat((xr * cos + torch.cat((-x2, x1), -1) * sin, xp), -1)
            q, k = rot(q), rot(k)
            novos[li][0].append(k)
            novos[li][1].append(v)
            Kn, Vn = torch.stack(novos[li][0], 1), torch.stack(novos[li][1], 1)   # (c, t, nh, hd)
            Kp, Vp = pref[li]
            esc = 1.0 / (hd ** 0.5)
            sp = torch.einsum("chd,hld->chl", q, Kp) * esc
            sn = torch.einsum("chd,cthd->cht", q, Kn) * esc
            w = torch.softmax(torch.cat((sp, sn), -1), -1)
            o = torch.einsum("chl,hld->chd", w[..., :Kp.shape[1]], Vp) + torch.einsum("cht,cthd->chd", w[..., Kp.shape[1]:], Vn)
            a = at.dense(o.reshape(c, nh * hd).to(h.dtype))
            if camada.use_parallel_residual:
                h = h + a + camada.mlp(camada.post_attention_layernorm(h))
            else:
                h = h + a
                h = h + camada.mlp(camada.post_attention_layernorm(h))
        return self.modelo.embed_out(m.final_layer_norm(h)).float()

    @torch.no_grad()
    def validar_neox(self, texto: str, extra: list) -> float:
        """max |Δlogit| entre o passo próprio e o forward HF completo, ao acrescentar os tokens `extra` ao contexto."""
        ids = [self.bos] + self.tok(texto)["input_ids"]
        out = self.modelo(input_ids=torch.tensor([ids], device=self.dev), use_cache=True)
        pkv = out.past_key_values
        if hasattr(pkv, "to_legacy_cache"):
            pkv = pkv.to_legacy_cache()
        pref = [(k[0].float(), v[0].float()) for k, v in pkv]
        novos = [([], []) for _ in self.modelo.gpt_neox.layers]
        dif = 0.0
        for t, e in enumerate(extra):
            meu = self._passo_neox(torch.tensor([e], device=self.dev), len(ids) + t, pref, novos)[0]
            ref = self.modelo(input_ids=torch.tensor([ids + extra[:t + 1]], device=self.dev)).logits[0, -1].float()
            dif = max(dif, float((meu - ref).abs().max()))
        return dif

    @staticmethod
    def _sortear(logits, top_p, gerador):
        p = torch.softmax(logits, -1)
        if top_p is not None:
            ps, idx = p.sort(-1, descending=True)
            manter = ps.cumsum(-1) - ps < top_p
            ps = ps * manter
            esc = torch.multinomial(ps / ps.sum(-1, keepdim=True), 1, generator=gerador)[:, 0]
            return idx.gather(1, esc[:, None])[:, 0]
        return torch.multinomial(p, 1, generator=gerador)[:, 0]


def preparar_cauda(tl, ids_ctx: list, dec) -> tuple:
    """Acha k0 tal que tl(texto(ids_ctx[k0:])) == ids_ctx[k0:]. -> (texto_cauda, ids_cauda) ou (None, None)."""
    n = len(ids_ctx)
    total = dec(n)
    for volta in (8, 16, 24, 32, 64):
        k0 = max(1, n - volta)
        cauda = total[len(dec(k0)):]
        if tl(cauda, add_special_tokens=False)["input_ids"] == ids_ctx[k0:]:
            return cauda, ids_ctx[k0:]
    return None, None


def retokenizar(tl, cauda: str, ids_cauda: list, conts: list) -> list:
    """-> lista de blocos (tuplas de 4 ids Llama) ou None (inválida), uma por continuação."""
    enc = tl([cauda + c for c in conts], add_special_tokens=False)["input_ids"]
    m = len(ids_cauda)
    out = []
    for r in enc:
        out.append(tuple(r[m:m + 4]) if r[:m] == ids_cauda and len(r) >= m + 4 else None)
    return out
