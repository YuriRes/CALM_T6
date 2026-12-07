"""GPT-2 com prefixo COMPARTILHADO para amostrar muitas continuações curtas (r4_B-intrabloco).

O KV do contexto (1 cópia, batch 1) é lido por broadcast; só o KV dos tokens novos é por amostra. Mesma conta do
modeling_gpt2 (transformers 4.43): ln_1 → c_attn → atenção escalada por 1/sqrt(d_head), causal → c_proj → resíduo →
ln_2 → MLP → resíduo; ln_f; lm_head. A atenção é feita em fp32. Validado contra o forward do HF em `validar`.
"""
from __future__ import annotations

import math

import torch


class GPT2Prefixo:
    def __init__(self, nome_hf: str = "gpt2", dev: str = "cuda", dtype=torch.float16):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(nome_hf)
        self.modelo = AutoModelForCausalLM.from_pretrained(nome_hf, torch_dtype=dtype).to(dev).eval()
        self.dev, self.dtype = dev, dtype
        self.bos = self.tok.bos_token_id
        cfg = self.modelo.config
        self.nh, self.D = cfg.n_head, cfg.n_embd
        self.hd = self.D // self.nh

    @torch.no_grad()
    def prefill(self, ids: list):
        out = self.modelo(input_ids=torch.tensor([ids], device=self.dev), use_cache=True)
        pkv = out.past_key_values
        if hasattr(pkv, "to_legacy_cache"):
            pkv = pkv.to_legacy_cache()
        pref = [(k[0].float(), v[0].float()) for k, v in pkv]          # (nh, L, hd)
        return pref, out.logits[0].float(), len(ids)

    @torch.no_grad()
    def passo(self, tok: torch.Tensor, pref, novos: list, pos: int) -> torch.Tensor:
        """tok (c,) do passo atual na posição absoluta `pos`; novos = lista por camada de (k, v) (c, nh, t, hd) ou None.
        Atualiza `novos` in place e devolve logits (c, V) em fp32."""
        m = self.modelo.transformer
        c = tok.shape[0]
        x = m.wte(tok[:, None]) + m.wpe(torch.full((c, 1), pos, device=self.dev, dtype=torch.long))
        esc = 1.0 / math.sqrt(self.hd)
        for i, blk in enumerate(m.h):
            h = blk.ln_1(x)
            q, k, v = blk.attn.c_attn(h).split(self.D, dim=2)
            q = q.view(c, 1, self.nh, self.hd).transpose(1, 2).float()
            k = k.view(c, 1, self.nh, self.hd).transpose(1, 2).float()
            v = v.view(c, 1, self.nh, self.hd).transpose(1, 2).float()
            if novos[i] is not None:
                k = torch.cat([novos[i][0], k], 2)
                v = torch.cat([novos[i][1], v], 2)
            novos[i] = (k, v)
            Kp, Vp = pref[i]
            sp = torch.einsum("cnqd,nld->cnql", q, Kp) * esc
            sn = torch.einsum("cnqd,cnld->cnql", q, k) * esc
            w = torch.softmax(torch.cat([sp, sn], -1), -1)
            L = Kp.shape[1]
            a = torch.einsum("cnql,nld->cnqd", w[..., :L], Vp) + torch.einsum("cnql,cnld->cnqd", w[..., L:], v)
            a = a.transpose(1, 2).reshape(c, 1, self.D).to(self.dtype)
            x = x + blk.attn.c_proj(a)
            x = x + blk.mlp(blk.ln_2(x))
        x = m.ln_f(x)
        return self.modelo.lm_head(x)[:, 0].float()

    @torch.no_grad()
    def amostrar_ids(self, pref, ult: torch.Tensor, L: int, n: int, g: int, pedaco: int, gerador) -> torch.Tensor:
        """n continuações de g tokens (T = 1 puro) a partir do prefixo -> (n, g) ids."""
        saidas = []
        for i in range(0, n, pedaco):
            c = min(pedaco, n - i)
            logits = ult.expand(c, -1)
            novos = [None] * len(self.modelo.transformer.h)
            toks = []
            for s in range(g):
                nxt = torch.multinomial(torch.softmax(logits, -1), 1, generator=gerador)[:, 0]
                toks.append(nxt)
                if s == g - 1:
                    break
                logits = self.passo(nxt, pref, novos, L + s)
            saidas.append(torch.stack(toks, 1))
        return torch.cat(saidas)

    @torch.no_grad()
    def amostrar_textos(self, ctx_texto: str, n: int, g: int, ctx_max: int, pedaco: int, gerador) -> list:
        ids = ([self.bos] + self.tok(ctx_texto)["input_ids"])[-ctx_max:]
        pref, lg, L = self.prefill(ids)
        out = self.amostrar_ids(pref, lg[-1], L, n, g, pedaco, gerador)
        return self.tok.batch_decode(out.tolist(), skip_special_tokens=False, clean_up_tokenization_spaces=False)

    @torch.no_grad()
    def validar(self, texto: str, n: int = 4, g: int = 6, semente: int = 0) -> dict:
        """Compara os logits do caminho com prefixo compartilhado com o forward HF da sequência inteira."""
        ids = [self.bos] + self.tok(texto)["input_ids"][-100:]
        pref, lg, L = self.prefill(ids)
        gen = torch.Generator(device=self.dev).manual_seed(semente)
        conts = self.amostrar_ids(pref, lg[-1], L, n, g, n, gen)
        novos = [None] * len(self.modelo.transformer.h)
        meus = []
        for s in range(g - 1):
            meus.append(self.passo(conts[:, s], pref, novos, L + s))
        full = torch.cat([torch.tensor([ids], device=self.dev).expand(n, -1), conts], 1)
        ref = self.modelo(input_ids=full).logits.float()[:, L:L + g - 1]
        meus = torch.stack(meus, 1)
        lp_m, lp_r = torch.log_softmax(meus, -1), torch.log_softmax(ref, -1)
        return {"max_abs_dif_logprob": float((lp_m - lp_r).abs().max()),
                "max_abs_dif_logprob_top": float((lp_m - lp_r).gather(-1, ref.argmax(-1, keepdim=True)).abs().max()),
                "argmax_igual": float((meus.argmax(-1) == ref.argmax(-1)).float().mean())}
