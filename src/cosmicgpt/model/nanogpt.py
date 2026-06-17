"""A compact, self-contained nanoGPT-style transformer with a KV cache.

Adapted from Andrej Karpathy's nanoGPT (MIT). Trimmed to the essentials needed as
the model-under-test for fault injection: a char-level GPT with incremental,
KV-cached autoregressive ``generate``. The cache is a first-class, corruptible piece
of state (see ``faults`` / ``KVCache``). No training utilities live here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.nn import functional as F


@dataclass
class GPTConfig:
    block_size: int = 256
    vocab_size: int = 65
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 128
    dropout: float = 0.0
    bias: bool = True


class KVCache:
    """Per-layer key/value cache. A corruptible memory region.

    ``k[layer]`` / ``v[layer]`` have shape ``(B, n_head, T, head_dim)`` and grow by one
    along ``T`` each decode step. Mutating an entry in place persists for every future
    step that attends to it — which is exactly why a transient particle strike on the
    cache produces a lasting effect.
    """

    def __init__(self, n_layer: int):
        self.k: list[torch.Tensor | None] = [None] * n_layer
        self.v: list[torch.Tensor | None] = [None] * n_layer
        self.t = 0  # committed sequence length (for position bookkeeping)

    def append(self, layer: int, k: torch.Tensor, v: torch.Tensor):
        # Store contiguous so the cache can be flattened/mutated in place by injectors
        # (k/v come from a transpose and are otherwise non-contiguous).
        if self.k[layer] is None:
            self.k[layer], self.v[layer] = k.contiguous(), v.contiguous()
        else:
            self.k[layer] = torch.cat([self.k[layer], k], dim=2).contiguous()
            self.v[layer] = torch.cat([self.v[layer], v], dim=2).contiguous()
        return self.k[layer], self.v[layer]

    def length(self) -> int:
        return 0 if self.k[0] is None else self.k[0].size(2)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        self.c_attn = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=cfg.bias)
        self.c_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=cfg.bias)
        self.n_head = cfg.n_head
        self.n_embd = cfg.n_embd

    def forward(self, x, cache: KVCache | None = None, layer_idx: int = 0):
        B, T, C = x.size()
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        if cache is not None:
            k, v = cache.append(layer_idx, k, v)
        Tk = k.size(2)
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
        # Causal mask: query i (abs pos Tk-T+i) attends keys 0..Tk-T+i.
        mask = torch.tril(torch.ones(T, Tk, device=x.device), diagonal=Tk - T)
        att = att.masked_fill(mask == 0, float("-inf"))
        att = F.softmax(att, dim=-1)
        y = (att @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.c_proj(y)


class MLP(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.c_fc = nn.Linear(cfg.n_embd, 4 * cfg.n_embd, bias=cfg.bias)
        self.gelu = nn.GELU()
        self.c_proj = nn.Linear(4 * cfg.n_embd, cfg.n_embd, bias=cfg.bias)

    def forward(self, x):
        return self.c_proj(self.gelu(self.c_fc(x)))


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.ln_1 = nn.LayerNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.ln_2 = nn.LayerNorm(cfg.n_embd)
        self.mlp = MLP(cfg)

    def forward(self, x, cache: KVCache | None = None, layer_idx: int = 0):
        x = x + self.attn(self.ln_1(x), cache, layer_idx)
        x = x + self.mlp(self.ln_2(x))
        return x


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.config = cfg
        self.transformer = nn.ModuleDict(
            dict(
                wte=nn.Embedding(cfg.vocab_size, cfg.n_embd),
                wpe=nn.Embedding(cfg.block_size, cfg.n_embd),
                h=nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)]),
                ln_f=nn.LayerNorm(cfg.n_embd),
            )
        )
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.transformer.wte.weight = self.lm_head.weight  # weight tying

    def forward(self, idx, cache: KVCache | None = None):
        B, T = idx.size()
        pos_start = cache.t if cache is not None else 0
        pos = torch.arange(pos_start, pos_start + T, dtype=torch.long, device=idx.device)
        pos = pos.clamp(max=self.config.block_size - 1)  # guard long runs (skeleton)
        x = self.transformer.wte(idx) + self.transformer.wpe(pos)
        for i, block in enumerate(self.transformer.h):
            x = block(x, cache, i)
        if cache is not None:
            cache.t += T
        x = self.transformer.ln_f(x)
        return self.lm_head(x)

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None, generator=None,
                 step_hook=None, cache_hook=None, use_cache=True, emit_hook=None):
        cache = KVCache(self.config.n_layer) if use_cache else None
        for step in range(max_new_tokens):
            if step_hook is not None:
                step_hook(step)
            # Corrupt already-cached entries before this step consumes them.
            if cache is not None and cache.length() > 0 and cache_hook is not None:
                cache_hook(step, cache)

            if cache is None:
                idx_cond = idx[:, -self.config.block_size :]
                logits = self(idx_cond)[:, -1, :]
            elif step == 0:
                logits = self(idx, cache=cache)[:, -1, :]      # prefill the prompt
            else:
                logits = self(idx[:, -1:], cache=cache)[:, -1, :]  # one new token

            if not torch.isfinite(logits).all():
                # A corrupted pass can yield NaN/Inf logits; degrade to a deterministic
                # garbage token rather than crashing the loop.
                logits = torch.nan_to_num(logits, nan=0.0, posinf=0.0, neginf=0.0)
            logits = logits / max(temperature, 1e-6)
            # Full-vocab distribution for trace metrics (before top-k masking).
            metric_probs = F.softmax(logits, dim=-1)
            masked = logits
            if top_k is not None:
                masked = logits.clone()
                vtop, _ = torch.topk(masked, min(top_k, masked.size(-1)))
                masked[masked < vtop[:, [-1]]] = float("-inf")
            probs = F.softmax(masked, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1, generator=generator)
            if emit_hook is not None:
                emit_hook(step, metric_probs[0], int(idx_next[0].item()))
            idx = torch.cat((idx, idx_next), dim=1)
        return idx
