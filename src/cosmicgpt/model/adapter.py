"""ModelAdapter: a hookable wrapper around nanoGPT.

For the walking skeleton it owns the model, the char-level vocab, and the
generate loop, and exposes the model's weights as *addressable fault sites*. It
deliberately wraps nanoGPT rather than forking it, so later stages can add
activation hooks and KV/logit injection here without touching the model code.
"""

from __future__ import annotations

import copy
import string

import torch

from .nanogpt import GPT, GPTConfig

# A small, fixed character vocabulary so the skeleton runs with zero data files.
DEFAULT_CHARS = string.ascii_lowercase + " .,\n'"


class ModelAdapter:
    def __init__(self, model: GPT, chars: str = DEFAULT_CHARS, device: str = "cpu"):
        self.model = model.to(device).eval()
        self.device = device
        self.chars = chars
        self.stoi = {c: i for i, c in enumerate(chars)}
        self.itos = {i: c for i, c in enumerate(chars)}

    # --- construction -----------------------------------------------------
    @classmethod
    def build(
        cls,
        *,
        seed: int = 1337,
        chars: str = DEFAULT_CHARS,
        checkpoint: str | None = None,
        device: str = "cpu",
        **cfg_overrides,
    ) -> "ModelAdapter":
        """Build a fresh seeded model, or load a checkpoint if one is given."""
        if checkpoint:
            ckpt = torch.load(checkpoint, map_location=device)
            cfg = GPTConfig(**ckpt["config"])
            model = GPT(cfg)
            model.load_state_dict(ckpt["model"])
            return cls(model, chars=ckpt.get("chars", chars), device=device)

        torch.manual_seed(seed)
        cfg = GPTConfig(vocab_size=len(chars), **cfg_overrides)
        model = GPT(cfg)
        return cls(model, chars=chars, device=device)

    def clone(self) -> "ModelAdapter":
        """A deep, independent copy — the clean baseline we mutate against."""
        return ModelAdapter(copy.deepcopy(self.model), chars=self.chars, device=self.device)

    # --- tokenization -----------------------------------------------------
    def encode(self, text: str) -> list[int]:
        return [self.stoi.get(c, 0) for c in text.lower() if c in self.stoi or c.lower() in self.stoi]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.itos.get(int(i), "�") for i in ids)

    # --- inference --------------------------------------------------------
    def generate(self, prompt: str, max_new_tokens: int = 200, *, seed: int = 0,
                 temperature: float = 0.8, top_k: int | None = 40, step_hook=None,
                 cache_hook=None, use_cache: bool = True) -> list[int]:
        ids = self.encode(prompt) or [0]
        idx = torch.tensor([ids], dtype=torch.long, device=self.device)
        gen = torch.Generator(device=self.device).manual_seed(seed)
        out = self.model.generate(
            idx, max_new_tokens, temperature=temperature, top_k=top_k, generator=gen,
            step_hook=step_hook, cache_hook=cache_hook, use_cache=use_cache,
        )
        return out[0].tolist()

    def generate_traced(self, prompt: str, max_new_tokens: int = 200, *, seed: int = 0,
                        temperature: float = 0.8, top_k: int | None = 40, step_hook=None,
                        cache_hook=None, use_cache: bool = True):
        """Like ``generate`` but also returns per-step ``(token, full_prob_distribution)``."""
        import numpy as np

        ids = self.encode(prompt) or [0]
        idx = torch.tensor([ids], dtype=torch.long, device=self.device)
        gen = torch.Generator(device=self.device).manual_seed(seed)
        steps: list[tuple[int, "np.ndarray"]] = []

        def emit(step, probs_row, token):
            steps.append((token, probs_row.detach().to("cpu").numpy()))

        out = self.model.generate(
            idx, max_new_tokens, temperature=temperature, top_k=top_k, generator=gen,
            step_hook=step_hook, cache_hook=cache_hook, use_cache=use_cache, emit_hook=emit,
        )
        return out[0].tolist(), steps

    # --- fault-site enumeration ------------------------------------------
    def weight_tensors(self) -> dict[str, torch.Tensor]:
        return {n: p for n, p in self.model.named_parameters()}

    def total_bits(self) -> int:
        return sum(p.numel() * p.element_size() * 8 for p in self.model.parameters())
