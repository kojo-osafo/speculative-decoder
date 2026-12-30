"""A Hugging Face model with a static cache and torch.compile, behind three simple methods."""

import os

os.environ["USE_HUB_KERNELS"] = "NO"  # use the built-in layers instead of downloading optional ones

import torch
from transformers import AutoModelForCausalLM, StaticCache


class FastModel:
    CACHE_SIZE = 512

    def __init__(self, name, device="cuda"):
        self.model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float16, device_map=device).eval()
        self.compiled = torch.compile(self.model.forward, mode="reduce-overhead", fullgraph=True)
        self.cache = StaticCache(config=self.model.config, max_cache_len=self.CACHE_SIZE)
        self.length = 0

    @torch.no_grad()
    def prefill(self, ids):
        self.cache.reset()
        self.model(ids, cache=self.cache, use_cache=True, logits_to_keep=1)  # prompts vary in length, so not compiled
        self.length = ids.shape[1]

    @torch.no_grad()
    def step(self, ids):
        assert self.length + ids.shape[1] <= self.CACHE_SIZE, "The cache is full. Generate fewer tokens."
        torch.compiler.cudagraph_mark_step_begin()
        # A slice remembers the length of the tensor it came from, and torch.compile treats each new length as a new
        # kind of input. A contiguous copy drops that, so every call reuses the same compiled graph.
        ids = ids.clone(memory_format=torch.contiguous_format)
        logits = self.compiled(ids, cache=self.cache, use_cache=True).logits.clone()
        self.length += ids.shape[1]
        return logits

    def rollback(self, n):
        assert 0 <= n <= self.length, f"Can't roll back {n} of {self.length} tokens"
        if n:
            self.cache.crop(-n)
            self.length -= n
