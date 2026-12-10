"""Sentence embeddings for Pahara's semantic cache.

The gateway sends the REDACTED last user message ("Is [[PAN_1]] linked to
my account?"), never raw personal data, and gets back a unit vector. Two
questions whose vectors are close (cosine >= threshold) can share a cached
answer, provided their numbers and placeholders also match exactly (the
gateway checks that part).

Default model: paraphrase-multilingual-MiniLM-L12-v2 (118M parameters, 384
dimensions, 50+ languages including Hindi), mean-pooled, as in
sentence-transformers. Only transformers + torch are needed.
"""
from __future__ import annotations

import torch
from transformers import AutoModel, AutoTokenizer

DEFAULT_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


class Embedder:
    def __init__(self, name: str = DEFAULT_MODEL, device: str = "cpu", max_length: int = 256):
        self.name = name
        self.device = device
        self.max_length = max_length
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModel.from_pretrained(name).to(device).eval()

    @torch.inference_mode()
    def embed(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), batch_size):
            enc = self.tok(texts[i:i + batch_size], padding=True, truncation=True,
                           max_length=self.max_length, return_tensors="pt").to(self.device)
            hidden = self.model(**enc).last_hidden_state            # (B, T, H)
            mask = enc["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            vec = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)  # mean over real tokens
            vec = torch.nn.functional.normalize(vec, dim=-1)
            out.extend(vec.cpu().tolist())
        return out

    def info(self) -> dict:
        return {"model": self.name, "dim": self.model.config.hidden_size}


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))  # inputs are unit vectors
