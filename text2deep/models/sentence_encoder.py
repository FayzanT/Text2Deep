"""Frozen sentence encoder for the embedding baselines (``embed_lr``): pretrained encoder + logistic regression.

Reused: a pretrained sentence encoder from Hugging Face (``all-MiniLM-L6-v2``, 22.7M, Apache-2.0;
``all-mpnet-base-v2``, 110M, Apache-2.0; ``bge-small-en-v1.5``, 33M, MIT). Ours: the pooling each model
documents (mean pooling for the sentence-transformers models, the first token for BGE), L2
normalisation, and the logistic-regression head trained on the embeddings. The encoder is never
updated, so these baselines ask how far general sentence meaning alone carries the task, the approach
behind SetFit and semantic routers (Casanueva et al., 2020, found frozen sentence encoders strong for
few-shot intents).
"""

from __future__ import annotations

import numpy as np
import torch

from text2deep.models.base import masked_mean_pool


class SentenceEncoder:
    """Text -> unit-length sentence embedding, in batches, without gradients."""

    def __init__(self, name: str, device: torch.device, max_len: int = 48, pooling: str = "mean"):
        from transformers import AutoModel, AutoTokenizer

        if pooling not in {"mean", "cls"}:
            raise ValueError("pooling must be 'mean' or 'cls'")
        self.name = name
        self.pooling = pooling
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = AutoModel.from_pretrained(name).to(device).eval()
        self.device = device
        self.max_len = max_len

    def to(self, device: torch.device) -> "SentenceEncoder":
        self.model.to(device)
        self.device = device
        return self

    def save(self, directory) -> None:
        """Write the encoder and its tokenizer, so a checkpoint is self-contained."""
        self.model.save_pretrained(directory)
        self.tokenizer.save_pretrained(directory)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.model.parameters())

    @torch.no_grad()
    def embed(self, texts: list[str], batch_size: int = 128) -> np.ndarray:
        out = []
        for start in range(0, len(texts), batch_size):
            enc = self.tokenizer(texts[start:start + batch_size], padding=True, truncation=True,
                                 max_length=self.max_len, return_tensors="pt").to(self.device)
            hidden = self.model(**enc).last_hidden_state
            pooled = hidden[:, 0] if self.pooling == "cls" else masked_mean_pool(hidden, enc["attention_mask"])
            out.append(torch.nn.functional.normalize(pooled, dim=-1).float().cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, self.model.config.hidden_size), dtype=np.float32)
