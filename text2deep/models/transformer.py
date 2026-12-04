"""Model A: a small Transformer encoder written from scratch in PyTorch, following Vaswani et al. [1].

Only basic layers (nn.Linear, nn.Embedding, nn.LayerNorm, nn.Dropout) are reused; multi-head
self-attention, the encoder block, positional encodings and pooling are implemented here.

Differences from the original paper, with reasons:
* Pre-LayerNorm blocks (LayerNorm before attention/FFN) instead of post-LN: trains stably from random
  weights on small data without a long learning-rate warmup (Xiong et al., 2020).
* Encoder only, with masked mean pooling + softmax head, since the task is sequence classification.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from text2deep.models.base import IntentClassifier, masked_mean_pool


class MultiHeadSelfAttention(nn.Module):
    """Scaled dot-product attention over ``n_heads`` heads; padding positions are never attended to."""

    def __init__(self, d_model: int, n_heads: int, dropout: float):
        super().__init__()
        if d_model % n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out = nn.Linear(d_model, d_model)
        self.attn_dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        batch, seq_len, d_model = x.shape
        # (B, T, 3, H, Dh) -> 3 x (B, H, T, Dh)
        q, k, v = self.qkv(x).view(batch, seq_len, 3, self.n_heads, self.d_head).permute(2, 0, 3, 1, 4)
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.d_head)  # (B, H, T, T)
        key_is_pad = attention_mask[:, None, None, :] == 0
        scores = scores.masked_fill(key_is_pad, torch.finfo(scores.dtype).min)
        weights = self.attn_dropout(scores.softmax(dim=-1))
        context = (weights @ v).transpose(1, 2).reshape(batch, seq_len, d_model)
        return self.out(context)


class EncoderBlock(nn.Module):
    """Pre-LN Transformer block: x + Attn(LN(x)), then x + FFN(LN(x))."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadSelfAttention(d_model, n_heads, dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_ff, d_model))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        x = x + self.dropout(self.attn(self.norm1(x), attention_mask))
        return x + self.dropout(self.ffn(self.norm2(x)))


def sinusoidal_positions(max_len: int, d_model: int) -> torch.Tensor:
    """Fixed sine/cosine positional encodings from [1], shape (max_len, d_model)."""
    position = torch.arange(max_len).unsqueeze(1)
    div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
    pe = torch.zeros(max_len, d_model)
    pe[:, 0::2] = torch.sin(position * div)
    pe[:, 1::2] = torch.cos(position * div)
    return pe


class TransformerClassifier(IntentClassifier):
    """Token embedding + sinusoidal positions -> N encoder blocks -> LayerNorm -> mean pool -> head."""

    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        d_model: int = 256,
        n_layers: int = 4,
        n_heads: int = 4,
        d_ff: int = 512,
        dropout: float = 0.1,
        max_len: int = 48,
        pad_id: int = 0,
    ):
        super().__init__(hidden_size=d_model, num_classes=num_classes, head_dropout=dropout)
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.register_buffer("positions", sinusoidal_positions(max_len, d_model), persistent=False)
        self.embed_dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(EncoderBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers))
        self.final_norm = nn.LayerNorm(d_model)
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
        nn.init.normal_(self.embedding.weight, std=self.d_model**-0.5)
        with torch.no_grad():
            self.embedding.weight[self.embedding.padding_idx].zero_()

    def encode(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        seq_len = input_ids.size(1)
        x = self.embedding(input_ids) * math.sqrt(self.d_model) + self.positions[:seq_len]
        x = self.embed_dropout(x)
        for block in self.blocks:
            x = block(x, attention_mask)
        return masked_mean_pool(self.final_norm(x), attention_mask)
