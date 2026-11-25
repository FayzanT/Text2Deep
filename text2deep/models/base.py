"""Shared pieces for every neural intent classifier: an encoder, mean pooling and a softmax head."""

from __future__ import annotations

import torch
from torch import nn


def masked_mean_pool(hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Average token vectors over real (non-padding) positions. hidden: (B, T, D), mask: (B, T)."""
    mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
    return (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)


class IntentClassifier(nn.Module):
    """Base class: subclasses implement ``encode`` (token ids -> one vector per message).

    The classification head is a dropout + linear layer; softmax is applied in the loss / at
    inference. ``reset_head`` swaps the head, which is how the Bitext-pretrained encoder (27 intents)
    is reused for the 10 dealership intents.
    """

    hidden_size: int

    def __init__(self, hidden_size: int, num_classes: int, head_dropout: float):
        super().__init__()
        self.hidden_size = hidden_size
        self.head_dropout = nn.Dropout(head_dropout)
        self.head = nn.Linear(hidden_size, num_classes)

    def encode(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Return unnormalised logits of shape (B, num_classes)."""
        return self.head(self.head_dropout(self.encode(input_ids, attention_mask)))

    def reset_head(self, num_classes: int) -> None:
        """Replace the output layer with a freshly initialised one for ``num_classes`` classes."""
        device = self.head.weight.device
        self.head = nn.Linear(self.hidden_size, num_classes).to(device)
