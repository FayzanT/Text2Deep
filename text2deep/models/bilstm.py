"""BiLSTM ablation: a recurrent encoder of about the same size as Model A (proposal, Table 2)."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from text2deep.models.base import IntentClassifier, masked_mean_pool


class BiLSTMClassifier(IntentClassifier):
    """Embedding -> stacked bidirectional LSTM -> masked mean pool over time -> head."""

    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        embed_dim: int = 256,
        hidden_dim: int = 224,
        n_layers: int = 2,
        dropout: float = 0.3,
        pad_id: int = 0,
        max_len: int = 48,  # accepted for a uniform constructor; LSTMs need no position table
    ):
        super().__init__(hidden_size=2 * hidden_dim, num_classes=num_classes, head_dropout=dropout)
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        self.embed_dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            embed_dim,
            hidden_dim,
            num_layers=n_layers,
            bidirectional=True,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0.0,
        )

    def encode(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        lengths = attention_mask.sum(dim=1).clamp(min=1).cpu()
        x = self.embed_dropout(self.embedding(input_ids))
        packed = pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        out, _ = self.lstm(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=input_ids.size(1))
        return masked_mean_pool(out, attention_mask)
