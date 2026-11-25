"""Word-level tokenizer for the models trained from scratch (Transformer and BiLSTM).

The vocabulary is built only from training text (dealer train split + Bitext), never from
validation or test text, so it cannot leak evaluation data.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Iterable

import torch

from text2deep.preprocess import word_tokenize


class WordTokenizer:
    """Maps normalised text to fixed-length id sequences (cut or padded to ``max_len``)."""

    PAD = "<pad>"
    UNK = "<unk>"

    def __init__(self, itos: list[str]):
        if itos[:2] != [self.PAD, self.UNK]:
            raise ValueError("vocabulary must start with <pad>, <unk>")
        self.itos = list(itos)
        self.stoi = {tok: i for i, tok in enumerate(self.itos)}
        self.pad_id = 0
        self.unk_id = 1

    @classmethod
    def build(cls, texts: Iterable[str], max_vocab: int, min_freq: int = 2) -> "WordTokenizer":
        """Build a vocabulary of the ``max_vocab`` most frequent tokens seen at least ``min_freq`` times."""
        counts = Counter(tok for text in texts for tok in word_tokenize(text))
        frequent = [tok for tok, c in counts.most_common() if c >= min_freq]
        return cls([cls.PAD, cls.UNK] + frequent[: max_vocab - 2])

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, text: str, max_len: int) -> list[int]:
        """Token ids for one normalised text, truncated to ``max_len`` (at least one token)."""
        ids = [self.stoi.get(tok, self.unk_id) for tok in word_tokenize(text)][:max_len]
        return ids or [self.unk_id]

    def batch_encode(self, texts: list[str], max_len: int) -> dict[str, torch.Tensor]:
        """Encode and pad a list of texts to ``max_len``; returns input_ids and attention_mask."""
        input_ids = torch.full((len(texts), max_len), self.pad_id, dtype=torch.long)
        attention_mask = torch.zeros((len(texts), max_len), dtype=torch.long)
        for row, text in enumerate(texts):
            ids = self.encode(text, max_len)
            input_ids[row, : len(ids)] = torch.tensor(ids)
            attention_mask[row, : len(ids)] = 1
        return {"input_ids": input_ids, "attention_mask": attention_mask}

    def unk_rate(self, texts: list[str]) -> float:
        """Fraction of tokens that map to <unk> (a useful diagnostic for typo-heavy text)."""
        total = unk = 0
        for text in texts:
            for tok in word_tokenize(text):
                total += 1
                unk += tok not in self.stoi
        return unk / max(total, 1)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({"itos": self.itos}), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "WordTokenizer":
        return cls(json.loads(Path(path).read_text(encoding="utf-8"))["itos"])
