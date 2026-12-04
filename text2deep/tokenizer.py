"""Tokenizers for the models trained from scratch (Transformer and BiLSTM).

* ``WordTokenizer``: one id per word (the proposal's design). A word not in the vocabulary, such as
  a new typo, becomes <unk>.
* ``SubwordTokenizer``: byte-pair encoding (BPE) learned from scratch on the same texts. A new word
  is split into known pieces ("avialable" -> "av ##ial ##able"), so far fewer tokens are lost.

Both vocabularies are built only from training text (dealer training split + Bitext), never from
validation or test text, so they cannot leak evaluation data.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Iterable

import torch

from text2deep.preprocess import TAGS, word_tokenize


class _FixedLengthEncoding:
    """Shared batching for both tokenizers: subclasses implement ``encode`` (text -> ids)."""

    pad_id = 0
    unk_id = 1

    def encode(self, text: str, max_len: int) -> list[int]:
        raise NotImplementedError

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
        ids = [i for text in texts for i in self.encode(text, 10_000)]
        return sum(i == self.unk_id for i in ids) / max(len(ids), 1)


class WordTokenizer(_FixedLengthEncoding):
    """Maps normalised text to fixed-length id sequences (cut or padded to ``max_len``)."""

    PAD = "<pad>"
    UNK = "<unk>"

    def __init__(self, itos: list[str]):
        if itos[:2] != [self.PAD, self.UNK]:
            raise ValueError("vocabulary must start with <pad>, <unk>")
        self.itos = list(itos)
        self.stoi = {tok: i for i, tok in enumerate(self.itos)}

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

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({"kind": "word", "itos": self.itos}), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "WordTokenizer":
        return cls(json.loads(Path(path).read_text(encoding="utf-8"))["itos"])


class SubwordTokenizer(_FixedLengthEncoding):
    """BPE over our word tokens, trained from scratch with the Hugging Face ``tokenizers`` library.

    Text is first split by ``word_tokenize`` (so masking tags such as <NAME> stay whole), then each
    word is split into BPE pieces; continuation pieces start with "##". <pad>=0, <unk>=1 as above.
    """

    PAD = WordTokenizer.PAD
    UNK = WordTokenizer.UNK

    def __init__(self, tokenizer):
        self._tok = tokenizer
        if (tokenizer.token_to_id(self.PAD), tokenizer.token_to_id(self.UNK)) != (0, 1):
            raise ValueError("vocabulary must start with <pad>, <unk>")
        self.itos = [tokenizer.id_to_token(i) for i in range(tokenizer.get_vocab_size())]

    @classmethod
    def build(cls, texts: Iterable[str], max_vocab: int, min_freq: int = 2) -> "SubwordTokenizer":
        """Learn up to ``max_vocab`` BPE pieces from merges seen at least ``min_freq`` times."""
        from tokenizers import Tokenizer, models, pre_tokenizers, trainers

        tok = Tokenizer(models.BPE(unk_token=cls.UNK, continuing_subword_prefix="##"))
        tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
        trainer = trainers.BpeTrainer(vocab_size=max_vocab, min_frequency=min_freq,
                                      special_tokens=[cls.PAD, cls.UNK, *TAGS], continuing_subword_prefix="##",
                                      show_progress=False)
        tok.train_from_iterator((" ".join(word_tokenize(t)) for t in texts), trainer)
        return cls(tok)

    def __len__(self) -> int:
        return self._tok.get_vocab_size()

    def encode(self, text: str, max_len: int) -> list[int]:
        """Piece ids for one normalised text, truncated to ``max_len`` (at least one token)."""
        ids = self._tok.encode(" ".join(word_tokenize(text))).ids[:max_len]
        return ids or [self.unk_id]

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({"kind": "bpe", "tokenizer": self._tok.to_str()}), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "SubwordTokenizer":
        from tokenizers import Tokenizer

        return cls(Tokenizer.from_str(json.loads(Path(path).read_text(encoding="utf-8"))["tokenizer"]))


TOKENIZERS = {"word": WordTokenizer, "bpe": SubwordTokenizer}


def load_tokenizer(path: str | Path) -> WordTokenizer | SubwordTokenizer:
    """Load either tokenizer from a file written by its ``save`` (files without a kind are word-level)."""
    kind = json.loads(Path(path).read_text(encoding="utf-8")).get("kind", "word")
    return TOKENIZERS[kind].load(path)
