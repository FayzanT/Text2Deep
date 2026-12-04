"""Model zoo: Model A (Transformer from scratch), BiLSTM ablation, Model B (DistilBERT)."""

from __future__ import annotations

from text2deep.models.base import IntentClassifier, masked_mean_pool
from text2deep.models.bilstm import BiLSTMClassifier
from text2deep.models.transformer import TransformerClassifier


def build_scratch_model(kind: str, vocab_size: int, num_classes: int, **kwargs) -> IntentClassifier:
    """Create a model that is trained from random weights ('transformer' or 'bilstm')."""
    if kind == "transformer":
        return TransformerClassifier(vocab_size=vocab_size, num_classes=num_classes, **kwargs)
    if kind == "bilstm":
        return BiLSTMClassifier(vocab_size=vocab_size, num_classes=num_classes, **kwargs)
    raise ValueError(f"unknown scratch model '{kind}'")


__all__ = ["IntentClassifier", "masked_mean_pool", "TransformerClassifier", "BiLSTMClassifier", "build_scratch_model"]
