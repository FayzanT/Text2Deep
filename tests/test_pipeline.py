"""Fast unit tests (CPU, no downloads): preprocessing, splits, tokenizer, models, metrics.

Run with:  python -m pytest -q
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from text2deep.data import assign_grouped_splits, check_no_leakage, load_dealer, subsample_by_source
from text2deep.intents import INTENTS, STOP_ID
from text2deep.metrics import classification_metrics, oos_auroc
from text2deep.models import BiLSTMClassifier, TransformerClassifier
from text2deep.preprocess import normalize, word_tokenize
from text2deep.tokenizer import WordTokenizer


@pytest.mark.parametrize("raw, expected", [
    ("Hi, I'm Sarah. Call 403-555-0199", "hi, i'm <NAME>. call <PHONE>"),
    ("is VIN 1HGCM82633A004352 avail", "is vin <VIN> avail"),
    ("can you do $25k or 30 grand", "can you do <PRICE> or <PRICE>"),
    ("my civic has 80k km", "my civic has 80k km"),  # mileage is not a price
    ("email a.b@x.com", "email <EMAIL>"),
    ("Will you take it", "will you take it"),  # 'will' is not masked as a name
])
def test_normalize(raw, expected):
    assert normalize(raw) == expected


def test_word_tokenize_keeps_tags():
    assert word_tokenize("call <PHONE> tmrw?") == ["call", "<PHONE>", "tmrw", "?"]


def _toy_df(n_sources=40):
    rows = []
    for sid in range(n_sources):
        intent = INTENTS[sid % len(INTENTS)]
        for v in range(3):
            rows.append({"text": f"message {sid} variant {v}", "intent": intent, "source_id": sid})
    return pd.DataFrame(rows)


def test_grouped_split_has_no_leakage():
    df = assign_grouped_splits(_toy_df(200), seed=1)
    check_no_leakage(df)
    assert set(df.split) == {"train", "val", "test"}
    assert (df.groupby("source_id").split.nunique() == 1).all()


def test_subsample_keeps_every_intent_and_whole_groups():
    df = assign_grouped_splits(_toy_df(200), seed=1)
    train = df[df.split == "train"]
    small = subsample_by_source(train, 0.1, seed=0)
    assert set(small.intent) == set(INTENTS)
    assert (small.groupby("source_id").size() == 3).all()
    assert len(small) < len(train)


def test_shipped_dataset_is_valid():
    df = load_dealer("data/dealer_intents.csv")
    assert set(df.intent) == set(INTENTS)
    assert df.groupby("split").size().to_dict().keys() == {"train", "val", "test"}


def test_tokenizer_roundtrip(tmp_path):
    tok = WordTokenizer.build(["is it available", "is it sold", "available"], max_vocab=50, min_freq=1)
    batch = tok.batch_encode(["is it available", "zzz unknown"], max_len=6)
    assert batch["input_ids"].shape == (2, 6)
    assert batch["attention_mask"][0].tolist() == [1, 1, 1, 0, 0, 0]
    assert batch["input_ids"][1, 0].item() == tok.unk_id
    tok.save(tmp_path / "tok.json")
    assert WordTokenizer.load(tmp_path / "tok.json").itos == tok.itos


@pytest.mark.parametrize("cls, kwargs", [
    (TransformerClassifier, {"d_model": 32, "n_layers": 2, "n_heads": 4, "d_ff": 64}),
    (BiLSTMClassifier, {"embed_dim": 32, "hidden_dim": 16, "n_layers": 2}),
])
def test_models_forward_and_ignore_padding(cls, kwargs):
    torch.manual_seed(0)
    model = cls(vocab_size=30, num_classes=10, max_len=8, **kwargs).eval()
    ids = torch.tensor([[5, 6, 7, 0, 0, 0, 0, 0]])
    mask = (ids != 0).long()
    logits = model(ids, mask)
    assert logits.shape == (1, 10)
    # Changing tokens in padded positions must not change the output.
    ids2 = ids.clone()
    ids2[0, 5] = 9
    assert torch.allclose(logits, model(ids2, mask), atol=1e-5)
    model.reset_head(27)
    assert model(ids, mask).shape == (1, 27)


def test_transformer_size_matches_proposal():
    model = TransformerClassifier(vocab_size=4000, num_classes=10)  # config defaults: 4 layers, 4 heads
    n = sum(p.numel() for p in model.parameters())
    assert 2.5e6 < n < 3.5e6, n


def test_metrics():
    y = np.array([0, 1, STOP_ID, STOP_ID])
    probs = np.full((4, len(INTENTS)), 0.01)
    for i, label in enumerate([0, 1, STOP_ID, 2]):
        probs[i, label] = 0.91
    m = classification_metrics(y, probs, confidence_threshold=0.7)
    assert m["accuracy"] == 0.75
    assert m["stop_recall"] == 0.5
    assert m["handoff_rate"] == 0.0
    in_scope = np.eye(len(INTENTS))[[0, 1]] * 0.9 + 0.01
    oos = np.full((2, len(INTENTS)), 0.1)
    assert oos_auroc(in_scope, oos) == 1.0
