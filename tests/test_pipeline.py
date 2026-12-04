"""Fast unit tests (CPU, no downloads): preprocessing, splits, tokenizer, models, metrics.

Run with:  python -m pytest -q
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from text2deep.data import assign_cv_split, assign_grouped_splits, check_no_leakage, load_dealer, subsample_by_source
from text2deep.experiment import scale_epochs_for_fraction
from text2deep.intents import INTENTS, STOP_ID
from text2deep.metrics import calibration_metrics, classification_metrics, fit_temperature, oos_metrics, softmax
from text2deep.stats import has_stop_keyword, paired_template_bootstrap, template_bootstrap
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


def _toy_df(n_sources=40, sources_per_template=5):
    rows = []
    for sid in range(n_sources):
        intent = INTENTS[sid % len(INTENTS)]
        template = f"{intent}:{sid // (len(INTENTS) * sources_per_template)}"
        for v in range(3):
            rows.append({"text": f"message {sid} variant {v}", "intent": intent, "source_id": sid,
                         "template_id": template})
    return pd.DataFrame(rows)


def test_grouped_split_holds_out_whole_templates():
    df = assign_grouped_splits(_toy_df(1000), seen_test_ratio=0.1, seed=1)
    check_no_leakage(df)
    assert set(df.split) == {"train", "val", "test", "test_seen"}
    assert (df.groupby("source_id").split.nunique() == 1).all()
    splits_of_template = df.groupby("template_id").split.agg(set)
    assert all(s <= {"train", "test_seen"} or len(s) == 1 for s in splits_of_template)


def test_split_without_templates_groups_by_source():
    df = assign_grouped_splits(_toy_df(200).drop(columns="template_id"), seed=1)
    check_no_leakage(df)
    assert set(df.split) == {"train", "val", "test"}


def test_leakage_check_rejects_shared_test_template():
    df = assign_grouped_splits(_toy_df(1000), seed=1)
    test_template = df.loc[df.split == "test", "template_id"].iloc[0]
    df.loc[(df.split == "train").idxmax(), "template_id"] = test_template
    with pytest.raises(ValueError, match="templates"):
        check_no_leakage(df)


def test_epoch_scaling_keeps_optimiser_steps():
    train = {"lr": 2e-5, "max_epochs": 10, "patience": 3}
    assert scale_epochs_for_fraction(train, 1.0) == train
    small = scale_epochs_for_fraction(train, 0.1)
    assert small["max_epochs"] == 100 and small["patience"] == 30 and small["lr"] == 2e-5


def test_subsample_keeps_every_intent_and_whole_groups():
    df = assign_grouped_splits(_toy_df(1000), seed=1)
    train = df[df.split == "train"]
    small = subsample_by_source(train, 0.1, seed=0)
    assert set(small.intent) == set(INTENTS)
    assert (small.groupby("source_id").size() == 3).all()
    assert len(small) < len(train)


def test_shipped_dataset_is_valid():
    df = load_dealer("data/dealer_intents.csv")
    assert set(df.intent) == set(INTENTS)
    assert df.groupby("split").size().to_dict().keys() == {"train", "val", "test", "test_seen"}
    for split in ("val", "test"):  # every intent is tested on templates never seen in training
        held_out = df[df.split == split]
        assert set(held_out.intent) == set(INTENTS)
        assert not set(held_out.template_id) & set(df.loc[df.split == "train", "template_id"])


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


def test_handoff_never_includes_a_predicted_stop():
    probs = np.full((2, len(INTENTS)), 0.05)
    probs[0, STOP_ID] = 0.4  # unsure STOP: still honoured, not handed off
    probs[1, 0] = 0.4        # unsure other intent: handed off
    m = classification_metrics(np.array([STOP_ID, 0]), probs, confidence_threshold=0.7)
    assert m["handoff_rate"] == 0.5


def test_oos_metrics_separate_confident_from_flat_logits():
    in_scope = np.eye(len(INTENTS))[[0, 1, 2]] * 8.0
    oos = np.zeros((3, len(INTENTS)))
    m = oos_metrics(in_scope, oos, confidence_threshold=0.7)
    assert m["auroc_msp"] == 1.0 and m["auroc_energy"] == 1.0
    assert m["fpr95_msp"] == 0.0 and m["recall_at_threshold"] == 1.0


def test_temperature_scaling_softens_overconfident_logits_without_changing_predictions():
    rng = np.random.default_rng(0)
    labels = rng.integers(0, len(INTENTS), 400)
    logits = rng.normal(size=(400, len(INTENTS)))
    logits[np.arange(400), labels] += 1.0
    logits *= 6.0  # far too confident for ~60% accuracy
    assert fit_temperature(logits, labels) > 2.0
    m = calibration_metrics(logits, labels, logits, labels, confidence_threshold=0.7)
    assert m["ece_calibrated"] < m["ece"]
    assert (softmax(logits, m["temperature"]).argmax(1) == logits.argmax(1)).all()


def test_stop_keyword_rule():
    assert has_stop_keyword("STOP") and has_stop_keyword("hey unsub pls") and has_stop_keyword("Opt out")
    assert not has_stop_keyword("cancel my appointment") and has_stop_keyword("cancel my appointment", strict=False)


def test_bootstrap_interval_contains_point_and_paired_test_detects_a_clear_gap():
    rng = np.random.default_rng(0)
    true = rng.choice(INTENTS, 300)
    frame = lambda pred: pd.DataFrame({"text": np.arange(300), "true": true, "pred": pred,  # noqa: E731
                                       "template_id": np.arange(300) // 10})
    good = frame(np.where(rng.random(300) < 0.9, true, INTENTS[0]))
    bad = frame(np.where(rng.random(300) < 0.5, true, INTENTS[0]))
    ci = template_bootstrap([good], n_boot=300)
    assert ci["ci_low"] <= ci["macro_f1"] <= ci["ci_high"]
    assert paired_template_bootstrap([good], [bad], n_boot=300)["p_a_not_better"] < 0.01


def test_cv_tests_every_message_exactly_once():
    # Templates of unequal size make the test_seen holdout differ per fold, which is what broke the
    # fold assignment before; with equal sizes the bug did not show.
    df = _toy_df(1000)
    df = df[~((df.source_id % 7 == 0) & (df.source_id > 100))]
    tested_templates, tested_texts = [], []
    for fold in range(5):
        split = assign_cv_split(df, fold, n_folds=5, seed=3)
        check_no_leakage(split)
        test = split[split.split == "test"]
        tested_templates += test["template_id"].unique().tolist()
        tested_texts += test["text"].tolist()
    assert sorted(tested_templates) == sorted(df.template_id.unique())
    assert sorted(tested_texts) == sorted(df.text)
