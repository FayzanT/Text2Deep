"""Loading, splitting and batching of the dealer, Bitext and CLINC150 datasets."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from text2deep.intents import INTENTS, LABEL2ID
from text2deep.preprocess import normalize

SPLITS = ("train", "val", "test", "test_seen")

# Maps a list of normalised texts to model inputs (input_ids, attention_mask).
EncodeFn = Callable[[list[str]], dict[str, torch.Tensor]]


# --------------------------------------------------------------------------- dealer dataset


def _template_of_source(df: pd.DataFrame) -> pd.Series:
    """source_id -> template id (each base message is its own template if the CSV has no template_id)."""
    if "template_id" in df.columns:
        return df.groupby("source_id")["template_id"].first().astype(str)
    sources = df["source_id"].unique()
    return pd.Series(sources, index=sources).astype(str)


def _assign_by_template_role(df: pd.DataFrame, template_roles, seen_test_ratio: float, seed: int) -> pd.DataFrame:
    """Shared split logic. ``template_roles(templates)`` maps one intent's shuffled templates to
    train/val/test; ``seen_test_ratio`` of the training-template base messages then go to test_seen."""
    rng = np.random.default_rng(seed)
    has_templates = "template_id" in df.columns
    template_of = _template_of_source(df)
    split_of_source: dict[int, str] = {}
    for intent in sorted(df["intent"].unique()):
        sources = sorted(df.loc[df.intent == intent, "source_id"].unique())
        templates = np.array(sorted({template_of[s] for s in sources}))
        rng.shuffle(templates)
        role = template_roles(templates)
        train_sources = np.array([s for s in sources if role[template_of[s]] == "train"])
        rng.shuffle(train_sources)
        n_seen = int(round(seen_test_ratio * len(train_sources))) if has_templates else 0
        seen_holdout = set(train_sources[:n_seen].tolist())
        for s in sources:
            split_of_source[int(s)] = "test_seen" if s in seen_holdout else role[template_of[s]]
    df = df.copy()
    df["split"] = df["source_id"].map(split_of_source)
    return df


def assign_grouped_splits(df: pd.DataFrame, ratios=(0.70, 0.15, 0.15), seen_test_ratio: float = 0.10,
                          seed: int = 42) -> pd.DataFrame:
    """Assign train/val/test/test_seen, grouped by phrasing template within each intent (stratified).

    ``ratios`` are the shares of each intent's templates (``template_id``) given to train/val/test,
    so val and test contain only phrasings that never appear in training: they measure how a model
    handles new wording, not new slot values in a wording it memorised. ``seen_test_ratio`` of the
    base messages of the training templates go to ``test_seen`` (seen phrasing, new slot values),
    which shows how much of a score comes from memorised templates. Every rewrite of a base message
    (``source_id``) stays with it. Without a ``template_id`` column each base message is its own
    template and ``test_seen`` stays empty.
    """
    def roles(templates):
        n_val = max(1, int(round(ratios[1] * len(templates))))
        n_test = max(1, int(round(ratios[2] * len(templates))))
        return {t: "val" if i < n_val else "test" if i < n_val + n_test else "train" for i, t in enumerate(templates)}

    return _assign_by_template_role(df, roles, seen_test_ratio, seed)


def assign_cv_split(df: pd.DataFrame, fold: int, n_folds: int = 5, seen_test_ratio: float = 0.10,
                    seed: int = 42) -> pd.DataFrame:
    """Split for fold ``fold`` of a template-grouped k-fold cross-validation (stratified by intent).

    Each intent's templates are dealt into ``n_folds`` folds. Fold ``fold`` is the test set, the next
    fold is the validation set (for early stopping) and the rest is training data. Over all folds every
    template, and so every message, is tested exactly once. The fold assignment depends only on
    ``seed``, so all models see the same folds.
    """
    if not 0 <= fold < n_folds:
        raise ValueError(f"fold must be in [0, {n_folds})")
    # The folds come from their own generator. The shared one in _assign_by_template_role also draws
    # the test_seen holdout, whose size differs per fold, so its later template shuffles would differ
    # per fold and the folds would overlap instead of partitioning the templates.
    fold_rng = np.random.default_rng(seed)
    template_of = _template_of_source(df)
    fold_of: dict = {}
    for intent in sorted(df["intent"].unique()):
        templates = np.array(sorted({template_of[s] for s in df.loc[df.intent == intent, "source_id"].unique()}))
        fold_rng.shuffle(templates)
        fold_of.update({t: i % n_folds for i, t in enumerate(templates)})

    def roles(templates):
        return {t: "test" if fold_of[t] == fold else "val" if fold_of[t] == (fold + 1) % n_folds else "train"
                for t in templates}

    return _assign_by_template_role(df, roles, seen_test_ratio, seed)


def check_no_leakage(df: pd.DataFrame) -> None:
    """Raise if a base message, a held-out template or an identical normalised text crosses splits.

    A template may be shared only by train and test_seen (by design); val and test templates must
    appear in that split alone.
    """
    per_source = df.groupby("source_id")["split"].nunique()
    if (per_source > 1).any():
        raise ValueError(f"source_ids split across sets: {per_source[per_source > 1].index.tolist()[:10]}")
    if "template_id" in df.columns:
        per_template = df.groupby("template_id")["split"].agg(set)
        crossing = [t for t, s in per_template.items() if len(s) > 1 and not s <= {"train", "test_seen"}]
        if crossing:
            raise ValueError(f"held-out templates also appear in another split: {crossing[:10]}")
    norm = df["text"].map(normalize)
    per_text = df.assign(norm=norm).groupby("norm")["split"].nunique()
    leaked = per_text[per_text > 1]
    if len(leaked):
        raise ValueError(f"{len(leaked)} identical texts appear in more than one split, e.g. {leaked.index[0]!r}")


def load_dealer(path: str | Path, split_seed: int = 42, ratios=(0.70, 0.15, 0.15),
                seen_test_ratio: float = 0.10) -> pd.DataFrame:
    """Load the dealer CSV, validate labels, add ``norm`` (normalised text) and ``label`` (int id).

    Uses the ``split`` column if present (the frozen split shipped with the data), otherwise
    computes a template-grouped split with ``split_seed`` (see ``assign_grouped_splits``).
    """
    df = pd.read_csv(path)
    missing = {"text", "intent", "source_id"} - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing columns {missing}")
    unknown = set(df["intent"]) - set(INTENTS)
    if unknown:
        raise ValueError(f"unknown intents in {path}: {unknown}")
    if "split" not in df.columns or df["split"].isna().any():
        df = assign_grouped_splits(df, ratios, seen_test_ratio, split_seed)
    check_no_leakage(df)
    df["norm"] = df["text"].map(normalize)
    df["label"] = df["intent"].map(LABEL2ID)
    return df


def subsample_by_source(train_df: pd.DataFrame, fraction: float, seed: int) -> pd.DataFrame:
    """Keep ``fraction`` of the base messages of each intent (with all their rewrites).

    Used for the 10/25/50/100% data-needed experiment. The fraction is taken over base messages, so
    a smaller training set still never contains half of a paraphrase group.
    """
    if fraction >= 1.0:
        return train_df
    rng = np.random.default_rng(seed)
    keep: list[int] = []
    for _, group in train_df.groupby("intent"):
        sources = np.array(sorted(group["source_id"].unique()))
        n = max(1, int(round(fraction * len(sources))))
        keep.extend(rng.choice(sources, size=n, replace=False).tolist())
    return train_df[train_df["source_id"].isin(keep)].reset_index(drop=True)


# --------------------------------------------------------------------------- external datasets


def load_bitext(external_dir: str | Path) -> pd.DataFrame | None:
    """Bitext customer-support data (text, intent, label) or None if not downloaded."""
    path = Path(external_dir) / "bitext.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path).dropna(subset=["text", "intent"])
    df["norm"] = df["text"].map(normalize)
    labels = sorted(df["intent"].unique())
    df["label"] = df["intent"].map({name: i for i, name in enumerate(labels)})
    return df


def load_intent_corpora(external_dir: str | Path) -> pd.DataFrame | None:
    """Extra public intent datasets (Banking77, MASSIVE, HWU64) with a ``source`` column, or None."""
    path = Path(external_dir) / "intent_corpora.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path).dropna(subset=["text", "intent"])
    df["norm"] = df["text"].map(normalize)
    return df


def stage1_corpus(bitext: pd.DataFrame | None, extra: pd.DataFrame | None, sources: list[str]) -> pd.DataFrame:
    """Stage-1 training data for the scratch models: the chosen sources with integer labels.

    "bitext" selects Bitext; any other name selects that source from ``extra``. Intent names are
    prefixed with their source, so two datasets never share a class.
    """
    frames = []
    for source in sources:
        if source == "bitext":
            if bitext is None:
                raise FileNotFoundError("Bitext not found. Run `python -m text2deep.download` first.")
            frames.append(bitext.assign(intent="bitext:" + bitext["intent"])[["text", "intent", "norm"]])
        else:
            if extra is None or source not in set(extra["source"]):
                raise FileNotFoundError(f"intent corpus '{source}' not found. Run `python -m text2deep.download`.")
            frames.append(extra.loc[extra.source == source, ["text", "intent", "norm"]])
    df = pd.concat(frames, ignore_index=True)
    labels = sorted(df["intent"].unique())
    df["label"] = df["intent"].map({name: i for i, name in enumerate(labels)})
    return df


def load_clinc_oos(external_dir: str | Path) -> list[str] | None:
    """Normalised CLINC150 out-of-scope test texts, or None if not downloaded."""
    path = Path(external_dir) / "clinc_oos_test.csv"
    if not path.exists():
        return None
    return [normalize(t) for t in pd.read_csv(path)["text"].dropna()]


# --------------------------------------------------------------------------- batching


@dataclass
class EncodedSplit:
    """Pre-encoded tensors for one split (the datasets are small enough to encode once)."""

    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    labels: torch.Tensor

    @classmethod
    def from_texts(cls, texts: list[str], labels, encode: EncodeFn) -> "EncodedSplit":
        enc = encode(list(texts))
        return cls(enc["input_ids"], enc["attention_mask"], torch.as_tensor(np.asarray(labels), dtype=torch.long))

    def loader(self, batch_size: int, shuffle: bool, seed: int = 0) -> DataLoader:
        generator = torch.Generator().manual_seed(seed)
        ds = TensorDataset(self.input_ids, self.attention_mask, self.labels)
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, generator=generator if shuffle else None)
