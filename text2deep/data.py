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

SPLITS = ("train", "val", "test")

# Maps a list of normalised texts to model inputs (input_ids, attention_mask).
EncodeFn = Callable[[list[str]], dict[str, torch.Tensor]]


# --------------------------------------------------------------------------- dealer dataset


def assign_grouped_splits(df: pd.DataFrame, ratios=(0.70, 0.15, 0.15), seed: int = 42) -> pd.DataFrame:
    """Assign train/val/test by ``source_id`` within each intent (stratified, grouped split).

    Every rewrite of a base message lands in the same split, which prevents paraphrase leakage.
    """
    rng = np.random.default_rng(seed)
    split_of_source: dict[int, str] = {}
    for intent in sorted(df["intent"].unique()):
        sources = np.array(sorted(df.loc[df.intent == intent, "source_id"].unique()))
        rng.shuffle(sources)
        n_train = int(round(ratios[0] * len(sources)))
        n_val = int(round(ratios[1] * len(sources)))
        for i, sid in enumerate(sources):
            split_of_source[int(sid)] = "train" if i < n_train else "val" if i < n_train + n_val else "test"
    df = df.copy()
    df["split"] = df["source_id"].map(split_of_source)
    return df


def check_no_leakage(df: pd.DataFrame) -> None:
    """Raise if any base message (source_id) or identical normalised text appears in two splits."""
    per_source = df.groupby("source_id")["split"].nunique()
    if (per_source > 1).any():
        raise ValueError(f"source_ids split across sets: {per_source[per_source > 1].index.tolist()[:10]}")
    norm = df["text"].map(normalize)
    per_text = df.assign(norm=norm).groupby("norm")["split"].nunique()
    leaked = per_text[per_text > 1]
    if len(leaked):
        raise ValueError(f"{len(leaked)} identical texts appear in more than one split, e.g. {leaked.index[0]!r}")


def load_dealer(path: str | Path, split_seed: int = 42, ratios=(0.70, 0.15, 0.15)) -> pd.DataFrame:
    """Load the dealer CSV, validate labels, add ``norm`` (normalised text) and ``label`` (int id).

    Uses the ``split`` column if present (the frozen split shipped with the data), otherwise
    computes a grouped split with ``split_seed``.
    """
    df = pd.read_csv(path)
    missing = {"text", "intent", "source_id"} - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing columns {missing}")
    unknown = set(df["intent"]) - set(INTENTS)
    if unknown:
        raise ValueError(f"unknown intents in {path}: {unknown}")
    if "split" not in df.columns or df["split"].isna().any():
        df = assign_grouped_splits(df, ratios, split_seed)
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
