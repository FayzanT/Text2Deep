"""Evaluation metrics from the proposal's evaluation plan.

* macro-F1 (main metric), accuracy, per-intent F1, confusion matrix
* opt-out (STOP) recall, reported separately because a missed STOP is a legal risk
* low-confidence routing: share of texts below the confidence threshold (sent to a human) and
  accuracy on the texts the model handles itself
* out-of-scope AUROC on CLINC150 using the maximum softmax probability as the in-scope score
* latency (single message on CPU, including tokenisation) and model size
"""

from __future__ import annotations

import statistics
import time
from pathlib import Path
from typing import Callable

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score, roc_auc_score

from text2deep.intents import INTENTS, STOP_ID


def classification_metrics(y_true: np.ndarray, probs: np.ndarray, confidence_threshold: float) -> dict:
    """All in-domain metrics for one model on one split."""
    y_pred = probs.argmax(axis=1)
    confidence = probs.max(axis=1)
    confident = confidence >= confidence_threshold
    labels = list(range(len(INTENTS)))
    per_class_f1 = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "stop_recall": float(recall_score(y_true == STOP_ID, y_pred == STOP_ID, zero_division=0)),
        "stop_precision": float(((y_pred == STOP_ID) & (y_true == STOP_ID)).sum() / max((y_pred == STOP_ID).sum(), 1)),
        "per_class_f1": {INTENTS[i]: float(f) for i, f in enumerate(per_class_f1)},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "handoff_rate": float(1.0 - confident.mean()),
        "accuracy_when_confident": float((y_pred[confident] == y_true[confident]).mean()) if confident.any() else None,
        "mean_confidence": float(confidence.mean()),
    }


def oos_auroc(in_scope_probs: np.ndarray, oos_probs: np.ndarray) -> float:
    """AUROC for separating in-scope dealer texts (positive) from CLINC150 out-of-scope texts.

    Score = maximum softmax probability (Hendrycks & Gimpel, 2017). 0.5 means no separation.
    """
    scores = np.concatenate([in_scope_probs.max(axis=1), oos_probs.max(axis=1)])
    is_in_scope = np.concatenate([np.ones(len(in_scope_probs)), np.zeros(len(oos_probs))])
    return float(roc_auc_score(is_in_scope, scores))


def measure_latency_ms(predict_one: Callable[[str], object], texts: list[str], n: int = 200, warmup: int = 10) -> dict:
    """Median and p95 wall-clock time (ms) to classify one message, one at a time."""
    texts = (texts * (n // max(len(texts), 1) + 1))[:n]
    for t in texts[:warmup]:
        predict_one(t)
    timings = []
    for t in texts:
        start = time.perf_counter()
        predict_one(t)
        timings.append((time.perf_counter() - start) * 1000)
    timings.sort()
    return {"median_ms": statistics.median(timings), "p95_ms": timings[int(0.95 * (len(timings) - 1))]}


def count_parameters(model) -> dict:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}


def size_mb(path: str | Path) -> float:
    path = Path(path)
    files = [path] if path.is_file() else [p for p in path.rglob("*") if p.is_file()]
    return sum(f.stat().st_size for f in files) / 1e6
