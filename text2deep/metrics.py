"""Evaluation metrics from the proposal's evaluation plan.

* macro-F1 (main metric), accuracy, per-intent F1, confusion matrix
* opt-out (STOP) recall, reported separately because a missed STOP is a legal risk
* low-confidence routing: share of texts below the confidence threshold (sent to a human; a
  predicted STOP is always honoured, as in predict.route) and accuracy on the texts the model handles itself
* out-of-scope detection on CLINC150: AUROC and FPR at 95% in-scope recall for two scores computed
  from the same logits (maximum softmax probability, Hendrycks & Gimpel 2017; energy, Liu et al. 2020),
  and the share of out-of-scope texts that fall below the hand-off threshold
* calibration: expected calibration error (ECE) before and after temperature scaling fitted on the
  validation set (Guo et al., 2017), and the hand-off rate with calibrated confidences
* latency (single message on CPU, including tokenisation) and model size
"""

from __future__ import annotations

import statistics
import time
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score, roc_auc_score, roc_curve

from text2deep.intents import INTENTS, STOP_ID


def classification_metrics(y_true: np.ndarray, probs: np.ndarray, confidence_threshold: float) -> dict:
    """All in-domain metrics for one model on one split."""
    y_pred = probs.argmax(axis=1)
    confidence = probs.max(axis=1)
    # Routing (predict.route) always honours a predicted STOP, so it is never handed off.
    confident = (confidence >= confidence_threshold) | (y_pred == STOP_ID)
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


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = logits / temperature
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def _logsumexp(logits: np.ndarray) -> np.ndarray:
    m = logits.max(axis=1)
    return m + np.log(np.exp(logits - m[:, None]).sum(axis=1))


def _auroc_and_fpr95(in_scores: np.ndarray, oos_scores: np.ndarray) -> tuple[float, float]:
    """AUROC (in-scope = positive) and the share of out-of-scope texts accepted at 95% in-scope recall."""
    scores = np.concatenate([in_scores, oos_scores])
    is_in_scope = np.concatenate([np.ones(len(in_scores)), np.zeros(len(oos_scores))])
    fpr, tpr, _ = roc_curve(is_in_scope, scores)
    return float(roc_auc_score(is_in_scope, scores)), float(fpr[np.searchsorted(tpr, 0.95, side="left")])


def oos_metrics(in_scope_logits: np.ndarray, oos_logits: np.ndarray, confidence_threshold: float) -> dict:
    """Separate in-scope dealer texts from CLINC150 out-of-scope texts using the model's own scores.

    msp = maximum softmax probability; energy = logsumexp of the logits (higher = more in-scope).
    ``recall_at_threshold`` is the share of out-of-scope texts whose confidence is below the hand-off
    threshold, i.e. that Merto would pass to a person instead of answering. 0.5 AUROC = no separation.
    """
    auroc_msp, fpr95_msp = _auroc_and_fpr95(softmax(in_scope_logits).max(1), softmax(oos_logits).max(1))
    auroc_energy, fpr95_energy = _auroc_and_fpr95(_logsumexp(in_scope_logits), _logsumexp(oos_logits))
    return {
        "auroc_msp": auroc_msp, "fpr95_msp": fpr95_msp, "auroc_energy": auroc_energy, "fpr95_energy": fpr95_energy,
        "recall_at_threshold": float((softmax(oos_logits).max(1) < confidence_threshold).mean()),
    }


def expected_calibration_error(confidence: np.ndarray, correct: np.ndarray, n_bins: int = 15) -> float:
    """ECE with equal-width bins (15 as in Guo et al., 2017): sum of bin share x |accuracy - confidence|."""
    bins = np.minimum((confidence * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        in_bin = bins == b
        if in_bin.any():
            ece += in_bin.mean() * abs(correct[in_bin].mean() - confidence[in_bin].mean())
    return float(ece)


def fit_temperature(val_logits: np.ndarray, val_labels: np.ndarray) -> float:
    """Temperature T > 0 that minimises the validation negative log-likelihood of softmax(logits / T).

    Dividing by T never changes the predicted intent, only how confident the model claims to be.
    """
    logits = torch.tensor(val_logits, dtype=torch.float64)
    labels = torch.tensor(val_labels, dtype=torch.long)
    log_t = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS([log_t], lr=0.1, max_iter=200)

    def closure():
        optimizer.zero_grad()
        loss = torch.nn.functional.cross_entropy(logits / log_t.exp(), labels)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(log_t.exp().item())


def calibration_metrics(val_logits: np.ndarray, val_labels: np.ndarray, test_logits: np.ndarray,
                        test_labels: np.ndarray, confidence_threshold: float) -> dict:
    """ECE before/after temperature scaling and the hand-off numbers with calibrated confidences."""
    temperature = fit_temperature(val_logits, val_labels)
    raw, calibrated = softmax(test_logits), softmax(test_logits, temperature)
    correct = raw.argmax(1) == test_labels
    confident = (calibrated.max(1) >= confidence_threshold) | (calibrated.argmax(1) == STOP_ID)
    return {
        "temperature": temperature,
        "ece": expected_calibration_error(raw.max(1), correct),
        "ece_calibrated": expected_calibration_error(calibrated.max(1), correct),
        "handoff_rate_calibrated": float(1.0 - confident.mean()),
        "accuracy_when_confident_calibrated": float(correct[confident].mean()) if confident.any() else None,
    }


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
