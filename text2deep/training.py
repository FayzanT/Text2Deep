"""Training loop shared by all neural models: AdamW, linear warmup/decay, early stopping on val macro-F1."""

from __future__ import annotations

import copy
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader

from text2deep.metrics import softmax


@dataclass
class TrainConfig:
    """Optimisation settings for one training stage (Bitext pre-training or dealer fine-tuning)."""

    lr: float = 5e-4
    weight_decay: float = 0.01
    batch_size: int = 64
    max_epochs: int = 40
    patience: int = 5  # epochs without val macro-F1 improvement before stopping
    warmup_ratio: float = 0.05
    grad_clip: float = 1.0
    label_smoothing: float = 0.0

    @classmethod
    def from_dict(cls, d: dict) -> "TrainConfig":
        """Build from a config dict, ignoring unknown keys and coercing YAML strings like '5e-4'."""
        defaults = cls()
        kwargs = {}
        for key, value in d.items():
            if hasattr(defaults, key):
                kwargs[key] = type(getattr(defaults, key))(float(value))
        return cls(**kwargs)

    def to_dict(self) -> dict:
        return asdict(self)


def _linear_warmup_decay(optimizer, total_steps: int, warmup_ratio: float):
    warmup = max(1, int(total_steps * warmup_ratio))

    def factor(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        return max(0.0, (total_steps - step) / max(1, total_steps - warmup))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


@torch.no_grad()
def predict_logits(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    """Return (logits, true labels) for every example in ``loader``."""
    model.eval()
    logits, labels = [], []
    for input_ids, attention_mask, y in loader:
        logits.append(model(input_ids.to(device), attention_mask.to(device)).float().cpu().numpy())
        labels.append(y.numpy())
    return np.concatenate(logits), np.concatenate(labels)


def predict_proba(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    """Return (softmax probabilities, true labels) for every example in ``loader``."""
    logits, labels = predict_logits(model, loader, device)
    return softmax(logits), labels


def train_classifier(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    cfg: TrainConfig,
    device: torch.device,
    log_prefix: str = "",
) -> tuple[dict, list[dict]]:
    """Train ``model`` and return (best state_dict on CPU, per-epoch history).

    The best epoch is the one with the highest validation macro-F1 (ties broken by lower val loss).
    The model is left loaded with the best weights.
    """
    model.to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = _linear_warmup_decay(optimizer, cfg.max_epochs * len(train_loader), cfg.warmup_ratio)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)

    best = {"f1": -1.0, "loss": float("inf"), "epoch": -1, "state": None}
    history: list[dict] = []
    stale = 0
    for epoch in range(1, cfg.max_epochs + 1):
        start = time.perf_counter()
        model.train()
        total_loss, correct, seen = 0.0, 0, 0
        for input_ids, attention_mask, y in train_loader:
            input_ids, attention_mask, y = input_ids.to(device), attention_mask.to(device), y.to(device)
            logits = model(input_ids, attention_mask)
            loss = loss_fn(logits, y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if cfg.grad_clip:
                nn.utils.clip_grad_norm_(params, cfg.grad_clip)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item() * len(y)
            correct += (logits.argmax(-1) == y).sum().item()
            seen += len(y)

        val_probs, val_labels = predict_proba(model, val_loader, device)
        val_loss = float(nn.functional.nll_loss(torch.log(torch.tensor(val_probs).clamp_min(1e-12)),
                                                torch.tensor(val_labels)).item())
        val_pred = val_probs.argmax(1)
        val_f1 = float(f1_score(val_labels, val_pred, average="macro"))
        record = {
            "epoch": epoch,
            "train_loss": total_loss / seen,
            "train_acc": correct / seen,
            "val_loss": val_loss,
            "val_acc": float((val_pred == val_labels).mean()),
            "val_macro_f1": val_f1,
            "lr": scheduler.get_last_lr()[0],
            "epoch_seconds": time.perf_counter() - start,
        }
        history.append(record)
        print(f"{log_prefix}epoch {epoch:>2} | train loss {record['train_loss']:.4f} acc {record['train_acc']:.3f}"
              f" | val loss {val_loss:.4f} acc {record['val_acc']:.3f} macro-F1 {val_f1:.4f}")

        if val_f1 > best["f1"] or (val_f1 == best["f1"] and val_loss < best["loss"]):
            best = {"f1": val_f1, "loss": val_loss, "epoch": epoch,
                    "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
            stale = 0
        else:
            stale += 1
            if stale >= cfg.patience:
                print(f"{log_prefix}early stop at epoch {epoch} (best epoch {best['epoch']})")
                break

    model.load_state_dict(best["state"])
    for record in history:
        record["is_best"] = record["epoch"] == best["epoch"]
    return copy.deepcopy(best["state"]), history
