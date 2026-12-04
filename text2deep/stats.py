"""Statistical analysis of test predictions: confidence intervals, paired model comparison, calibration.

The test set holds out whole phrasing templates, and messages from one template are not independent
(they share wording), so the bootstrap resamples **templates**, not single messages (a cluster
bootstrap). This gives honest intervals: they include the uncertainty of which templates happened
to land in the test set, which the spread over training seeds does not show.

* ``template_bootstrap``      95% interval of macro-F1 for one model (predictions averaged over seeds)
* ``paired_template_bootstrap``  interval and one-sided p-value for the macro-F1 difference of two models
* ``stop_keyword_override``  STOP recall and false opt-outs when an opt-out keyword rule runs before the model
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
from text2deep.intents import INTENTS, STOP_INTENT

# Opt-out keywords an SMS sender must honour: CTIA Messaging Principles (2023, s. 5.1.3: stop, end,
# unsubscribe, cancel, quit, "opt me out") and the FCC TCPA rule 47 CFR 64.1200(a)(10) (adds revoke,
# opt out). STOPALL is a common carrier default; "unsub" is a variant CTIA's "de minimis variances"
# clause covers. Both CASL and the TCPA require an opt-out to be honoured within 10 business days.
STOP_KEYWORDS = frozenset({"stop", "stopall", "unsubscribe", "unsub", "cancel", "end", "quit", "optout", "revoke"})
# Words a customer may add around a bare keyword ("hey STOP pls") without changing its meaning.
_FILLER = frozenset({"hi", "hey", "hello", "yo", "ok", "so", "um", "sorry", "please", "pls", "plz", "lol", "haha",
                     "tho", "thanks", "thx", "ty", "there", "quick", "q", "now", "all", "it", "me"})
_WORD = re.compile(r"[a-z]+")


def _words(text: str) -> list[str]:
    return _WORD.findall(str(text).lower().replace("opt out", "optout").replace("opt-out", "optout"))


_LABEL_ID = {name: i for i, name in enumerate(INTENTS)}


def _ids(labels) -> np.ndarray:
    """Intent names -> integer ids."""
    return np.fromiter((_LABEL_ID[x] for x in labels), int, len(labels))


def _macro_f1_ids(t: np.ndarray, p: np.ndarray) -> float:
    """Macro-F1 over all 10 intents from integer ids (sklearn's definition with zero_division=0, but fast)."""
    k = len(INTENTS)
    cm = np.bincount(t * k + p, minlength=k * k).reshape(k, k)
    tp = np.diag(cm).astype(float)
    denom = cm.sum(0) + cm.sum(1)
    f1 = np.divide(2 * tp, denom, out=np.zeros(k), where=denom > 0)
    return float(f1.mean())


def _macro_f1(true, pred) -> float:
    """Macro-F1 over all 10 intents from intent names."""
    return _macro_f1_ids(_ids(true), _ids(pred))


def _resample_index(groups: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Row indices of one cluster-bootstrap sample: draw templates with replacement, keep all their rows."""
    unique, inverse = np.unique(groups, return_inverse=True)
    rows_of = np.split(np.argsort(inverse, kind="stable"), np.cumsum(np.bincount(inverse))[:-1])
    drawn = rng.integers(0, len(unique), size=len(unique))
    return np.concatenate([rows_of[g] for g in drawn])


def template_bootstrap(seed_preds: list[pd.DataFrame], n_boot: int = 2000, seed: int = 0) -> dict:
    """Mean macro-F1 over seeds and its 95% template-bootstrap interval.

    ``seed_preds``: one predictions frame per seed, rows aligned, with columns true, pred, template_id.
    """
    rng = np.random.default_rng(seed)
    true = _ids(seed_preds[0]["true"].to_numpy())
    preds = [_ids(p["pred"].to_numpy()) for p in seed_preds]
    groups = seed_preds[0]["template_id"].to_numpy()
    point = float(np.mean([_macro_f1_ids(true, p) for p in preds]))
    samples = []
    for _ in range(n_boot):
        idx = _resample_index(groups, rng)
        samples.append(np.mean([_macro_f1_ids(true[idx], p[idx]) for p in preds]))
    low, high = np.percentile(samples, [2.5, 97.5])
    return {"macro_f1": point, "ci_low": float(low), "ci_high": float(high)}


def paired_template_bootstrap(a: list[pd.DataFrame], b: list[pd.DataFrame], n_boot: int = 2000, seed: int = 0) -> dict:
    """Macro-F1 difference (a - b), its 95% interval, and the share of resamples where a <= b.

    Both models are scored on the same resampled templates in every round (a paired test).
    """
    rng = np.random.default_rng(seed)
    if not (b[0]["text"].to_numpy() == a[0]["text"].to_numpy()).all():
        raise ValueError("prediction files are not aligned on the same test rows")
    true = _ids(a[0]["true"].to_numpy())
    pa = [_ids(p["pred"].to_numpy()) for p in a]
    pb = [_ids(p["pred"].to_numpy()) for p in b]
    groups = a[0]["template_id"].to_numpy()

    def diff(idx):
        return (np.mean([_macro_f1_ids(true[idx], p[idx]) for p in pa])
                - np.mean([_macro_f1_ids(true[idx], p[idx]) for p in pb]))

    point = float(diff(np.arange(len(true))))
    samples = np.array([diff(_resample_index(groups, rng)) for _ in range(n_boot)])
    low, high = np.percentile(samples, [2.5, 97.5])
    return {"diff": point, "ci_low": float(low), "ci_high": float(high), "p_a_not_better": float((samples <= 0).mean())}


def has_stop_keyword(text: str, strict: bool = True) -> bool:
    """Whether a text triggers the opt-out keyword rule.

    strict: the message is only opt-out keywords plus filler words ("STOP", "hey unsub pls"), which is
    how carriers apply the keywords. broad: an opt-out keyword appears anywhere, which also fires on
    texts such as "cancel my appointment".
    """
    words = _words(text)
    if strict:
        content = [w for w in words if w not in _FILLER]
        return bool(content) and all(w in STOP_KEYWORDS for w in content)
    return any(w in STOP_KEYWORDS for w in words)


def stop_keyword_override(pred: pd.DataFrame) -> dict:
    """STOP recall and false opt-outs for the model alone and with a keyword rule in front of it.

    With a rule, any text the rule fires on is treated as stop_texting, whatever the model says.
    """
    is_stop = (pred["true"] == STOP_INTENT).to_numpy()
    model_stop = (pred["pred"] == STOP_INTENT).to_numpy()
    out = {"stop_recall_model": float(model_stop[is_stop].mean()), "false_optouts_model": int((model_stop & ~is_stop).sum())}
    for name, strict in (("strict", True), ("broad", False)):
        combined = model_stop | pred["text"].map(lambda t: has_stop_keyword(t, strict)).to_numpy()
        out[f"stop_recall_{name}_rule"] = float(combined[is_stop].mean())
        out[f"false_optouts_{name}_rule"] = int((combined & ~is_stop).sum())
    return out
