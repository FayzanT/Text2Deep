"""Evaluate every trained checkpoint on the hand-written challenge set (``data/challenge_set.csv``).

The challenge set is 200 customer texts (20 per intent) written independently of the dataset's
templates: longer, messier and more indirect, closer to what real customers send. It is never used
for training, model selection or tuning, only for this evaluation. It was written with an AI
assistant and should be label-checked by a team member (see README).

Usage::

    python -m text2deep.challenge [--checkpoints checkpoints] [--results results]

Writes <results>/challenge.md / .csv (mean ± std over seeds, 95% bootstrap interval over the texts),
challenge_comparisons.md / .csv (paired bootstrap tests), challenge_predictions.csv and, when the
earlier dataset version's results exist, challenge_versions.md / .csv (v1 vs v2 for every model).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from text2deep.intents import INTENTS
from text2deep.metrics import classification_metrics
from text2deep.predict import IntentPredictor
from text2deep.report import COMPARISONS, file_md5
from text2deep.stats import paired_template_bootstrap, stop_keyword_override, template_bootstrap
from text2deep.utils import load_json


def evaluate_checkpoints(checkpoints: Path, challenge_csv: Path, results: Path, dealer_md5: str,
                         threshold: float = 0.7) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score every 100%-data checkpoint trained on the current dataset version (``dealer_md5``).

    Returns (one row per checkpoint, every prediction).
    """
    challenge = pd.read_csv(challenge_csv)
    labels = challenge["intent"].map({name: i for i, name in enumerate(INTENTS)}).to_numpy()
    rows, predictions = [], []
    for ckpt in sorted(checkpoints.glob("*__frac1__seed*")):
        if not (ckpt / "meta.json").exists() or not any((ckpt / f).exists() for f in ("model.pt", "model.joblib")):
            print(f"skip {ckpt.name}: no weights in the checkpoint (DistilBERT weights are not in git; see README)")
            continue
        run_json = results / "runs" / f"{ckpt.name}.json"
        if not run_json.exists() or load_json(run_json).get("dealer_csv_md5") != dealer_md5:
            print(f"skip {ckpt.name}: not trained on the current dataset version")
            continue
        name, _, seed = ckpt.name.split("__")
        probs = IntentPredictor(ckpt).predict_proba(challenge["text"].tolist())
        m = classification_metrics(labels, probs, threshold)
        pred = pd.DataFrame({"text": challenge["text"], "true": challenge["intent"],
                             "pred": [INTENTS[i] for i in probs.argmax(1)], "confidence": probs.max(1).round(4)})
        stop = stop_keyword_override(pred)
        rows.append({"name": name, "seed": seed, "macro_f1": m["macro_f1"], "accuracy": m["accuracy"],
                     "stop_recall": m["stop_recall"], "stop_recall_broad_rule": stop["stop_recall_broad_rule"],
                     "false_optouts_broad_rule": stop["false_optouts_broad_rule"], "handoff_rate": m["handoff_rate"]})
        predictions.append(pred.assign(name=name, seed=seed))
        print(f"{ckpt.name}: macro-F1 {m['macro_f1']:.3f}  STOP recall {m['stop_recall']:.2f}")
    return pd.DataFrame(rows), pd.concat(predictions, ignore_index=True) if predictions else pd.DataFrame()


def _seed_frames(predictions: pd.DataFrame, name: str) -> list[pd.DataFrame]:
    """One frame per seed, rows in the challenge-set order. Each text is its own bootstrap group:
    the challenge texts were written one by one, not filled in from shared templates."""
    frames = [g.reset_index(drop=True) for _, g in predictions[predictions.name == name].groupby("seed")]
    return [f.assign(template_id=f["text"]) for f in frames]


def comparisons(predictions: pd.DataFrame) -> pd.DataFrame:
    """Paired bootstrap over challenge texts for the same model pairs as the main report."""
    rows = []
    for a, b in COMPARISONS:
        if {a, b} <= set(predictions.name):
            r = paired_template_bootstrap(_seed_frames(predictions, a), _seed_frames(predictions, b))
            rows.append({"Model": a, "vs": b, "Macro-F1 difference": round(r["diff"], 3),
                         "95% CI": f"[{r['ci_low']:.3f}, {r['ci_high']:.3f}]",
                         "p (not better)": round(r["p_a_not_better"], 3)})
    return pd.DataFrame(rows)


def version_comparison(old: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """Per model, macro-F1 on the challenge set after (``new``) minus before (``old``) a dataset change,
    with a paired bootstrap over the texts. Both prediction files cover the same challenge texts."""
    rows = []
    for name in dict.fromkeys(new.name):
        if name not in set(old.name):
            continue
        before, after = _seed_frames(old, name), _seed_frames(new, name)
        r = paired_template_bootstrap(after, before)
        rows.append({"Run": name, "Before": round(template_bootstrap(before)["macro_f1"], 3),
                     "After": round(template_bootstrap(after)["macro_f1"], 3), "Change": round(r["diff"], 3),
                     "95% CI": f"[{r['ci_low']:.3f}, {r['ci_high']:.3f}]", "p (not better)": round(r["p_a_not_better"], 3)})
    return pd.DataFrame(rows).sort_values("After", ascending=False)


def summarise(per_checkpoint: pd.DataFrame, predictions: pd.DataFrame) -> pd.DataFrame:
    """Mean ± std over seeds for each run name, and a 95% bootstrap interval over the texts."""
    def fmt(values: pd.Series) -> str:
        return f"{values.mean():.3f}" if len(values) == 1 else f"{values.mean():.3f} ± {values.std(ddof=1):.3f}"

    out = []
    for name, g in per_checkpoint.groupby("name", sort=False):
        ci = template_bootstrap(_seed_frames(predictions, name))
        out.append({"Run": name, "Seeds": len(g), "Macro-F1": fmt(g.macro_f1),
                    "95% CI (texts)": f"[{ci['ci_low']:.3f}, {ci['ci_high']:.3f}]", "Accuracy": fmt(g.accuracy),
                    "STOP recall": fmt(g.stop_recall), "STOP recall + broad rule": fmt(g.stop_recall_broad_rule),
                    "False opt-outs + broad rule": f"{g.false_optouts_broad_rule.mean():.1f}",
                    "Hand-off rate": fmt(g.handoff_rate)})
    return pd.DataFrame(out).sort_values("Macro-F1", ascending=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoints", default="checkpoints")
    parser.add_argument("--challenge-csv", default="data/challenge_set.csv")
    parser.add_argument("--results", default="results")
    parser.add_argument("--dealer-csv", default="data/dealer_intents.csv")
    parser.add_argument("--compare-with", default="results_v1_203templates",
                        help="results folder of an earlier dataset version, for a before/after table ('none' to skip)")
    args = parser.parse_args()
    per_checkpoint, predictions = evaluate_checkpoints(Path(args.checkpoints), Path(args.challenge_csv),
                                                       Path(args.results), file_md5(args.dealer_csv))
    if per_checkpoint.empty:
        raise SystemExit(f"no 100%-data checkpoints with weights found in {args.checkpoints}")
    table = summarise(per_checkpoint, predictions)
    paired = comparisons(predictions)
    results = Path(args.results)
    table.to_csv(results / "challenge.csv", index=False)
    (results / "challenge.md").write_text(table.to_markdown(index=False), encoding="utf-8")
    predictions.to_csv(results / "challenge_predictions.csv", index=False)
    paired.to_csv(results / "challenge_comparisons.csv", index=False)
    (results / "challenge_comparisons.md").write_text(paired.to_markdown(index=False), encoding="utf-8")
    print(table.to_markdown(index=False))
    print(paired.to_markdown(index=False))
    old_path = Path(args.compare_with) / "challenge_predictions.csv"
    if args.compare_with != "none" and old_path.exists():
        versions = version_comparison(pd.read_csv(old_path), predictions)
        versions.to_csv(results / "challenge_versions.csv", index=False)
        (results / "challenge_versions.md").write_text(versions.to_markdown(index=False), encoding="utf-8")
        print(f"before ({args.compare_with}) vs now:")
        print(versions.to_markdown(index=False))


if __name__ == "__main__":
    main()
