"""Aggregate run results into the tables and figures used in the final report.

Usage::

    python -m text2deep.report [--results results] [--cv-results results_cv]

Writes to <results>/:
* report.html                      everything below in one self-contained file (open in a browser)
* main_table.md / main_table.csv  mean ± std over seeds for every run at 100% data
* data_fraction.md / .csv          macro-F1 vs training-data fraction (Models A and B)
* per_class_f1.csv                 per-intent F1 (mean over seeds)
* figures/curves_<name>.png        train/val loss and val macro-F1 per epoch (seed 0)
* figures/confusion_<name>.png     test confusion matrix (seed 0)
* figures/data_fraction.png        data-needed curve
* failures_<name>.csv              misclassified test texts (seed 0), most confident first
* statistics.md / .csv             macro-F1 with 95% template-bootstrap interval, calibration (ECE), STOP rule
* comparisons.md / .csv            paired template-bootstrap test of the macro-F1 difference between models
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from text2deep.intents import INTENTS
from text2deep.stats import paired_template_bootstrap, stop_keyword_override, template_bootstrap
from text2deep.utils import load_json

MAIN_COLUMNS = [
    ("macro_f1", "Macro-F1"), ("seen_macro_f1", "Macro-F1 seen templates"), ("accuracy", "Accuracy"),
    ("stop_recall", "STOP recall"), ("handoff_rate", "Hand-off rate"),
]
RELIABILITY_COLUMNS = [
    ("auroc_msp", "OOS AUROC (MSP)"), ("auroc_energy", "OOS AUROC (energy)"), ("fpr95_msp", "FPR@95 (MSP)"),
    ("fpr95_energy", "FPR@95 (energy)"), ("oos_caught", "OOS handed off at 0.7"), ("ece", "ECE"),
    ("temperature", "Temperature"), ("ece_calibrated", "ECE calibrated"), ("handoff_rate_calibrated", "Hand-off calibrated"),
]


# Model pairs compared with the paired bootstrap: (a, b) tests whether a has a higher macro-F1 than b.
COMPARISONS = [
    ("transformer_bitext", "tfidf_lr"), ("distilbert_full", "tfidf_lr"), ("distilbert_full", "transformer_bitext"),
    ("transformer_bitext", "transformer_scratch"), ("transformer_bitext", "bilstm_bitext"),
    ("distilbert_full", "distilbert_frozen"), ("minilm_lr", "tfidf_lr"), ("mpnet_lr", "minilm_lr"),
    ("mpnet_lr", "distilbert_full"),
]


def file_md5(path: str | Path) -> str:
    """Short MD5 of a file, the same fingerprint every results JSON stores as ``dealer_csv_md5``."""
    return hashlib.md5(Path(path).read_bytes()).hexdigest()[:8]


def load_runs(results_dir: Path, dealer_md5: str | None = None) -> pd.DataFrame:
    """One row per run JSON with the flattened headline numbers.

    With ``dealer_md5``, runs made on another version of the dataset are left out (with a warning),
    so results from an old split can never be mixed into the tables.
    """
    rows, stale = [], []
    for path in sorted((results_dir / "runs").glob("*.json")):
        r = load_json(path)
        if dealer_md5 and r.get("dealer_csv_md5") != dealer_md5:
            stale.append(r["run_id"])
            continue
        oos, cal = r.get("oos") or {}, r.get("calibration") or {}
        rows.append({
            "run_id": r["run_id"], "name": r["name"], "model": r["model"], "description": r.get("description", ""),
            "seed": r["seed"], "fraction": r["fraction"], "fold": r.get("fold"),
            "auroc_msp": oos.get("auroc_msp"), "auroc_energy": oos.get("auroc_energy"),
            "fpr95_msp": oos.get("fpr95_msp"), "fpr95_energy": oos.get("fpr95_energy"),
            "oos_caught": oos.get("recall_at_threshold"), "ece": cal.get("ece"), "temperature": cal.get("temperature"),
            "ece_calibrated": cal.get("ece_calibrated"), "handoff_rate_calibrated": cal.get("handoff_rate_calibrated"),
            "macro_f1": r["test"]["macro_f1"], "accuracy": r["test"]["accuracy"],
            "seen_macro_f1": (r.get("test_seen") or {}).get("macro_f1"),
            "stop_recall": r["test"]["stop_recall"], "handoff_rate": r["test"]["handoff_rate"],
            "val_macro_f1": r["val"]["macro_f1"],
            "params": r["params"]["total"], "trainable_params": r["params"]["trainable"],
            "train_seconds": r["train_seconds"], "pretrain_seconds": r.get("pretrain_seconds", 0.0),
            "latency_ms": r["latency_cpu"]["median_ms"], "checkpoint_mb": r.get("checkpoint_mb"),
            "best_epoch": r.get("best_epoch"), "device": r.get("device"),
        })
    if stale:
        print(f"warning: ignored {len(stale)} runs made on another dataset version, e.g. {stale[0]}")
    return pd.DataFrame(rows)


def _mean_std(series: pd.Series, digits: int = 3) -> str:
    values = series.dropna()
    if values.empty:
        return "n/a"
    if len(values) == 1:
        return f"{values.iloc[0]:.{digits}f}"
    return f"{values.mean():.{digits}f} ± {values.std(ddof=1):.{digits}f}"


def main_table(runs: pd.DataFrame) -> pd.DataFrame:
    full = runs[runs.fraction == 1.0]
    order = list(dict.fromkeys(full["name"]))
    rows = []
    for name in order:
        g = full[full.name == name]
        row = {"Run": name, "Description": g.description.iloc[0], "Seeds": len(g)}
        for key, label in MAIN_COLUMNS:
            row[label] = _mean_std(g[key])
        row["Params"] = f"{g.params.iloc[0] / 1e6:.2f}M" if g.params.iloc[0] >= 1e5 else f"{g.params.iloc[0]:,}"
        row["Trainable"] = f"{g.trainable_params.iloc[0] / 1e6:.2f}M" if g.trainable_params.iloc[0] >= 1e5 else f"{g.trainable_params.iloc[0]:,}"
        row["Train time (s)"] = _mean_std(g.train_seconds, 1)
        row["Pre-train time (s)"] = _mean_std(g.pretrain_seconds, 1) if g.pretrain_seconds.gt(0).any() else "-"
        row["CPU latency (ms)"] = _mean_std(g.latency_ms, 2)
        row["Size (MB)"] = f"{g.checkpoint_mb.iloc[0]:.1f}" if g.checkpoint_mb.notna().any() else "n/a"
        rows.append(row)
    return pd.DataFrame(rows)


def reliability_table(runs: pd.DataFrame) -> pd.DataFrame:
    """Out-of-scope detection and calibration, mean ± std over seeds (100% data)."""
    full = runs[runs.fraction == 1.0]
    rows = []
    for name in dict.fromkeys(full["name"]):
        g = full[full.name == name]
        rows.append({"Run": name, **{label: _mean_std(g[key]) for key, label in RELIABILITY_COLUMNS}})
    return pd.DataFrame(rows)


def data_fraction_table(runs: pd.DataFrame) -> pd.DataFrame:
    multi = runs.groupby("name")["fraction"].nunique()
    names = multi[multi > 1].index
    sub = runs[runs.name.isin(names)]
    if sub.empty:
        return pd.DataFrame()
    agg = sub.groupby(["name", "fraction"])["macro_f1"].agg(["mean", "std", "count"]).reset_index()
    return agg


def _seed_predictions(results_dir: Path, name: str, template_of_source: pd.Series,
                      run_ids: set[str]) -> list[pd.DataFrame]:
    """Test predictions of one run at 100% data, one frame per seed, with each row's template_id.

    In cross-validation the folds of a seed are stacked, so every message appears once. Only runs in
    ``run_ids`` (the current dataset version) are used.
    """
    by_seed: dict[str, list[pd.DataFrame]] = {}
    for path in sorted((results_dir / "predictions").glob(f"{name}__frac1__seed*.csv")):
        if path.stem not in run_ids:
            continue
        pred = pd.read_csv(path)
        pred["template_id"] = pred["source_id"].map(template_of_source)
        by_seed.setdefault(path.stem.split("__")[2], []).append(pred)
    return [pd.concat(frames, ignore_index=True) for _, frames in sorted(by_seed.items())]


def statistics_tables(results_dir: Path, dealer_csv: str | Path, runs: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-model bootstrap interval and STOP-rule numbers, and the paired model comparisons.

    ``runs`` (from ``load_runs``) selects which prediction files belong to the current dataset version.
    """
    dealer = pd.read_csv(dealer_csv)
    if "template_id" not in dealer.columns:
        dealer["template_id"] = dealer["source_id"].astype(str)
    template_of_source = dealer.groupby("source_id")["template_id"].first()
    full = runs[runs.fraction == 1.0]
    run_ids = set(full["run_id"])
    preds = {n: _seed_predictions(results_dir, n, template_of_source, run_ids) for n in dict.fromkeys(full["name"])}
    preds = {n: p for n, p in preds.items() if p}

    rows = []
    for name, frames in preds.items():
        ci = template_bootstrap(frames)
        stop = pd.DataFrame([stop_keyword_override(f) for f in frames]).mean()
        rows.append({
            "Run": name, "Seeds": len(frames), "Test texts": len(frames[0]),
            "Templates": frames[0]["template_id"].nunique(),
            "Macro-F1": round(ci["macro_f1"], 3), "95% CI (templates)": f"[{ci['ci_low']:.3f}, {ci['ci_high']:.3f}]",
            "STOP recall": round(stop["stop_recall_model"], 3),
            "STOP recall + strict rule": round(stop["stop_recall_strict_rule"], 3),
            "False opt-outs + strict rule": round(stop["false_optouts_strict_rule"], 1),
            "STOP recall + broad rule": round(stop["stop_recall_broad_rule"], 3),
            "False opt-outs + broad rule": round(stop["false_optouts_broad_rule"], 1),
        })
    comparisons = []
    for a, b in COMPARISONS:
        if a in preds and b in preds:
            r = paired_template_bootstrap(preds[a], preds[b])
            comparisons.append({"Model": a, "vs": b, "Macro-F1 difference": round(r["diff"], 3),
                                "95% CI": f"[{r['ci_low']:.3f}, {r['ci_high']:.3f}]",
                                "p (not better)": round(r["p_a_not_better"], 3)})
    return pd.DataFrame(rows), pd.DataFrame(comparisons)


def _plot_curves(results_dir: Path, figures: Path, runs: pd.DataFrame, plt) -> None:
    for name in runs.name.unique():
        candidates = [c for c in sorted((results_dir / "runs").glob(f"{name}__frac1__seed*.json"))
                      if c.stem in set(runs.run_id)]
        if not candidates:
            continue
        r = load_json(candidates[0])
        if not r.get("history"):
            continue
        hist = pd.DataFrame(r["history"])
        pre = pd.DataFrame(r.get("pretrain_history") or [])
        n_plots = 3 if not pre.empty else 2
        fig, axes = plt.subplots(1, n_plots, figsize=(4.2 * n_plots, 3.2))
        axes[0].plot(hist.epoch, hist.train_loss, marker="o", markersize=3, label="train")
        axes[0].plot(hist.epoch, hist.val_loss, marker="o", markersize=3, label="val")
        axes[0].set(title=f"{name}: loss", xlabel="epoch", ylabel="cross-entropy")
        axes[0].legend()
        axes[1].plot(hist.epoch, hist.train_acc, marker="o", markersize=3, label="train acc")
        axes[1].plot(hist.epoch, hist.val_macro_f1, marker="o", markersize=3, label="val macro-F1")
        best = hist[hist.is_best].epoch.iloc[0]
        axes[1].axvline(best, color="grey", linestyle="--", linewidth=1, label=f"best epoch {best}")
        axes[1].set(title=f"{name}: accuracy / F1", xlabel="epoch", ylim=(0, 1.02))
        axes[1].legend()
        if not pre.empty:
            axes[2].plot(pre.epoch, pre.train_loss, marker="o", markersize=3, label="train")
            axes[2].plot(pre.epoch, pre.val_loss, marker="o", markersize=3, label="val")
            axes[2].set(title="Bitext pre-training loss", xlabel="epoch")
            axes[2].legend()
        fig.tight_layout()
        fig.savefig(figures / f"curves_{name}.png", dpi=150)
        plt.close(fig)


def _plot_confusions(results_dir: Path, figures: Path, runs: pd.DataFrame, plt) -> None:
    for name in runs.name.unique():
        candidates = [c for c in sorted((results_dir / "runs").glob(f"{name}__frac1__seed*.json"))
                      if c.stem in set(runs.run_id)]
        if not candidates:
            continue
        cm = np.array(load_json(candidates[0])["test"]["confusion_matrix"])
        fig, ax = plt.subplots(figsize=(6.2, 5.4))
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(len(INTENTS)), INTENTS, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(len(INTENTS)), INTENTS, fontsize=8)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                if cm[i, j]:
                    ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7,
                            color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set(xlabel="predicted", ylabel="true", title=f"{name} (test, seed {load_json(candidates[0])['seed']})")
        fig.tight_layout()
        fig.savefig(figures / f"confusion_{name}.png", dpi=150)
        plt.close(fig)


def _plot_data_fraction(figures: Path, frac: pd.DataFrame, plt) -> None:
    if frac.empty:
        return
    fig, ax = plt.subplots(figsize=(5, 3.4))
    for name, g in frac.groupby("name"):
        ax.errorbar(g["fraction"] * 100, g["mean"], yerr=g["std"].fillna(0), marker="o", capsize=3, label=name)
    ax.set(xlabel="% of dealer training data", ylabel="test macro-F1", title="How much labelled data is needed")
    ax.set_xscale("log")
    ax.set_xticks([10, 25, 50, 100], ["10", "25", "50", "100"])
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures / "data_fraction.png", dpi=150)
    plt.close(fig)


def _plot_curves_and_data(results_dir: Path, figures: Path, runs: pd.DataFrame, frac: pd.DataFrame, plt) -> None:
    """One column-width figure for the written report: train/val loss of Models A and B (seed 0) next to
    test macro-F1 vs share of the training data. Skipped when either model is missing."""
    models = {"transformer_bitext": ("Model A", "#e07b39"), "distilbert_full": ("Model B", "#2a6cb0")}
    histories = {}
    for name in models:
        path = results_dir / "runs" / f"{name}__frac1__seed0.json"
        if path.exists() and path.stem in set(runs.run_id):
            histories[name] = load_json(path)
    if len(histories) < len(models) or frac.empty:
        return
    fig, (left, right) = plt.subplots(1, 2, figsize=(3.5, 1.75))
    for name, (label, color) in models.items():
        h = pd.DataFrame(histories[name]["history"])
        left.plot(h.epoch, h.train_loss, "--", color=color, lw=1, label=f"{label} train")
        left.plot(h.epoch, h.val_loss, "-", color=color, lw=1, label=f"{label} val")
        best = histories[name]["best_epoch"]
        left.plot(best, h.loc[h.epoch == best, "val_loss"].iloc[0], "o", color=color, ms=3)
    left.set_xlabel("epoch (dealer data)", fontsize=6.5)
    left.set_ylabel("cross-entropy", fontsize=6.5)
    left.set_title("Training curves (seed 0)", fontsize=7)
    left.legend(fontsize=5, frameon=False)
    for name, (label, color) in models.items():
        g = frac[frac.name == name]
        right.errorbar(g["fraction"] * 100, g["mean"], yerr=g["std"].fillna(0), marker="o", ms=2.5, lw=1,
                       capsize=1.5, color=color, label=label)
    right.set_xscale("log")
    right.set_xticks([10, 25, 50, 100], ["10", "25", "50", "100"])
    right.set_xlabel("% of training texts", fontsize=6.5)
    right.set_ylabel("test macro-F1", fontsize=6.5)
    right.set_title("Data needed", fontsize=7)
    right.legend(fontsize=5, frameon=False)
    for ax in (left, right):
        ax.tick_params(labelsize=5.5)
    fig.tight_layout(pad=0.3, w_pad=0.8)
    fig.savefig(figures / "curves_and_data.png", dpi=300)
    plt.close(fig)


def _write_failures(results_dir: Path, runs: pd.DataFrame) -> None:
    for name in runs.name.unique():
        candidates = [c for c in sorted((results_dir / "predictions").glob(f"{name}__frac1__seed*.csv"))
                      if c.stem in set(runs.run_id)]
        if candidates:
            pred = pd.read_csv(candidates[0])
            wrong = pred[pred.true != pred.pred].sort_values("confidence", ascending=False)
            wrong.to_csv(results_dir / f"failures_{name}.csv", index=False)


def _plot_generalization_gap(figures: Path, runs: pd.DataFrame, plt) -> None:
    """Macro-F1 on seen templates vs new templates per model: the size of the template-memorisation effect."""
    full = runs[(runs.fraction == 1.0) & runs.seen_macro_f1.notna()]
    if full.empty:
        return
    agg = full.groupby("name")[["seen_macro_f1", "macro_f1"]].agg(["mean", "std"])
    agg = agg.sort_values(("macro_f1", "mean"))
    # Horizontal bars sized for one column of a two-column page (3.5 in), so the run names stay
    # readable at print size.
    y = np.arange(len(agg))
    fig, ax = plt.subplots(figsize=(3.5, 3.3))
    ax.barh(y + 0.2, agg[("seen_macro_f1", "mean")], 0.4, xerr=agg[("seen_macro_f1", "std")].fillna(0),
            capsize=1.5, label="seen templates (test_seen)", color="#9ab")
    ax.barh(y - 0.2, agg[("macro_f1", "mean")], 0.4, xerr=agg[("macro_f1", "std")].fillna(0),
            capsize=1.5, label="new templates (test)", color="#258")
    ax.set_yticks(y, agg.index, fontsize=7)
    ax.tick_params(axis="x", labelsize=7)
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("macro-F1", fontsize=8)
    ax.legend(fontsize=6.5, loc="upper center", bbox_to_anchor=(0.35, -0.13), ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(figures / "generalization_gap.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def _plot_accuracy_vs_cost(figures: Path, runs: pd.DataFrame, plt) -> None:
    """Test macro-F1 against single-text CPU latency; marker area grows with the parameter count."""
    full = runs[runs.fraction == 1.0]
    if full.empty:
        return
    agg = full.groupby("name").agg(f1=("macro_f1", "mean"), f1_std=("macro_f1", "std"),
                                   latency=("latency_ms", "median"), params=("params", "first"))
    fig, ax = plt.subplots(figsize=(5.2, 3.3))
    ax.errorbar(agg.latency, agg.f1, yerr=agg.f1_std.fillna(0), fmt="none", ecolor="grey", capsize=2)
    ax.scatter(agg.latency, agg.f1, s=20 + 3 * np.sqrt(agg.params / 1e3), color="#258", alpha=0.8)
    for name, row in agg.iterrows():
        ax.annotate(name, (row.latency, row.f1), textcoords="offset points", xytext=(5, 4), fontsize=7)
    ax.set_xscale("log")
    ax.set(xlabel="CPU latency per text, 1 thread (ms, log scale)", ylabel="test macro-F1",
           title="Accuracy vs cost (marker size ~ parameters)")
    fig.tight_layout()
    fig.savefig(figures / "accuracy_vs_cost.png", dpi=200)
    plt.close(fig)


def cv_tables(cv_dir: Path, dealer_csv: str | Path, dealer_md5: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cross-validation summary: per-fold mean ± std, pooled macro-F1 with template-bootstrap interval,
    and paired comparisons on the pooled predictions (every message tested exactly once)."""
    runs = load_runs(cv_dir, dealer_md5)
    if runs.empty:
        return pd.DataFrame(), pd.DataFrame()
    pooled, comparisons = statistics_tables(cv_dir, dealer_csv, runs)
    rows = []
    for name in dict.fromkeys(runs["name"]):
        g = runs[runs.name == name]
        rows.append({"Run": name, "Folds": g["fold"].nunique(), "Macro-F1 per fold": _mean_std(g.macro_f1),
                     "Macro-F1 seen templates": _mean_std(g.seen_macro_f1), "STOP recall": _mean_std(g.stop_recall),
                     "OOS AUROC (MSP)": _mean_std(g.auroc_msp), "OOS AUROC (energy)": _mean_std(g.auroc_energy),
                     "ECE calibrated": _mean_std(g.ece_calibrated)})
    table = pd.DataFrame(rows)
    if not pooled.empty:
        keep = ["Run", "Test texts", "Templates", "Macro-F1", "95% CI (templates)"]
        table = table.merge(pooled[keep].rename(columns={"Macro-F1": "Pooled macro-F1"}), on="Run", how="left")
    return table, comparisons


def _write_table(df: pd.DataFrame, results_dir: Path, stem: str) -> None:
    if not df.empty:
        df.to_csv(results_dir / f"{stem}.csv", index=False)
        (results_dir / f"{stem}.md").write_text(df.to_markdown(index=False), encoding="utf-8")


def build_report(results_dir: str | Path, dealer_csv: str | Path = "data/dealer_intents.csv",
                 cv_dir: str | Path | None = None) -> None:
    """Build every table and figure from ``results_dir`` (and the cross-validation runs in ``cv_dir``).

    Only runs made on the current version of ``dealer_csv`` are used.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    results_dir = Path(results_dir)
    dealer_md5 = file_md5(dealer_csv)
    runs = load_runs(results_dir, dealer_md5)
    if runs.empty:
        print(f"no results for the current dataset in {results_dir / 'runs'}")
        return
    figures = results_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    table = main_table(runs)
    _write_table(table, results_dir, "main_table")
    reliability = reliability_table(runs)
    _write_table(reliability, results_dir, "reliability")
    frac = data_fraction_table(runs)
    if not frac.empty:
        frac.to_csv(results_dir / "data_fraction.csv", index=False)
        (results_dir / "data_fraction.md").write_text(frac.to_markdown(index=False, floatfmt=".4f"), encoding="utf-8")
    runs.to_csv(results_dir / "all_runs.csv", index=False)

    per_class = []
    for run_id in runs[runs.fraction == 1.0].run_id:
        r = load_json(results_dir / "runs" / f"{run_id}.json")
        per_class.append({"name": r["name"], **r["test"]["per_class_f1"]})
    per_class_df = pd.DataFrame(per_class).groupby("name").mean().round(4) if per_class else pd.DataFrame()
    if per_class:
        per_class_df.to_csv(results_dir / "per_class_f1.csv")

    _plot_curves(results_dir, figures, runs, plt)
    _plot_confusions(results_dir, figures, runs, plt)
    _plot_data_fraction(figures, frac, plt)
    _plot_curves_and_data(results_dir, figures, runs, frac, plt)
    _plot_generalization_gap(figures, runs, plt)
    _plot_accuracy_vs_cost(figures, runs, plt)
    _write_failures(results_dir, runs)
    stats, comparisons = statistics_tables(results_dir, dealer_csv, runs)
    _write_table(stats, results_dir, "statistics")
    _write_table(comparisons, results_dir, "comparisons")
    cv_table, cv_comparisons = pd.DataFrame(), pd.DataFrame()
    if cv_dir is not None and (Path(cv_dir) / "runs").exists():
        cv_table, cv_comparisons = cv_tables(Path(cv_dir), dealer_csv, dealer_md5)
        _write_table(cv_table, results_dir, "cv_table")
        _write_table(cv_comparisons, results_dir, "cv_comparisons")
    html_path = write_html_report(results_dir, runs, table, frac, per_class_df, stats, comparisons,
                                  reliability, cv_table, cv_comparisons)
    print(table.to_markdown(index=False))
    print(f"\nreport written to {results_dir} (single-file version: {html_path})")


# --------------------------------------------------------------------------- single-file HTML report

_CSS = """
:root { --bg:#ffffff; --fg:#1f2328; --muted:#59636e; --line:#d1d9e0; --head:#f6f8fa; --warn-bg:#fff8c5; --warn-line:#d4a72c; }
@media (prefers-color-scheme: dark) {
  :root { --bg:#0d1117; --fg:#e6edf3; --muted:#9198a1; --line:#3d444d; --head:#151b23; --warn-bg:#272115; --warn-line:#9e6a03; }
  img { background:#ffffff; }
}
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--fg); font:15px/1.5 -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }
main { max-width:1150px; margin:0 auto; padding:24px 16px 64px; }
h1 { font-size:26px; margin:0 0 4px; }
h2 { font-size:20px; margin:40px 0 8px; padding-bottom:6px; border-bottom:1px solid var(--line); }
h3 { font-size:16px; margin:24px 0 8px; }
p, li { max-width:75ch; }
.meta { color:var(--muted); margin:0 0 16px; }
.warn { background:var(--warn-bg); border:1px solid var(--warn-line); border-radius:6px; padding:10px 14px; margin:16px 0; }
.scroll { overflow-x:auto; margin:8px 0; }
table { border-collapse:collapse; font-size:13px; font-variant-numeric:tabular-nums; }
th, td { border:1px solid var(--line); padding:5px 9px; text-align:left; vertical-align:top; }
th { background:var(--head); }
img { max-width:100%; height:auto; border:1px solid var(--line); border-radius:6px; }
.grid { display:grid; grid-template-columns:repeat(auto-fill, minmax(420px, 1fr)); gap:16px; }
nav a { margin-right:14px; color:inherit; }
dt { font-weight:600; } dd { margin:0 0 8px 0; color:var(--muted); }
@media (max-width:520px) { .grid { grid-template-columns:1fr; } }
"""


def _img_tag(path: Path, alt: str) -> str:
    import base64

    if not path.exists():
        return ""
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return f'<img src="data:image/png;base64,{data}" alt="{alt}">'


def _table_html(df: pd.DataFrame, index: bool = False) -> str:
    return f'<div class="scroll">{df.to_html(index=index, border=0, escape=True, na_rep="n/a")}</div>'


def write_html_report(results_dir: Path, runs: pd.DataFrame, table: pd.DataFrame, frac: pd.DataFrame,
                      per_class: pd.DataFrame, stats: pd.DataFrame, comparisons: pd.DataFrame,
                      reliability: pd.DataFrame, cv_table: pd.DataFrame, cv_comparisons: pd.DataFrame,
                      n_failures: int = 10) -> Path:
    """Write ``report.html``: every table and figure in one self-contained file (images embedded)."""
    import html
    from datetime import datetime

    figures = results_dir / "figures"
    names = list(dict.fromkeys(runs[runs.fraction == 1.0]["name"]))
    first = load_json(results_dir / "runs" / f"{runs.run_id.iloc[0]}.json")
    is_quick = any(load_json(results_dir / "runs" / f"{r}.json").get("quick") for r in runs.run_id)

    parts = [
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>",
        "<meta name='viewport' content='width=device-width, initial-scale=1'>",
        f"<title>Text2Deep Results</title><style>{_CSS}</style></head><body><main>",
        "<h1>Text2Deep results</h1>",
        f"<p class='meta'>ENSF 519 Group 03 &middot; generated {datetime.now():%Y-%m-%d %H:%M} from "
        f"{html.escape(str(results_dir))} &middot; {len(runs)} runs, seeds {sorted(runs.seed.unique().tolist())}"
        f" &middot; device {html.escape(str(first.get('device')))} &middot; torch {html.escape(str(first.get('torch_version')))}</p>",
    ]
    if is_quick:
        parts.append("<div class='warn'><strong>Smoke test only.</strong> These runs used the <code>--quick</code> "
                     "settings (1 seed, 2 training epochs, 1 Bitext epoch on 3,000 texts). The numbers check that the "
                     "pipeline works and are not results to report.</div>")
    parts.append("<nav><a href='#main'>Main table</a><a href='#reliability'>Out-of-scope &amp; calibration</a>"
                 "<a href='#stats'>Statistics</a><a href='#cv'>Cross-validation</a><a href='#challenge'>Challenge set</a><a href='#data'>Data needed</a><a href='#intents'>Per intent</a>"
                 "<a href='#curves'>Training curves</a><a href='#confusion'>Confusion matrices</a>"
                 "<a href='#failures'>Failure cases</a><a href='#metrics'>Metrics</a></nav>")

    parts += ["<h2 id='main'>Main comparison (100% of training data)</h2>",
              "<p>Mean ± standard deviation over seeds. All metrics except <em>Macro-F1 seen templates</em> use the "
              "held-out test set, whose phrasing templates never appear in training. <em>Macro-F1 seen templates</em> "
              "uses held-out messages built from training templates with new slot values; the gap between the two "
              "shows how much a model relies on memorised phrasings. Latency is the median time to classify one "
              "text on CPU, including preprocessing.</p>", _table_html(table)]

    parts += ["<div class='grid'>", f"<div>{_img_tag(figures / 'generalization_gap.png', 'seen vs new phrasing')}</div>",
              f"<div>{_img_tag(figures / 'accuracy_vs_cost.png', 'accuracy vs cost')}</div>", "</div>"]

    parts += ["<h2 id='reliability'>Out-of-scope detection and calibration</h2>",
              "<p>OOS: how well a score separates the dealer test texts from 1,000 CLINC150 out-of-scope texts. "
              "MSP is the maximum softmax probability; energy is the log-sum-exp of the logits (Liu et al., 2020). "
              "FPR@95 is the share of out-of-scope texts still accepted when 95% of dealer texts are accepted (lower "
              "is better). <em>OOS handed off at 0.7</em> is the share of out-of-scope texts below the hand-off "
              "threshold, so a person sees them. ECE is the expected calibration error (15 bins); the temperature is "
              "fitted on the validation set (Guo et al., 2017) and changes confidence, never the predicted intent.</p>",
              _table_html(reliability)]

    parts.append("<h2 id='stats'>Uncertainty, model comparisons and the STOP rule</h2>")
    if stats.empty:
        parts.append("<p>No prediction files found.</p>")
    else:
        parts += ["<p>Macro-F1 is averaged over seeds. The 95% interval resamples test <em>templates</em> "
                  "(2,000 cluster-bootstrap rounds), because texts from one template are not independent. "
                  "The STOP columns put an opt-out keyword rule in front of the model: "
                  "<em>strict</em> fires only when the text is just a keyword such as STOP or UNSUBSCRIBE (plus filler "
                  "words); <em>broad</em> fires on a keyword anywhere. False opt-outs are non-STOP test texts treated "
                  "as opt-outs (mean over seeds).</p>", _table_html(stats)]
        if not comparisons.empty:
            parts += ["<h3>Paired comparisons (template bootstrap)</h3>",
                      "<p>Difference in macro-F1 (Model minus vs) on the same resampled templates. "
                      "<em>p (not better)</em> is the share of rounds where Model did not beat vs; an interval that "
                      "contains 0 means the test set cannot separate the two models.</p>", _table_html(comparisons)]

    parts.append("<h2 id='cv'>5-fold template cross-validation</h2>")
    if cv_table.empty:
        parts.append("<p>No cross-validation runs found (run <code>python -m text2deep.run_all --cv</code>).</p>")
    else:
        parts += ["<p>Each intent's templates are dealt into 5 folds; each fold is the test set once, the next fold "
                  "is the validation set, the rest is training data. Every message is tested exactly once, so the "
                  "pooled macro-F1 uses all 3,000 texts and all templates, and its interval is much narrower than on "
                  "the single test split.</p>", _table_html(cv_table)]
        if not cv_comparisons.empty:
            parts += ["<h3>Paired comparisons on the pooled cross-validation predictions</h3>",
                      _table_html(cv_comparisons)]

    parts.append("<h2 id='challenge'>Challenge set (200 texts written independently of the templates)</h2>")
    challenge_path = results_dir / "challenge.csv"
    if challenge_path.exists():
        parts += ["<p>Longer, messier and more indirect texts than the generated data, 20 per intent, never used for "
                  "training or model selection (<code>python -m text2deep.challenge</code>). The best estimate here of "
                  "how each model handles real customer wording. The interval resamples the 200 texts.</p>",
                  _table_html(pd.read_csv(challenge_path))]
        paired_path = results_dir / "challenge_comparisons.csv"
        if paired_path.exists() and paired_path.stat().st_size > 1:
            parts += ["<h3>Paired comparisons on the challenge set</h3>", _table_html(pd.read_csv(paired_path))]
    else:
        parts.append("<p>Not evaluated yet: run <code>python -m text2deep.challenge</code>, then rebuild the report.</p>")

    parts.append("<h2 id='data'>How much labelled data is needed</h2>")
    if frac.empty:
        parts.append("<p>No data-fraction runs found.</p>")
    else:
        pivot = frac.pivot(index="name", columns="fraction", values="mean").round(4)
        pivot.columns = [f"{c:.0%}" for c in pivot.columns]
        parts += ["<p>Test macro-F1 when training on a share of the dealer training set.</p>",
                  _table_html(pivot, index=True), _img_tag(figures / "data_fraction.png", "data fraction plot")]

    parts.append("<h2 id='intents'>F1 for each intent (test set)</h2>")
    parts.append(_table_html(per_class, index=True) if not per_class.empty else "<p>n/a</p>")

    parts.append("<h2 id='curves'>Training curves (first seed)</h2><div class='grid'>")
    parts += [f"<div><h3>{html.escape(n)}</h3>{_img_tag(figures / f'curves_{n}.png', f'curves {n}')}</div>"
              for n in names if (figures / f"curves_{n}.png").exists()]
    parts.append("</div>")

    parts.append("<h2 id='confusion'>Confusion matrices (test set, first seed)</h2><div class='grid'>")
    parts += [f"<div>{_img_tag(figures / f'confusion_{n}.png', f'confusion {n}')}</div>"
              for n in names if (figures / f"confusion_{n}.png").exists()]
    parts.append("</div>")

    parts.append(f"<h2 id='failures'>Failure cases (most confident mistakes, first seed, top {n_failures})</h2>")
    for n in names:
        path = results_dir / f"failures_{n}.csv"
        if path.exists():
            wrong = pd.read_csv(path)
            parts.append(f"<h3>{html.escape(n)} ({len(wrong)} errors)</h3>")
            if len(wrong):
                parts.append(_table_html(wrong[["text", "true", "pred", "confidence"]].head(n_failures)))

    parts.append("""<h2 id='metrics'>What the metrics mean</h2><dl>
<dt>Macro-F1</dt><dd>Main metric: F1 averaged over the 10 intents, each counted equally, on test texts whose phrasing templates are not in training.</dd>
<dt>Macro-F1 seen templates</dt><dd>The same on held-out texts that reuse training templates with new car, colour, day or price values.</dd>
<dt>STOP recall</dt><dd>Share of opt-out texts classified as stop_texting. A miss is a CASL/TCPA risk.</dd>
<dt>OOS AUROC</dt><dd>How well a confidence score separates dealer texts from 1,000 CLINC150 out-of-scope texts (0.5 = no separation).</dd>
<dt>ECE</dt><dd>Average gap between how confident the model is and how often it is right (0 = perfectly calibrated).</dd>
<dt>Hand-off rate</dt><dd>Share of test texts with confidence below 0.7, which Merto would pass to a person (a predicted STOP is always honoured, never handed off).</dd>
<dt>Params / Trainable</dt><dd>All parameters / parameters updated in training (the frozen DistilBERT trains only its output layer).</dd>
<dt>Size (MB)</dt><dd>Checkpoint folder size on disk.</dd></dl>""")
    parts.append("</main></body></html>")

    path = results_dir / "report.html"
    path.write_text("\n".join(parts), encoding="utf-8")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", default="results")
    parser.add_argument("--dealer-csv", default="data/dealer_intents.csv")
    parser.add_argument("--cv-results", default="results_cv",
                        help="cross-validation results to include (skipped if the folder does not exist)")
    args = parser.parse_args()
    build_report(args.results, args.dealer_csv, cv_dir=args.cv_results)


if __name__ == "__main__":
    main()
