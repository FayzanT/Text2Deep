"""Aggregate run results into the tables and figures used in the final report.

Usage::

    python -m text2deep.report [--results results]

Writes to <results>/:
* report.html                      everything below in one self-contained file (open in a browser)
* main_table.md / main_table.csv  mean ± std over seeds for every run at 100% data
* data_fraction.md / .csv          macro-F1 vs training-data fraction (Models A and B)
* per_class_f1.csv                 per-intent F1 (mean over seeds)
* figures/curves_<name>.png        train/val loss and val macro-F1 per epoch (seed 0)
* figures/confusion_<name>.png     test confusion matrix (seed 0)
* figures/data_fraction.png        data-needed curve
* failures_<name>.csv              misclassified test texts (seed 0), most confident first
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from text2deep.intents import INTENTS
from text2deep.utils import load_json

MAIN_COLUMNS = [
    ("macro_f1", "Macro-F1"), ("accuracy", "Accuracy"), ("stop_recall", "STOP recall"),
    ("oos_auroc", "OOS AUROC"), ("handoff_rate", "Hand-off rate"),
]


def load_runs(results_dir: Path) -> pd.DataFrame:
    """One row per run JSON with the flattened headline numbers."""
    rows = []
    for path in sorted((results_dir / "runs").glob("*.json")):
        r = load_json(path)
        rows.append({
            "run_id": r["run_id"], "name": r["name"], "model": r["model"], "description": r.get("description", ""),
            "seed": r["seed"], "fraction": r["fraction"],
            "macro_f1": r["test"]["macro_f1"], "accuracy": r["test"]["accuracy"],
            "stop_recall": r["test"]["stop_recall"], "handoff_rate": r["test"]["handoff_rate"],
            "oos_auroc": r.get("oos_auroc"), "val_macro_f1": r["val"]["macro_f1"],
            "params": r["params"]["total"], "trainable_params": r["params"]["trainable"],
            "train_seconds": r["train_seconds"], "pretrain_seconds": r.get("pretrain_seconds", 0.0),
            "latency_ms": r["latency_cpu"]["median_ms"], "checkpoint_mb": r.get("checkpoint_mb"),
            "best_epoch": r.get("best_epoch"), "device": r.get("device"),
        })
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


def data_fraction_table(runs: pd.DataFrame) -> pd.DataFrame:
    multi = runs.groupby("name")["fraction"].nunique()
    names = multi[multi > 1].index
    sub = runs[runs.name.isin(names)]
    if sub.empty:
        return pd.DataFrame()
    agg = sub.groupby(["name", "fraction"])["macro_f1"].agg(["mean", "std", "count"]).reset_index()
    return agg


def _plot_curves(results_dir: Path, figures: Path, runs: pd.DataFrame, plt) -> None:
    for name in runs.name.unique():
        candidates = sorted((results_dir / "runs").glob(f"{name}__frac1__seed*.json"))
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
        candidates = sorted((results_dir / "runs").glob(f"{name}__frac1__seed*.json"))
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


def _write_failures(results_dir: Path, runs: pd.DataFrame) -> None:
    for name in runs.name.unique():
        candidates = sorted((results_dir / "predictions").glob(f"{name}__frac1__seed*.csv"))
        if candidates:
            pred = pd.read_csv(candidates[0])
            wrong = pred[pred.true != pred.pred].sort_values("confidence", ascending=False)
            wrong.to_csv(results_dir / f"failures_{name}.csv", index=False)


def build_report(results_dir: str | Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    results_dir = Path(results_dir)
    runs = load_runs(results_dir)
    if runs.empty:
        print(f"no results in {results_dir / 'runs'}")
        return
    figures = results_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    table = main_table(runs)
    table.to_csv(results_dir / "main_table.csv", index=False)
    (results_dir / "main_table.md").write_text(table.to_markdown(index=False), encoding="utf-8")
    frac = data_fraction_table(runs)
    if not frac.empty:
        frac.to_csv(results_dir / "data_fraction.csv", index=False)
        (results_dir / "data_fraction.md").write_text(frac.to_markdown(index=False, floatfmt=".4f"), encoding="utf-8")
    runs.to_csv(results_dir / "all_runs.csv", index=False)

    per_class = []
    for path in sorted((results_dir / "runs").glob("*__frac1__*.json")):
        r = load_json(path)
        per_class.append({"name": r["name"], **r["test"]["per_class_f1"]})
    per_class_df = pd.DataFrame(per_class).groupby("name").mean().round(4) if per_class else pd.DataFrame()
    if per_class:
        per_class_df.to_csv(results_dir / "per_class_f1.csv")

    _plot_curves(results_dir, figures, runs, plt)
    _plot_confusions(results_dir, figures, runs, plt)
    _plot_data_fraction(figures, frac, plt)
    _write_failures(results_dir, runs)
    html_path = write_html_report(results_dir, runs, table, frac, per_class_df)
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
                      per_class: pd.DataFrame, n_failures: int = 10) -> Path:
    """Write ``report.html``: every table and figure in one self-contained file (images embedded)."""
    import html
    from datetime import datetime

    figures = results_dir / "figures"
    names = list(dict.fromkeys(runs[runs.fraction == 1.0]["name"]))
    first = load_json(next((results_dir / "runs").glob("*.json")))
    is_quick = any(load_json(p).get("quick") for p in (results_dir / "runs").glob("*.json"))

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
    parts.append("<nav><a href='#main'>Main table</a><a href='#data'>Data needed</a><a href='#intents'>Per intent</a>"
                 "<a href='#curves'>Training curves</a><a href='#confusion'>Confusion matrices</a>"
                 "<a href='#failures'>Failure cases</a><a href='#metrics'>Metrics</a></nav>")

    parts += ["<h2 id='main'>Main comparison (100% of training data)</h2>",
              "<p>Mean ± standard deviation over seeds on the held-out dealer test set. Latency is the median time "
              "to classify one text on CPU, including preprocessing.</p>", _table_html(table)]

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
<dt>Macro-F1</dt><dd>Main metric: F1 averaged over the 10 intents, each counted equally.</dd>
<dt>STOP recall</dt><dd>Share of opt-out texts classified as stop_texting. A miss is a CASL/TCPA risk.</dd>
<dt>OOS AUROC</dt><dd>How well the top softmax probability separates dealer texts from 1,000 CLINC150 out-of-scope texts (0.5 = no separation).</dd>
<dt>Hand-off rate</dt><dd>Share of test texts with confidence below 0.7, which Merto would pass to a person.</dd>
<dt>Params / Trainable</dt><dd>All parameters / parameters updated in training (the frozen DistilBERT trains only its output layer).</dd>
<dt>Size (MB)</dt><dd>Checkpoint folder size on disk.</dd></dl>""")
    parts.append("</main></body></html>")

    path = results_dir / "report.html"
    path.write_text("\n".join(parts), encoding="utf-8")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", default="results")
    build_report(parser.parse_args().results)


if __name__ == "__main__":
    main()
