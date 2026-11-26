"""Build comparison tables, grouped seed statistics, confusion matrices and loss curves."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent

if __name__ == "__main__":
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--runs",type=Path,default=ROOT/"runs")
    p.add_argument("--output",type=Path,default=ROOT/"results")
    a = p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    records = []
    for path in sorted(a.runs.glob("*/metrics.json")):
        records.append(json.loads(path.read_text()))
        run = path.parent
        df = pd.read_csv(run/"predictions.csv")
        labels = sorted(df.intent.unique())
        cm = pd.crosstab(df.intent,df.prediction).reindex(index=labels,columns=labels,fill_value=0)
        cm.to_csv(a.output/f"{run.name}_confusion.csv")
        df[df.intent != df.prediction].to_csv(a.output/f"{run.name}_errors.csv",index=False)
        fig,ax = plt.subplots(figsize=(6.6,5.4),layout="constrained")
        ax.imshow(cm,cmap="Blues")
        ax.set_xticks(range(len(labels)),labels,rotation=55,ha="right",fontsize=8)
        ax.set_yticks(range(len(labels)),labels,fontsize=8)
        ax.set(xlabel="Predicted intent",ylabel="Actual intent",title=run.name.replace("_"," "))
        for i in range(len(labels)):
            for j in range(len(labels)):
                v = cm.iloc[i,j]
                if v:
                    ax.text(j,i,str(v),ha="center",va="center",fontsize=8,color="white" if v>cm.values.max()/2 else "black")
        fig.savefig(a.output/f"{run.name}_confusion.png",dpi=150)
        plt.close(fig)
        if (run/"history.csv").exists():
            h = pd.read_csv(run/"history.csv")
            fig,ax = plt.subplots(figsize=(4.2,2.45),layout="constrained")
            ax.plot(h.epoch,h.train_loss,"o-",label="Training")
            ax.plot(h.epoch,h.val_loss,"s--",label="Validation")
            ax.set(xlabel="Epoch",ylabel="Cross-entropy loss",title=run.name.split("_")[0])
            ax.legend(frameon=False,fontsize=8)
            fig.savefig(a.output/f"{run.name}_loss.png",dpi=150)
            plt.close(fig)
    if not records:
        p.error("No completed runs. Train a model first.")
    metrics = pd.DataFrame(records).sort_values(["fraction","model","seed"])
    metrics.to_csv(a.output/"all_runs.csv",index=False)
    fields = [c for c in ["macro_f1","accuracy","optout_recall","oos_auroc","training_sec","median_ms","checkpoint_mb","params","trainable"] if c in metrics]
    metrics.groupby(["model","fraction"])[fields].agg(["count","mean","std"]).to_csv(a.output/"seed_summary.csv")
