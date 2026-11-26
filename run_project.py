"""Run the core comparison or the complete proposal matrix, resuming finished runs."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent

if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--suite", choices=["local","core","proposal"], default="core")
    parser.add_argument("--output", type=Path, default=ROOT/"runs")
    parser.add_argument("--pretrained", default="distilbert/distilbert-base-uncased")
    parser.add_argument("--force", action="store_true", help="Retrain completed experiments in this output folder.")
    parser.add_argument("--device", choices=["cpu", "cuda"], help="Defaults to CUDA if available, otherwise CPU.")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch", type=int, default=32)
    args = parser.parse_args()
    args.output = args.output.resolve()
    prepare_cmd = [sys.executable, str(ROOT/"prepare.py")]
    if args.suite != "local":
        prepare_cmd.append("--external")
    subprocess.run(prepare_cmd, check=True)
    fingerprint = hashlib.sha256((ROOT/"data/dealer.csv").read_bytes()).hexdigest()
    seeds = [42,43,44] if args.suite == "proposal" else [42]
    models = ["baseline","scratch"] if args.suite == "local" else ["baseline","scratch","bitext","distilbert"]
    if args.suite == "proposal":
        models += ["bilstm","frozen"]
    for seed in seeds:
        for model in models:
            fractions = [1.]
            if args.suite == "proposal" and model in ["bitext","distilbert"]:
                fractions += [.1,.25,.5]
            for fraction in fractions:
                dest = args.output/f"{model}_s{seed}_f{fraction:g}"
                checkpoint = dest/("model.joblib" if model == "baseline" else "model.pt")
                config_path = dest/"config.json"
                matches_data = config_path.is_file() and json.loads(config_path.read_text()).get("dataset_sha256") == fingerprint
                if matches_data and (dest/"metrics.json").is_file() and checkpoint.is_file() and not args.force:
                    print(f"Using completed run {dest.name}",flush=True)
                    continue
                cmd = [sys.executable,str(ROOT/"train.py"),model,"--seed",str(seed),
                       "--fraction",str(fraction),"--output",str(args.output),"--pretrained",args.pretrained,
                       "--threads",str(args.threads),"--batch",str(args.batch)]
                if args.device:
                    cmd.extend(["--device",args.device])
                subprocess.run(cmd,check=True)
    subprocess.run([sys.executable,str(ROOT/"summarize.py"),"--runs",str(args.output),"--output",str(args.output.parent / (args.output.name + "_results"))],check=True)
