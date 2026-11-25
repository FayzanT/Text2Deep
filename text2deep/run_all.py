"""Run every experiment in the config (all models x data fractions x seeds), then build the report.

Usage::

    python -m text2deep.run_all                                  # everything in configs/experiments.yaml
    python -m text2deep.run_all --only transformer_bitext distilbert_full --seeds 0
    python -m text2deep.run_all --skip-existing                  # resume after an interruption
    python -m text2deep.run_all --quick                          # 1-2 epoch smoke test of the whole pipeline
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from text2deep.experiment import load_data, run_experiment, run_id_for
from text2deep.utils import deep_update, load_yaml

QUICK_OVERRIDES = {
    "evaluation": {"latency_samples": 20},
    "paths": {"results": "results_quick", "checkpoints": "checkpoints_quick", "artifacts": "artifacts_quick"},
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/experiments.yaml")
    parser.add_argument("--only", nargs="*", help="run names to include (default: all)")
    parser.add_argument("--seeds", nargs="*", type=int, help="override the seeds in the config")
    parser.add_argument("--fractions", nargs="*", type=float, help="override each run's data fractions")
    parser.add_argument("--skip-existing", action="store_true", help="skip runs whose results JSON exists")
    parser.add_argument("--quick", action="store_true", help="smoke test: few epochs, writes to *_quick dirs")
    parser.add_argument("--no-report", action="store_true")
    args = parser.parse_args()

    config = load_yaml(args.config)
    if args.quick:
        config = deep_update(config, QUICK_OVERRIDES)
    seeds = args.seeds if args.seeds is not None else ([0] if args.quick else config["seeds"])
    runs = [r for r in config["runs"] if not args.only or r["name"] in args.only]
    if args.only and len(runs) != len(args.only):
        known = [r["name"] for r in config["runs"]]
        raise SystemExit(f"unknown run name(s) in --only; known: {known}")

    loaded = load_data(config)
    if loaded["bitext"] is None:
        print("note: Bitext not found in data/external (run `python -m text2deep.download`)")
    if loaded["oos"] is None:
        print("note: CLINC150 not found in data/external; out-of-scope AUROC will be skipped")

    jobs = []
    for run in runs:
        if args.quick:
            run = deep_update(run, {"train": {"max_epochs": 2, "patience": 2}})
        fractions = args.fractions or run.get("fractions", [1.0])
        for fraction in fractions:
            for seed in seeds:
                jobs.append((run, seed, float(fraction)))

    results_dir = Path(config["paths"]["results"])
    start = time.perf_counter()
    for i, (run, seed, fraction) in enumerate(jobs, 1):
        run_id = run_id_for(run["name"], fraction, seed)
        if args.skip_existing and (results_dir / "runs" / f"{run_id}.json").exists():
            print(f"[{i}/{len(jobs)}] skip {run_id} (exists)")
            continue
        print(f"[{i}/{len(jobs)}] {run_id}")
        run_experiment(config, run, seed, fraction, loaded, quick=args.quick)
    print(f"\nall {len(jobs)} runs finished in {(time.perf_counter() - start) / 60:.1f} min")

    if not args.no_report:
        from text2deep.report import build_report

        build_report(results_dir)


if __name__ == "__main__":
    main()
