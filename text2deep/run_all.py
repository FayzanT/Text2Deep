"""Run every experiment in the config (all models x data fractions x seeds), then build the report.

Usage::

    python -m text2deep.run_all                                  # everything in configs/experiments.yaml
    python -m text2deep.run_all --only transformer_bitext distilbert_full --seeds 0
    python -m text2deep.run_all --skip-existing                  # resume after an interruption
    python -m text2deep.run_all --quick                          # 1-2 epoch smoke test of the whole pipeline
    python -m text2deep.run_all --cv                             # 5-fold template cross-validation
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from text2deep.data import assign_cv_split, check_no_leakage
from text2deep.experiment import load_data, run_experiment, run_id_for
from text2deep.report import build_report, file_md5
from text2deep.utils import deep_update, load_json, load_yaml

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
    parser.add_argument("--cv", action="store_true",
                        help="template-grouped k-fold cross-validation (settings under cross_validation)")
    parser.add_argument("--no-report", action="store_true")
    args = parser.parse_args()

    config = load_yaml(args.config)
    main_results = Path(config["paths"]["results"])
    if args.quick:
        config = deep_update(config, QUICK_OVERRIDES)
    cv = config["cross_validation"] if args.cv else None
    if cv:
        # A quick CV smoke test gets its own folders: the run ids are the same as the real CV's, so
        # writing to results_cv would overwrite the real CV results with 2-epoch numbers.
        suffix = "_quick" if args.quick else ""
        config = deep_update(config, {"paths": {"results": cv["results"] + suffix,
                                                "checkpoints": cv["checkpoints"] + suffix},
                                      "save_checkpoints": False})
    default_seeds = [0] if args.quick else (cv["seeds"] if cv else config["seeds"])
    seeds = args.seeds if args.seeds is not None else default_seeds
    runs = [r for r in config["runs"] if (not args.only or r["name"] in args.only) and (not cv or r["name"] in cv["runs"])]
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
        fractions = [1.0] if cv else (args.fractions or run.get("fractions", [1.0]))
        for fold in (range(int(cv["n_folds"])) if cv else [None]):
            for fraction in fractions:
                for seed in seeds:
                    jobs.append((run, seed, float(fraction), fold))

    results_dir = Path(config["paths"]["results"])
    dealer_md5 = file_md5(config["data"]["dealer_csv"])
    start = time.perf_counter()
    fold_data: dict = {}
    for i, (run, seed, fraction, fold) in enumerate(jobs, 1):
        run_id = run_id_for(run["name"], fraction, seed, fold)
        existing = results_dir / "runs" / f"{run_id}.json"
        if args.skip_existing and existing.exists() and load_json(existing).get("dealer_csv_md5") == dealer_md5:
            print(f"[{i}/{len(jobs)}] skip {run_id} (exists for this dataset version)")
            continue
        print(f"[{i}/{len(jobs)}] {run_id}")
        if fold is not None and fold not in fold_data:
            dealer = assign_cv_split(loaded["dealer"].drop(columns="split"), fold, int(cv["n_folds"]),
                                     float(config["data"]["seen_test_ratio"]), int(cv["split_seed"]))
            check_no_leakage(dealer)
            fold_data[fold] = {**loaded, "dealer": dealer}
        run_experiment(config, run, seed, fraction, fold_data.get(fold, loaded), quick=args.quick, fold=fold)
    print(f"\nall {len(jobs)} runs finished in {(time.perf_counter() - start) / 60:.1f} min")

    if not args.no_report:
        if cv:
            build_report(main_results, config["data"]["dealer_csv"], cv_dir=results_dir)
        else:
            build_report(results_dir, config["data"]["dealer_csv"])


if __name__ == "__main__":
    main()
