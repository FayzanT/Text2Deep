# Results v1: the dataset with 204 templates ("before")

These are **not** the final results. They are kept as evidence for one experiment: does more variety
of phrasing in the training data help? This folder holds every run on the first version of the dealer
dataset (204 templates, 203 distinct). The final results in `results/` use version 2 (336 templates,
335 distinct) with the same models, settings, seeds and evaluation.

* `dealer_intents_v1.csv`: the exact dataset these runs used (MD5 `ae28ae98`, stored in every run JSON).
* Everything else has the same layout as `results/` (see the main README, section Outputs), except the
  challenge comparison files (`challenge_comparisons`, `challenge_versions`), which were added later.
* Not included: cross-validation (run only for version 2) and model weights (overwritten by version 2).

To rebuild this report:

```bash
python -m text2deep.report --results results_v1_203templates \
    --dealer-csv results_v1_203templates/dealer_intents_v1.csv --cv-results none
```
