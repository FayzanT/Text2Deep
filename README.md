# Text2Deep

**ENSF 519 final project, Group 03:** Muneeb Ali, Rohan Kapila, Fayzan Toor, Youssef Saad

Text2Deep is an intent classifier for car-dealership customer texts, built for our client Merto.ai.
It takes one customer text (for example "still got the grey one?") and outputs a probability for
each of 10 intents. Merto uses the result to pick its next step: reply, book a time, honour a STOP,
or pass the text to a person when the model is unsure.

We compare two deep learning models against a TF-IDF baseline:

| | Model A | Model B |
|---|---|---|
| Architecture | Transformer encoder, **our own PyTorch code** (4 layers, 4 heads, d=256, 2.6M params) | DistilBERT `distilbert-base-uncased` (66M params) + new output layer |
| Starting point | Random weights | Pretrained (Hugging Face) |
| Training | Stage 1 on Bitext customer-support intents, then stage 2 on our dealer data | Fine-tuned on dealer data (lr 2e-5, up to 10 epochs, early stopping) |

**Quick start:** see [How to run it](#how-to-run-it-step-by-step-guide) to set up and reproduce the
results, and [What the results mean](#what-the-results-mean) to read the report. All commands run
from the repository root; every path and setting is in `configs/experiments.yaml`.

## Start here: the project in five minutes

**The problem.** A dealership's customers text short, informal messages. Merto's assistant must know
what each one wants before it can act, and it must never miss an opt-out (CASL/TCPA). The model reads
one text and returns a probability for each of 10 intents:

| Intent | Example | What Merto does |
|---|---|---|
| `availability` | is the grey 2022 camry still there? | Checks stock and replies |
| `price` | whats ur best price out the door | Replies or tells the salesperson |
| `book_appointment` | can i come see it sat morning | Books a time |
| `reschedule_cancel` | cant make it at 3, tmrw instead? | Moves or cancels the booking |
| `trade_in` | wat would u give me for my 2017 civic | Starts a trade-in quote |
| `financing` | do u guys do financing w bad credit | Sends to the finance team |
| `car_features` | does it have carplay and heated seats | Answers from the listing |
| `talk_to_person` | can i just talk to a real person | Hands to the salesperson |
| `stop_texting` | pls stop texting me | Stops all messages (always honoured) |
| `other` | ok thanks! | No action needed |

```mermaid
flowchart LR
    T["Customer text"] --> N["Normalise + mask<br/>&lt;NAME&gt; &lt;PHONE&gt; &lt;PRICE&gt;"] --> C["Intent classifier<br/>10 probabilities"]
    C -->|"stop_texting"| S["Stop all texts"]
    C -->|"confidence &ge; 0.7"| A["Intent's action"]
    C -->|"confidence &lt; 0.7"| H["Hand to a person"]
```

**The pipeline.** Everything runs from `configs/experiments.yaml`:

```mermaid
flowchart LR
    G["datagen/<br/>335 templates → 3,000 texts"] --> D["data/dealer_intents.csv<br/>split by template"]
    X["download.py<br/>Bitext, CLINC150"] --> E
    D --> E["experiment.py<br/>train one model, one seed"]
    E --> R["results/runs/*.json<br/>predictions, checkpoints"]
    R --> P["report.py + stats.py<br/>tables, figures, bootstrap"]
    CH["data/challenge_set.csv"] --> Q["challenge.py"] --> P
    P --> H["results/report.html"]
```

**Principles we follow** (each is enforced in code, not just stated):

1. **Test on phrasing the model has never seen.** The data comes from templates, so val and test hold
   out whole templates (`data.assign_grouped_splits`). A second set, `test_seen`, keeps training
   templates with new values so the report can show how much a model memorised.
2. **Touch the test set once.** Epochs are chosen on validation; test, `test_seen`, the challenge set
   and CLINC150 are only scored at the end.
3. **Compare models fairly.** Same split, same preprocessing, same seeds, same stopping rule, same
   number of optimiser steps at every data fraction, latency on one CPU thread for every model.
4. **Report uncertainty, not just means.** 3 seeds, 95% intervals that resample templates, paired
   tests between models, and 5-fold template cross-validation in which every text is tested once.
5. **Measure what the client needs.** STOP recall, the hand-off rate, out-of-scope detection,
   calibration of the confidence that drives the hand-off, latency and size, not only accuracy.
6. **Every number is traceable.** Each results JSON stores its config, seed, dataset fingerprint
   (MD5), device and library version; the report ignores runs from another dataset version.

## Repository layout

```
configs/experiments.yaml     every run (the proposal's Table 2 plus the added runs): hyper-parameters, seeds, fractions, CV
data/dealer_intents.csv      our dealer dataset (3,000 texts, 10 intents, frozen template-grouped split)
data/challenge_set.csv       200 hand-written test texts, independent of the templates (test only)
data/external/               Bitext + CLINC150 (downloaded by text2deep.download, not committed)
text2deep/
  intents.py                 the 10 intents and Merto's action for each
  preprocess.py              lower-casing + <NAME>/<PHONE>/<PRICE>/<VIN>/<EMAIL> masking
  tokenizer.py               word-level and subword (BPE) tokenizers for the scratch models
  data.py                    loading, template-grouped splits, CV folds, leakage checks, subsampling, batching
  models/transformer.py      Model A: multi-head attention, encoder blocks, positions (from scratch)
  models/bilstm.py           BiLSTM ablation
  models/distilbert.py       Model B wrapper (full fine-tune or frozen encoder)
  models/sentence_encoder.py frozen sentence encoder (MiniLM, BGE, MPNet) for the embedding baselines
  baseline.py                TF-IDF + logistic regression
  training.py                AdamW, warmup/decay schedule, early stopping on val macro-F1
  metrics.py                 macro-F1, STOP recall, hand-off, OOS (MSP/energy AUROC, FPR@95), calibration, latency
  stats.py                   template bootstrap intervals, paired model tests, STOP keyword rule
  experiment.py              runs one (model, seed, data fraction) and saves results + checkpoint
  run_all.py                 runs the whole grid (or --cv: 5-fold template cross-validation), then the report
  report.py                  all tables and figures, and the single-file results/report.html
  challenge.py               scores every trained checkpoint on data/challenge_set.csv
  predict.py                 classify texts with any checkpoint and show Merto's routing
  download.py                downloads Bitext, CLINC150 and the extra intent corpora
  datagen/                   builds data/dealer_intents.csv (templates + informal rewrites)
tests/test_pipeline.py       fast unit tests (no downloads)
notebooks/run_on_colab.ipynb runs everything on a Colab GPU
report/                      the group report source (Typst) and its diagrams
docs/                        DATA.md, EVALUATION.md, DECISIONS.md, DEPLOYMENT.md; course/ (assignment
                             instructions and rubric), proposal/ (our proposal)
results/                     final results: report.html, tables, figures, one JSON per run
results_v1_203templates/     the same runs on dataset v1 (fewer templates), kept as the "before" evidence
checkpoints/                 trained models (DistilBERT ones are not committed, see Checkpoints)
```

## Data

3,000 synthetic dealer texts (10 intents, 300 each) generated from phrasing templates, split by template so test phrasing is never seen in training; a 200-text challenge set written independently; Bitext, Banking77, MASSIVE and HWU64 for Model A's stage 1; CLINC150 for out-of-scope detection. Sources, licenses, the generation process, the split and its checks are in **[docs/DATA.md](docs/DATA.md)**. Download the external data with `python -m text2deep.download`.

## How to run it: step-by-step guide

### What a full run does

`python -m text2deep.run_all` trains and evaluates every model below, on every data fraction, with
3 seeds: 51 training runs in total. It then builds the report. Each run:

1. loads the dealer data and keeps the requested share of the training split;
2. for the scratch models, builds the word vocabulary from that training data + Bitext and trains on
   Bitext first (cached per model, seed and vocabulary);
3. trains on the dealer training set, keeping the epoch with the best validation macro-F1;
4. evaluates once on the held-out test set, the `test_seen` set and the 1,000 CLINC150 out-of-scope
   texts, and fits a calibration temperature on the validation set;
5. times single-message predictions on one CPU thread;
6. saves a results JSON, the test predictions and a checkpoint.

`python -m text2deep.run_all --cv` then runs the 5-fold template cross-validation (11 models x 5
folds = 55 runs, 1 seed, into `results_cv/`; neural-network weights are not saved) and `python -m text2deep.challenge`
scores every checkpoint on the challenge set. Rebuild the report afterwards with
`python -m text2deep.report --cv-results results_cv`.

### Option A: Google Colab (recommended)

1. Open `notebooks/run_on_colab.ipynb` in Colab: File → Upload notebook, or File → Open notebook →
   GitHub with **Include private repos** ticked.
2. The repository is private, so Colab needs a read-only token (one-time setup). On GitHub create a
   fine-grained personal access token with access to `Text2Deep` only and **Contents: Read-only**.
   In Colab, add it under the key icon (**Secrets**) as `GH_TOKEN` and turn on notebook access.
   The clone cell reads it from there, so the token never appears in the notebook.
3. Runtime → Change runtime type → **T4 GPU**.
4. Run the cells in order. They clone this branch, install the requirements, download the external
   data, run the tests, run the full grid, display the main results and copy `results/` and
   `checkpoints/` to your Google Drive.
5. Colab deletes its files when the session ends. Run the last cell to copy `results/` and `checkpoints/` to Drive. If a cell fails mid-grid, rerun the "run_all" cell: `--skip-existing` skips the runs that already finished.

Measured on an Apple M4 Pro laptop GPU: 55 min for the grid (51 runs), 48 min for cross-validation (55 runs). A T4 has not been timed; expect the same order.

### Option B: your own machine

```bash
# 1. Environment (Python 3.10+)
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# 2. External data (about 1 minute)
python -m text2deep.download

# 3. Check that everything works
python -m pytest -q                                # 24 unit tests, ~15 s
python -m text2deep.run_all --quick                # every model, 1 seed, 2 epochs (~25 min on CPU)

# 4. The real experiments
python -m text2deep.run_all                        # all 51 runs, then the report
python -m text2deep.run_all --cv                   # 55 cross-validation runs
python -m text2deep.challenge                      # challenge-set evaluation
python -m text2deep.report --cv-results results_cv # the final report with every section
```

The quick test writes to `results_quick/`, `checkpoints_quick/` and `artifacts_quick/`, so it never
mixes with real results. Its numbers only show that the pipeline works; do not report them.

On CPU the scratch models and baseline are fast (seconds to about a minute per run), but each
DistilBERT run takes many minutes. Use a GPU for the full grid if you can. `device: auto` uses a
CUDA GPU, then an Apple-silicon GPU (MPS), then the CPU. The committed results were produced on an
Apple M-series Mac with MPS.

### Useful variations

```bash
python -m text2deep.run_all --only tfidf_lr transformer_bitext distilbert_full --fractions 1.0
                                                                      # the minimum deliverable only (about 6 min)
python -m text2deep.run_all --only distilbert_full --seeds 0          # one model, one seed
python -m text2deep.run_all --only transformer_bitext tfidf_lr        # a subset of models
python -m text2deep.run_all --fractions 1.0                           # skip the data-fraction runs
python -m text2deep.run_all --skip-existing                           # resume an interrupted grid
python -m text2deep.report                                            # rebuild the report from results/runs
python -m text2deep.report --results results_quick                    # ... or from the quick test
```

To change a hyper-parameter, edit `configs/experiments.yaml` (for example a learning rate under
`runs:` or the model sizes under `models:`). Then rerun those models without `--skip-existing`
so the old results are overwritten.

### Troubleshooting

| Problem | Fix |
|---|---|
| `FileNotFoundError: Bitext not found` | Run `python -m text2deep.download` first. |
| `UnicodeEncodeError` when printing on Windows | Set `PYTHONIOENCODING=utf-8` (some texts contain emoji). |
| CUDA out of memory | Lower `batch_size` for that run in `configs/experiments.yaml`. |
| Hugging Face "symlinks" warning on Windows | Harmless. Set `HF_HUB_DISABLE_SYMLINKS_WARNING=1` to hide it. |
| A run crashed halfway through the grid | Rerun with `--skip-existing`. |
| Results changed after editing the dataset | Expected: the tokenizer and Bitext caches in `artifacts/` are keyed by a hash of the training texts and rebuild automatically. The report ignores runs made on another version of the dataset and prints a warning; rerun them. |

### The runs

`run_all` runs every row of Table 2 from the proposal:

| Run name | Proposal row | Starting point | Trained on | Data fractions |
|---|---|---|---|---|
| `tfidf_lr` | TF-IDF + logistic regression (baseline) | none | dealer data | 100% |
| `transformer_bitext` | **Model A** | random | Bitext, then dealer | 10/25/50/100% |
| `transformer_scratch` | Model A, no Bitext step (ablation) | random | dealer | 100% |
| `bilstm_bitext` | BiLSTM (ablation) | random | Bitext, then dealer | 100% |
| `distilbert_full` | **Model B** | pretrained | dealer (all layers) | 10/25/50/100% |
| `distilbert_frozen` | Model B, frozen layers (ablation) | pretrained | dealer (output layer only) | 100% |
| `transformer_bitext_bpe` | Model A with a subword (BPE) tokenizer (improvement) | random | Bitext, then dealer | 100% |
| `transformer_multi_bpe` | Model A + BPE, stage 1 on 4 public intent datasets (improvement) | random | Bitext + Banking77 + MASSIVE + HWU64, then dealer | 100% |
| `minilm_lr` | Frozen MiniLM sentence embeddings + logistic regression (extra baseline) | pretrained, never updated | dealer (head only) | 100% |
| `mpnet_lr` | Same with the larger MPNet encoder (110M) | pretrained, never updated | dealer (head only) | 100% |
| `bge_lr` | Same with the BGE-small encoder (33M) | pretrained, never updated | dealer (head only) | 100% |

The last five rows go beyond the proposal. They test the two bottlenecks the first results showed:
about 10% of Model A's test words were unknown to its word vocabulary, and every model learned the
training templates almost perfectly but generalised much less to new phrasing.

Each run is repeated with seeds 0, 1 and 2. The seed controls weight initialisation, batch order,
the Bitext validation split and the data-fraction subsample. The dealer train/val/test split is
fixed. In the data-fraction runs, a run on a share `f` of the data gets `max_epochs / f` epochs and
`patience / f` patience (`scale_epochs_with_fraction` in the config). Every fraction then gets about
the same number of optimiser steps, so the curve measures data and not a shorter training run. `--skip-existing` resumes an interrupted grid. A GPU is recommended for the full grid
(see `notebooks/run_on_colab.ipynb`). CPU works but DistilBERT runs take much longer.

### Outputs

Open **`results/report.html`** in a browser. It holds every table and figure below in one
self-contained file that you can share. The individual files are:

| Path | Content |
|---|---|
| `results/report.html` | everything below in one file (images embedded) |
| `results/main_table.md` | mean ± std over seeds: macro-F1 (new and seen templates), accuracy, STOP recall, hand-off rate, params, train time, CPU latency, size |
| `results/reliability.md` | out-of-scope detection (MSP and energy AUROC, FPR@95, share handed off) and calibration (ECE before/after temperature scaling) |
| `results/statistics.md`, `comparisons.md` | 95% template-bootstrap intervals, the STOP keyword rule, paired model comparisons |
| `results/cv_table.md`, `cv_comparisons.md` | 5-fold template cross-validation: per-fold and pooled macro-F1, paired comparisons |
| `results/challenge.md`, `challenge_comparisons.md` | every model on the 200-text challenge set, with 95% intervals and paired comparisons |
| `results/challenge_versions.md` | each model on the challenge set trained on dataset v1 vs v2 (does more phrasing variety help?) |
| `results/figures/generalization_gap.png`, `accuracy_vs_cost.png` | seen vs new phrasing; macro-F1 vs latency and size |
| `results/data_fraction.md`, `figures/data_fraction.png` | test macro-F1 vs % of training data for Models A and B |
| `results/figures/curves_<run>.png` | train/val loss and val macro-F1 per epoch (and Bitext stage-1 loss) |
| `results/figures/confusion_<run>.png` | test confusion matrix |
| `results/failures_<run>.csv` | misclassified test texts, most confident first (for error analysis) |
| `results/per_class_f1.csv` | per-intent F1 |
| `results/runs/<run>.json` | every metric, the full training history and the exact config of one run |
| `checkpoints/<run>/` | trained weights + tokenizer + `meta.json` (loadable with `predict.py`) |

Each results JSON records the run config, model config, seed, data-file MD5, device and torch version,
so every number in the report can be traced back to a run.

## What the results mean

Results at a glance (dataset v2; macro-F1; full tables in `results/report.html`):

| Model | New phrasing (test) | 5-fold CV | Challenge set | CPU latency |
|---|---|---|---|---|
| **MPNet (frozen) + LR** (recommended) | **0.824** | **0.862** | 0.910 | 11 ms |
| MiniLM (frozen) + LR | 0.726 | 0.786 | **0.940** | 2 ms |
| Model B: DistilBERT, fine-tuned | 0.620 | 0.777 | 0.840 | 10 ms |
| TF-IDF + LR (baseline) | 0.646 | 0.726 | 0.858 | 0.5 ms |
| Model A: Transformer from scratch | 0.585 | 0.635 | 0.765 | 0.8 ms |

* Every model scores 0.93 to 1.0 on phrasings it saw in training and much less on new ones, so the
  template split, CV and challenge set are the numbers that count.
* Pretraining decides: Model B beats Model A by 0.14 in CV, and a frozen sentence encoder with a
  logistic-regression head beats fine-tuned DistilBERT (MPNet +0.085, interval above zero).
* More phrasing variety (v1 to v2) raised challenge-set scores for 8 of 9 models; more texts from
  the same templates helped little after 50%.
* Use the strict STOP rule (whole text is the opt-out word): it adds no false opt-outs on the challenge
  set, while matching the words anywhere opts out 4 "cancel my appointment" texts.

Every metric (macro-F1 on new and seen templates, STOP recall, hand-off, out-of-scope AUROC and FPR@95, calibration error, bootstrap intervals, paired tests), how to read each table and figure, and the cautions when writing up results are in **[docs/EVALUATION.md](docs/EVALUATION.md)**.

## Using a trained model

```bash
python -m text2deep.predict --checkpoint checkpoints/mpnet_lr__frac1__seed0 \
    "still got the grey one?" "pls stop texting me" "cant make it at 3, tmrw instead?"
```

The routing follows Figure 1 of the proposal. STOP is always honoured, texts below the confidence
threshold go to a person, and every other intent triggers its action.

## Deploying for Merto

The models are small enough to self-host (under 1 ms to about 11 ms per text on one CPU thread). The production plan (opt-out rule first, calibrated hand-off, shadow mode on real texts, serving, monitoring, learning from hand-offs, privacy) is in **[docs/DEPLOYMENT.md](docs/DEPLOYMENT.md)**.

## Checkpoints

Scratch-model and baseline checkpoints are small (a few MB) and can be committed. DistilBERT
checkpoints are about 265 MB each, so `.gitignore` excludes them. The `*_lr` checkpoints keep only
the trained head in git (a few kB): their `encoder/` folder is an unchanged copy of the public
Hugging Face model, which `predict.py` downloads by name when the folder is missing (same
predictions).

To recreate the DistilBERT checkpoints with the same configs and seeds (about 15 to 20 min on a laptop
GPU), run the command below. It also rewrites those runs' results; `git checkout -- results` restores
the committed ones.

```bash
python -m text2deep.run_all --only distilbert_full distilbert_frozen
```

## Design decisions and changes from the proposal

Every choice that differs from the proposal or needs a reason (template-grouped split, training length, the tokenizers, the extra runs, pooling, the dataset) is in **[docs/DECISIONS.md](docs/DECISIONS.md)**.

## Attribution

* **Datasets:** Bitext Customer Support LLM Chatbot Training Dataset (Hugging Face
  `bitext/Bitext-customer-support-llm-chatbot-training-dataset`); CLINC150 / oos-eval, Larson et al. 2019
  (https://github.com/clinc/oos-eval).
* **Pretrained models:** `distilbert-base-uncased` (Sanh et al. 2019) and
  `sentence-transformers/all-MiniLM-L6-v2` and `sentence-transformers/all-mpnet-base-v2` (Apache-2.0;
  Reimers and Gurevych 2019) and `BAAI/bge-small-en-v1.5` (MIT; Xiao et al. 2023), via Hugging Face
  Transformers (Wolf et al. 2020).
* **Extra datasets:** Banking77 (Casanueva et al. 2020), MASSIVE (FitzGerald et al. 2022), HWU64
  (Liu et al. 2019), all CC BY 4.0.
* **Libraries:** PyTorch, Hugging Face Transformers and Datasets, scikit-learn, pandas, NumPy, Matplotlib.
* **Architecture reference:** Vaswani et al. 2017, "Attention Is All You Need". The Transformer code
  is our own implementation; no Transformer code was copied.
* **Dataset licenses:** Bitext CDLA-Sharing-1.0; CLINC150 CC BY 3.0.
* **Method references:** max-softmax OOS baseline (Hendrycks & Gimpel 2017), energy score (Liu et al.
  2020), temperature scaling and ECE (Guo et al. 2017), significance testing in NLP (Dror et al. 2018;
  Berg-Kirkpatrick et al. 2012), held-out-template splits (Finegan-Dollak et al. 2018; Arora et al. 2021).
* **AI tools:** Claude Code (Anthropic) helped write the code in this repository (data pipeline,
  models, training/evaluation scripts, statistics, tests and README), drafted the challenge set and
  helped review the evaluation design. The team reviewed and ran the code. The optional
  `--rewriter claude` mode uses Claude to rewrite dataset messages.
