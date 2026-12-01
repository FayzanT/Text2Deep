# Text2Deep

**ENSF 519 final project, Group 03:** Muneeb Ali, Rohan Kapila, Fayzan Toor, Youssef Saad

Text2Deep is an intent classifier for car-dealership customer texts, built for our client Merto.ai.
It takes one customer text (for example "still got the grey one?") and outputs a probability for
each of 10 intents. Merto uses the result to pick its next step: reply, book a time, honour a STOP,
or pass the text to a person when the model is unsure.

We compare two deep learning models against a TF-IDF baseline:

| | Model A | Model B |
|---|---|---|
| Architecture | Transformer encoder, **our own PyTorch code** (4 layers, 4 heads, d=256, 2.5M params) | DistilBERT `distilbert-base-uncased` (66M params) + new output layer |
| Starting point | Random weights | Pretrained (Hugging Face) |
| Training | Stage 1 on Bitext customer-support intents, then stage 2 on our dealer data | Fine-tuned on dealer data (lr 2e-5, up to 5 epochs) |

**Quick start:** see [How to run it](#how-to-run-it-step-by-step-guide) to set up and reproduce the
results, and [What the results mean](#what-the-results-mean) to read the report. All commands run
from the repository root; every path and setting is in `configs/experiments.yaml`.

## Repository layout

```
configs/experiments.yaml     every run in Table 2 of the proposal: hyper-parameters, seeds, data fractions
data/dealer_intents.csv      our dealer dataset (3,000 texts, 10 intents, frozen train/val/test split)
data/external/               Bitext + CLINC150 (downloaded by text2deep.download, not committed)
text2deep/
  intents.py                 the 10 intents and Merto's action for each
  preprocess.py              lower-casing + <NAME>/<PHONE>/<PRICE>/<VIN>/<EMAIL> masking
  tokenizer.py               word-level tokenizer for the scratch models
  data.py                    loading, grouped (leak-free) splits, data-fraction subsampling, batching
  models/transformer.py      Model A: multi-head attention, encoder blocks, positions (from scratch)
  models/bilstm.py           BiLSTM ablation
  models/distilbert.py       Model B wrapper (full fine-tune or frozen encoder)
  baseline.py                TF-IDF + logistic regression
  training.py                AdamW, warmup/decay schedule, early stopping on val macro-F1
  metrics.py                 macro-F1, accuracy, STOP recall, confusion matrix, OOS AUROC, latency, size
  experiment.py              runs one (model, seed, data fraction) and saves results + checkpoint
  run_all.py                 runs the whole grid, then the report
  report.py                  main table, data-fraction table, training curves, confusion matrices, failures
  predict.py                 classify texts with any checkpoint and show Merto's routing
  download.py                downloads Bitext and CLINC150
  datagen/                   builds data/dealer_intents.csv (templates + informal rewrites)
tests/test_pipeline.py       fast unit tests (no downloads)
notebooks/run_on_colab.ipynb runs everything on a Colab GPU
```

## Data

**1. Dealer dataset** (`data/dealer_intents.csv`, committed). 3,000 texts: 1,000 base messages
(100 per intent), each with 2 informal rewrites (typos, slang, short forms). Columns:

| column | meaning |
|---|---|
| `text` | the raw customer text |
| `intent` | one of the 10 intents in `text2deep/intents.py` |
| `source_id` | the base message the row came from (rewrites share it) |
| `variant` | `original`, `rule` (rule-based rewrite) or `llm` (Claude rewrite) |
| `split` | `train` / `val` / `test` (70/15/15) |

The split is grouped by `source_id` and stratified by intent, so every rewrite of a test message is
also in test (no paraphrase leakage). `data.check_no_leakage` enforces this, and it also rejects
identical normalised texts across splits. The split is stored in the CSV so everyone uses the same one.

To rebuild it (deterministic, seed 519):

```bash
python -m text2deep.datagen.build                     # offline rule-based rewrites (what is committed)
python -m text2deep.datagen.build --rewriter claude   # LLM rewrites as in the proposal (needs ANTHROPIC_API_KEY)
```

Any CSV with the same columns can replace it (for example a hand-checked version, or real Merto texts
as an extra test set). The pipeline validates the labels and computes a split if `split` is missing.

**2. External data** (downloaded, not committed):

```bash
python -m text2deep.download
```

* Bitext Customer Support: 26,872 texts, 27 intents, used for stage-1 training of the scratch models.
* CLINC150 out-of-scope test set: 1,000 texts that fit no intent, used for the out-of-scope AUROC.

**Preprocessing** (`text2deep/preprocess.py`, same for every model): lower-case, mask names, phone
numbers, prices, VINs and emails with tags, then cut or pad to 48 tokens.

## How to run it: step-by-step guide

### What a full run does

`python -m text2deep.run_all` trains and evaluates every model below, on every data fraction, with
3 seeds: 36 training runs in total. It then builds the report. Each run:

1. loads the dealer data and keeps the requested share of the training split;
2. for the scratch models, trains on Bitext first (cached, so it happens once per model and seed);
3. trains on the dealer training set, keeping the epoch with the best validation macro-F1;
4. evaluates once on the held-out test set and on the 1,000 CLINC150 out-of-scope texts;
5. times single-message predictions on CPU;
6. saves a results JSON, the test predictions and a checkpoint.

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

The full grid should take roughly 1–2 hours on a T4. This is an estimate: only the CPU quick test has been timed.

### Option B: your own machine

```bash
# 1. Environment (Python 3.10+)
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# 2. External data (about 1 minute)
python -m text2deep.download

# 3. Check that everything works
python -m pytest -q                                # 15 unit tests, ~15 s
python -m text2deep.run_all --quick                # every model, 1 seed, 2 epochs (~25 min on CPU)

# 4. The real experiments
python -m text2deep.run_all                        # all 36 runs, then the report
```

The quick test writes to `results_quick/`, `checkpoints_quick/` and `artifacts_quick/`, so it never
mixes with real results. Its numbers only show that the pipeline works; do not report them.

On CPU the scratch models and baseline are fast (seconds to about a minute per run), but each
DistilBERT run takes many minutes. Use a GPU for the full grid if you can.

### Useful variations

```bash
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
| Results changed after editing the dataset | Expected: the tokenizer and Bitext caches in `artifacts/` are keyed by a hash of the data file and rebuild automatically. |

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

Each run is repeated with seeds 0, 1 and 2. The seed controls weight initialisation, batch order,
the Bitext validation split and the data-fraction subsample. The dealer train/val/test split is
fixed. `--skip-existing` resumes an interrupted grid. A GPU is recommended for the full grid
(see `notebooks/run_on_colab.ipynb`). CPU works but DistilBERT runs take much longer.

### Outputs

Open **`results/report.html`** in a browser. It holds every table and figure below in one
self-contained file that you can share. The individual files are:

| Path | Content |
|---|---|
| `results/report.html` | everything below in one file (images embedded) |
| `results/main_table.md` | mean ± std over seeds: macro-F1, accuracy, STOP recall, OOS AUROC, hand-off rate, params, train time, CPU latency, size |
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

### The metrics

All metrics are computed on the **held-out test set** (450 texts, 45 per intent), which is never
used for training or for choosing epochs. The "± x" after a number is the standard deviation over the 3 seeds.

| Metric | What it measures | How to read it |
|---|---|---|
| **Macro-F1** (main metric) | F1 for each intent, averaged with every intent counted equally | 1.0 is perfect. A rare intent that is always wrong pulls it down, unlike accuracy. |
| **Accuracy** | share of test texts with the correct intent | Close to macro-F1 here because the classes are balanced. |
| **STOP recall** | share of real opt-outs ("pls stop texting me") classified as `stop_texting` | The most important number for Merto: a missed STOP breaks CASL/TCPA. Anything below 1.0 means some opt-outs would be ignored. |
| **OOS AUROC** | how well the model's confidence separates dealer texts from 1,000 unrelated CLINC150 texts | 0.5 = no better than chance, 1.0 = perfect. High means low confidence is a reliable "this isn't a dealer request" signal. |
| **Hand-off rate** | share of test texts with top confidence below 0.7 | Texts Merto would pass to a person. Lower means less human work, but only if those confident predictions are right. |
| **Params / Trainable** | model size / the part that is updated in training | The frozen DistilBERT has 66M parameters but trains only 7,690. |
| **Train time** | seconds to train on the dealer data (Bitext stage shown separately) | Depends on the hardware; compare models on the same machine. |
| **CPU latency** | median ms to classify one text on CPU, including preprocessing | What a real-time reply would wait for. |
| **Size (MB)** | checkpoint size on disk | What Merto would have to deploy. |

### Reading each part of the report

**Main table.** This is the core comparison. Questions to answer:

* *Do the deep models beat the baseline?* Compare `transformer_bitext` (Model A) and
  `distilbert_full` (Model B) with `tfidf_lr`. If the ± ranges overlap, the difference is within
  seed noise and should not be claimed.
* *Does Bitext pre-training help Model A?* Compare `transformer_bitext` with `transformer_scratch`.
* *Does attention beat recurrence at the same size?* Compare `transformer_bitext` with `bilstm_bitext`
  (both about 2.5M parameters, same pre-training).
* *Does DistilBERT need full fine-tuning?* Compare `distilbert_full` with `distilbert_frozen`.
* *Is the gain worth the cost?* Set the accuracy gains against params, latency and size. Model B is
  about 26 times larger than Model A.

**Data needed** (`data_fraction.png`). Test macro-F1 when Models A and B are trained on 10%, 25%,
50% and 100% of the dealer training data. A curve that is still rising at 100% means more labelled
data would help. If one model's curve is higher at 10%, that model is the better choice when
labelled data is scarce.

**Per-intent F1.** Shows which intents are hard. Low scores usually come in pairs of similar
intents, and the confusion matrix shows which pairs.

**Training curves** (`curves_<run>.png`). Left: train and validation loss per epoch. Middle: train
accuracy and validation macro-F1, with a dashed line at the epoch that was kept. Right (scratch
models): loss during Bitext pre-training.

* Validation loss rising while training loss keeps falling means **overfitting**. Early stopping
  keeps the best epoch, but strong overfitting suggests more dropout or weight decay.
* Both losses still falling at the last epoch means **underfitting**: allow more epochs.
* Train and validation curves close together mean the model generalises to new messages of the same kind.

**Confusion matrices** (`confusion_<run>.png`). Rows are the true intent, columns the predicted one.
The diagonal holds the correct predictions. Large off-diagonal cells show which intents get mixed up,
for example `car_features` predicted as `availability` ("is there still warranty on it?"). Check the
`stop_texting` row and column closely: a STOP predicted as anything else is the costly error.

**Failure cases** (`failures_<run>.csv`, and the top 10 in the HTML report). Wrong test predictions,
most confident first. Confident mistakes are the most useful to read. They are usually one of three things:

1. a wrong or ambiguous label in the dataset (fix the label);
2. two intents that genuinely overlap (consider merging them or adding clearer examples);
3. a real model weakness, such as a typo or slang word it has never seen.

Since all rewrites of one message are in the same split, one hard message often shows up as 2 or 3
errors in a row.

### Cautions when writing up the results

* **The test data is synthetic.** Template messages are more regular than real customer texts, so
  every score is probably optimistic. The strong TF-IDF baseline is a sign of this: when keywords
  alone nearly solve the task, deep models have little room to show their strengths. The proposal
  plans for this: real Merto texts, if they can be shared, would be the honest test.
* **Report the spread over seeds, not just the mean.** With 450 test texts, one text is 0.2
  percentage points of accuracy, so small gaps between models can come down to the seed.
* **Out-of-scope texts come from another domain.** CLINC150 covers banking, travel and similar
  topics. Unrelated messages a real dealership receives may be harder to tell apart.
* **The 0.7 hand-off threshold is a choice.** Raising it sends more texts to a person and makes the
  automated replies more accurate. `accuracy_when_confident` in each results JSON shows this trade-off.

## Using a trained model

```bash
python -m text2deep.predict --checkpoint checkpoints/distilbert_full__frac1__seed0 \
    "still got the grey one?" "pls stop texting me" "cant make it at 3, tmrw instead?"
```

The routing follows Figure 1 of the proposal. STOP is always honoured, texts below the confidence
threshold go to a person, and every other intent triggers its action.

## Checkpoints

Scratch-model and baseline checkpoints are small (a few MB) and can be committed. DistilBERT
checkpoints are about 265 MB each, so `.gitignore` excludes them. Upload `checkpoints/distilbert_*`
to a shared drive and put the link here before submission: `<add link>`.

## Design decisions and changes from the proposal

* **Model A details.** Pre-LayerNorm blocks (more stable from random weights than post-LN),
  sinusoidal positions as in Vaswani et al., GELU feed-forward (d_ff = 512), masked mean pooling,
  and our own multi-head attention. The vocabulary (words seen at least twice in dealer train +
  Bitext, capped at 4,000) has 1,680 words, so Model A has 2.54M parameters. That is a little under
  the proposal's ~3M because Bitext's wording is repetitive. The BiLSTM (hidden size 224) is sized to match.
* **Bitext stage 1** is supervised training on Bitext's 27 intents. The output layer is then replaced
  with a new 10-intent layer and the whole network is trained on dealer data.
* **Shared vocabulary.** All scratch runs, including the no-Bitext ablation, use the same vocabulary
  (dealer train + Bitext text). The ablation therefore measures pre-training, not a vocabulary change.
* **Pooling for DistilBERT.** We use mean pooling instead of `[CLS]`. DistilBERT drops BERT's
  next-sentence objective, so its `[CLS]` vector is not trained as a summary. This matters most when
  the encoder is frozen.
* **Baseline** uses word 1–2-gram and character 2–5-gram TF-IDF. Character n-grams make it tolerant
  of typos, which makes it a strong baseline.
* **Early stopping** selects the epoch with the best validation macro-F1. Test data is used only
  for the final evaluation.
* **Dataset.** The committed dataset was generated with templates and rule-based rewrites so it can
  be reproduced offline. The proposal's LLM rewrite step is available with `--rewriter claude`. As the
  proposal says, a team member should check every label before the final results.
  `data/dealer_intents.csv` can be replaced without code changes.

## Attribution

* **Datasets:** Bitext Customer Support LLM Chatbot Training Dataset (Hugging Face
  `bitext/Bitext-customer-support-llm-chatbot-training-dataset`); CLINC150 / oos-eval, Larson et al. 2019
  (https://github.com/clinc/oos-eval).
* **Pretrained model:** `distilbert-base-uncased` (Sanh et al. 2019) via Hugging Face Transformers (Wolf et al. 2020).
* **Libraries:** PyTorch, Hugging Face Transformers and Datasets, scikit-learn, pandas, NumPy, Matplotlib.
* **Architecture reference:** Vaswani et al. 2017, "Attention Is All You Need". The Transformer code
  is our own implementation; no Transformer code was copied.
* **AI tools:** Claude Code (Anthropic) helped write the code scaffolding in this repository (data
  pipeline, models, training/evaluation scripts, tests and README). The team reviewed and ran the code.
  The optional `--rewriter claude` mode uses Claude to rewrite dataset messages.
