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

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q          # 15 unit tests, about 15 s on CPU
```

All commands run from the repository root. Paths are relative and set in `configs/experiments.yaml`.
On Windows, set `PYTHONIOENCODING=utf-8` if the console fails to print emoji in the texts.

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

## Reproducing the results

```bash
python -m text2deep.run_all --quick                 # smoke test of every model (~10 min on CPU)
python -m text2deep.run_all                         # the full grid below, 3 seeds each
python -m text2deep.run_all --only distilbert_full --seeds 0    # one run
python -m text2deep.report                          # rebuild tables and figures from results/runs
```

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

| Path | Content |
|---|---|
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

### Metrics

* **Macro-F1** (main metric): every intent counts equally.
* **Accuracy.**
* **STOP recall**: share of opt-out texts classified as `stop_texting`. A miss is a CASL/TCPA risk.
* **Hand-off rate**: share of test texts with confidence below 0.7. Merto sends these to a person.
* **OOS AUROC**: how well the maximum softmax probability separates dealer texts from CLINC150
  out-of-scope texts (0.5 = no separation).
* **CPU latency**: median time to classify one text, including preprocessing, batch size 1.
* **Size**: parameter count and checkpoint size on disk.

### Using a trained model

```bash
python -m text2deep.predict --checkpoint checkpoints/distilbert_full__frac1__seed0 \
    "still got the grey one?" "pls stop texting me" "cant make it at 3, tmrw instead?"
```

The routing follows Figure 1 of the proposal. STOP is always honoured, texts below the confidence
threshold go to a person, and every other intent triggers its action.

### Checkpoints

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
