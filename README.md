# Text2Deep — Dealership SMS intent classification

ENSF 519 | Group 03 | Merto.ai

## 1. What is included

This is the source-only version of Text2Deep. It includes the custom synthetic dealership dataset, its reproducible construction code, model training and evaluation scripts, and inference tools. No previously trained checkpoints or old experimental results are included. You generate your own by running the commands below.

### Dataset

`data/dealer.csv` is the project's custom synthetic corpus, not a downloaded dealership dataset. It contains 3,000 messages across the ten proposed intent labels (300 each): availability, price, book appointment, reschedule or cancel, trade-in, financing, car features, talk to a person, stop texting, and other.

The source files `data/families.txt` and `data/rewrite_patterns.txt` contain the English example phrasings and scenario-specific templates. `prepare.py` uses four fixed slot values per family to create additional originals and their alternative wordings. There are 200 scenario families, 1,000 originals, and two rewrites per original. Each family stays in one split. The CSV has these columns:

| Column      | Meaning                                 |
| ----------- | --------------------------------------- |
| text        | Customer message                        |
| intent      | Target label                            |
| source_id   | Scenario family identifier              |
| original_id | Original example identifier             |
| split       | train, val, or test                     |
| wording     | 0 = original, 1–2 = alternative wording |

| Split      | Families | Messages |
| ---------- | -------: | -------: |
| Training   |      140 |    2,100 |
| Validation |       30 |      450 |
| Test       |       30 |      450 |

The data is AI-assisted and template-expanded; no real customer messages or personal identities are included. It is not 3,000 independent human-written conversations. Human label review is a separate step: record actual reviewer decisions before claiming it has been completed. Bitext and CLINC150 are external public datasets used only for the specific experiments described below, not for construction of the dealership CSV.

## 2. Install locally

Use Python 3.12 (64-bit recommended). Download it from https://www.python.org/downloads/ if necessary. Extract the ZIP, open a terminal in the `Text2Deep` directory, and create a virtual environment.

**macOS / Linux**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

**Windows (PowerShell)**

```powershell

py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If activation is blocked on Windows, you can run commands with `.\.venv\Scripts\python.exe` instead of `python` without changing execution policy. If your terminal is already in Text2Deep, omit `cd Text2Deep`.

The default is CUDA when PyTorch detects a compatible NVIDIA GPU, otherwise CPU. Mac laptops use CPU in this version (including Apple Silicon). CUDA users may need the appropriate PyTorch wheel: https://pytorch.org/get-started/locally/. Use `python -c "import torch; print(torch.__version__, torch.cuda.is_available())"` to check the installation. The dependency downloads require internet.

## 3. Run a quick local experiment first

All commands below are executed from the extracted Text2Deep directory with the virtual environment active.

```bash
python prepare.py
python train.py baseline
python predict.py runs/baseline_s42_f1 "is the grey camry still available?"
python summarize.py
```

This reconstructs the CSV, trains TF-IDF + logistic regression, evaluates the held-out test data, and generates a confusion matrix. It does not need external training datasets or model downloads once the dependencies are installed.

To test the neural network pipeline in one epoch using a small subset (not a final experimental result):

```bash
python train.py scratch --epochs 1 --fraction 0.1 --output smoke_runs
python predict.py smoke_runs/scratch_s42_f0.1 "please stop texting me"
```

For the full-data baseline and scratch Transformer without external downloads:

```bash
python run_project.py --suite local --output local_runs
```

## 4. Download external datasets and train individual models

```bash
python prepare.py --external
```

This regenerates the custom CSV and downloads the Bitext customer-support corpus and CLINC150 evaluation data into `data/`. Both downloads are checked against fixed SHA-256 hashes for reproducibility. If a download fails or its hash differs, do not substitute arbitrary data; check the source and retry. The first DistilBERT run also downloads the pinned pretrained model from Hugging Face.

```bash
python train.py baseline --seed 42
python train.py scratch --seed 42
python train.py bitext --seed 42
python train.py bilstm --seed 42
python train.py distilbert --seed 42
python train.py frozen --seed 42
python summarize.py
```

| CLI model  | Description                                                                              |
| ---------- | ---------------------------------------------------------------------------------------- |
| baseline   | TF-IDF (unigrams/bigrams) and logistic regression                                        |
| scratch    | Randomly initialized four-layer, four-head Transformer                                   |
| bitext     | Same Transformer, pretrained for one epoch on Bitext, then trained on dealership intents |
| bilstm     | Three-layer bidirectional LSTM, pretrained on Bitext then trained on dealership intents  |
| distilbert | Full fine-tuning of pretrained DistilBERT                                                |
| frozen     | DistilBERT with frozen encoder and trainable classification layers                       |

The custom neural models use 224-dimensional embeddings, AdamW, masked mean pooling, dropout, gradient clipping, and early stopping based on validation macro-F1. Neural inputs are truncated to 48 tokens and padded to the longest sequence in each batch. Structured phone numbers, VINs and dollar-prefixed prices are masked; the synthetic dataset has no actual names, and arbitrary names or spelled-out prices are not automatically detected. DistilBERT defaults to 3 epochs, with a 2e-5 learning rate for full fine-tuning; the custom models default to up to 12 dealership epochs. Parameter counts vary with vocabulary size and are reported rather than assumed to be exactly 3M/66M.

For CPU-only machines you can reduce resource use with `--batch 16 --threads 2 --device cpu`. Example: `python train.py distilbert --batch 16 --threads 2 --device cpu`. Do not compare timing across different hardware or batch/thread settings without noting those differences.

## 5. Reproduce the experiment matrix

**Core comparison (four models, one seed):**

```bash
python run_project.py --suite core --output core_runs
```

**Full proposal (36 runs, seeds 42, 43, 44):**

```bash
python run_project.py --suite proposal --output proposal_runs
```

The full suite includes all six models at 100% of training data, and the Bitext Transformer and full DistilBERT additionally at 10%, 25%, and 50%, for each seed. Validation and test groups are fixed. The fraction subsets are nested and approximately class-balanced at the family level. All scripts use seed 519 for the fixed corpus split. The runner automatically resumes completed configurations with matching dataset hashes and checkpoints. Use a new output directory when changing training settings or comparing timings, or pass `--force` to retrain. Full-suite CPU training can be slow, especially DistilBERT; use a GPU for the full experiment when possible. Expect several GB of disk usage for downloaded models and the checkpoints. No runtime estimate is guaranteed.

The runner generates `core_runs_results/` or `proposal_runs_results/` automatically. To regenerate the summaries manually:

```bash
python summarize.py --runs proposal_runs --output proposal_results
```

## 6. Results and inference

Each completed run contains a configuration JSON, metrics JSON, test predictions CSV, model checkpoint, and (for neural models) training history plus vocabulary/tokenizer. `summarize.py` exports `all_runs.csv`, `seed_summary.csv`, confusion matrix CSV/PNG, misclassified test examples, and neural training/validation loss curves.

Metrics include test macro-F1, accuracy, stop-texting recall, model size, parameter counts, median single-message latency, training time, and CLINC out-of-scope AUROC when CLINC is present. OOS uncertainty is 1 minus maximum predicted probability. Results from an offline run without CLINC will not contain AUROC; use a fresh output folder for the full experiment after downloading it. Synthetic-to-synthetic evaluation does not establish real-world accuracy.

```bash
python predict.py proposal_runs/distilbert_s42_f1 "can we move my test drive to friday?"
python calibrate_referral.py proposal_runs/distilbert_s42_f1
python predict.py proposal_runs/distilbert_s42_f1 "what is the weather like in paris?"
```

Calibration requires CLINC and uses validation data to choose an uncertainty threshold, then reports its performance on the test data. Inference uses CPU and loads the saved checkpoint without accessing the original pretrained model online. This is an experimental classifier, not a production opt-out compliance system.

## 7. File guide

```
Text2Deep/
  README.md
  requirements.txt
  prepare.py                 # Custom dataset generation + public data downloads
  train.py                   # Model definitions, training and held-out evaluation
  run_project.py             # Local, core and full experiment suites
  summarize.py               # Aggregate results and plots
  predict.py                 # Inference with a trained checkpoint
  calibrate_referral.py      # Validation-based confidence threshold
  download_distilbert.py     # Optional offline pretrained model download
  data/
    dealer.csv               # Complete custom dataset (3,000 rows)
    families.txt             # Original scenario phrasings
    rewrite_patterns.txt     # Additional scenario wording patterns
```

For offline GPU nodes, download external data and original pretrained weights on an internet-connected machine first:

```bash
python prepare.py --external
python download_distilbert.py pretrained/distilbert
python run_project.py --suite core --pretrained pretrained/distilbert --output core_runs
```

## 8. Sources and reproducibility

- Original project proposal: Text2Deep, Group 03, ENSF 519.
- AI assistance (ChatGPT/Codex) was used in the supplied project to construct synthetic phrasings, implement code and assist with evaluation. This package retains the project-specific corpus and implementation rather than inventing human authorship or review. Document actual team review, experiments and contributions as applicable.
- Transformer: Vaswani et al. (2017), https://arxiv.org/abs/1706.03762
- DistilBERT: Sanh et al. (2019), https://arxiv.org/abs/1910.01108; pinned model: https://huggingface.co/distilbert/distilbert-base-uncased
- Bitext: https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset
- CLINC150: Larson et al. (2019), https://github.com/clinc/oos-eval
- Libraries: PyTorch, Hugging Face Transformers, scikit-learn, pandas, NumPy and Matplotlib.

Package validation: dataset regeneration matched the supplied CSV byte-for-byte in Linux; baseline training, one-epoch scratch training, checkpoint inference and plot generation were smoke-tested on CPU. The full experiment matrix and external downloads were not rerun during packaging. Numerical outputs may vary across environments.
