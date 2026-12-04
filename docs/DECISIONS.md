# Design decisions and changes from the proposal

Every design choice and every change from the proposal, with the reason for it. Part of the Text2Deep documentation; start with the [README](../README.md).

## 0. Scope: minimum deliverable and stretch goals (TA feedback)

The TA's feedback on the proposal: "The main risk is scope: define a minimum deliverable (dataset,
scratch Transformer, DistilBERT, TF-IDF baseline) and treat the remaining experiments as stretch
goals." We adopted exactly that minimum and built everything else as optional tiers on top of it.

| Tier | Runs and work | Depends on |
|---|---|---|
| **Minimum deliverable** | `data/dealer_intents.csv`; `tfidf_lr`, `transformer_bitext` (Model A), `distilbert_full` (Model B) at 100% data | nothing else |
| Stretch 1: the proposal's experiments | 3 seeds, 10/25/50/100% data, `transformer_scratch`, `bilstm_bitext`, `distilbert_frozen`, all client metrics | the minimum |
| Stretch 2: trustworthy evaluation | template split, `test_seen`, 5-fold template CV, challenge set, bootstrap tests, calibration, energy score | the minimum |
| Stretch 3: improvements | `transformer_bitext_bpe`, `transformer_multi_bpe`, `minilm_lr`, `bge_lr`, `mpnet_lr`, v2 templates, STOP keyword rule | the minimum |

Every run is a separate entry in `configs/experiments.yaml`, so dropping a stretch goal means
deleting its entry. The minimum alone runs with
`python -m text2deep.run_all --only tfidf_lr transformer_bitext distilbert_full --fractions 1.0`.
The evaluation tier moved ahead of new models once the first results showed template leakage
(TF-IDF 0.975 on the proposal's split), because without it the Model A vs Model B comparison meant
little. The report's Response to Feedback gives the same account with evidence.

## 1. The proposal, item by item

| Proposal | What we did | Status |
|---|---|---|
| 3,000 dealer texts, 10 intents, about 300 each | 3,000 texts, exactly 300 per intent | done |
| An LLM rewrites each example 2 to 3 times | 2 rule-based rewrites each; the LLM rewriter is implemented (`--rewriter claude`) but needs an API key and was not run | changed (see 3) |
| A different team member checks every label | not done yet; labels follow from the 335 templates, so checking those checks every label | **open, for the team** |
| CSV with text, intent and source example | done, plus `template_id` and `variant` | done |
| All rewrites of one example in the same split | done, and whole templates stay in one split | done, stricter |
| Real Merto texts as an extra test set, if shared | none were shared; a 200-text challenge set written independently stands in | substitute |
| Bitext to pre-train Model A; CLINC150 for out-of-scope texts | done | done |
| Lower-case, mask names / phones / prices / VINs, tokenise, cut or pad to 48, split 70/15/15 | done (emails masked too); 70/15/15 of templates | done |
| Model A: own PyTorch Transformer, 4 layers, 4 heads, about 3M parameters, mean pooling, softmax | done (2.6M with the word vocabulary, 3.0M with BPE) | done |
| Model A: Bitext, then dealer data; AdamW, dropout, early stopping | done | done |
| Model A without Bitext; a BiLSTM of the same size | done | done |
| Model B: DistilBERT (66M) with a new 10-intent layer, full fine-tune 3 to 5 epochs at 2e-5, and a frozen version | done; up to 10 epochs with early stopping (see 2, Training length) | done, changed |
| 10/25/50/100% of the data for Models A and B | done, with the same number of optimiser steps at every fraction | done, fairer |
| 3 seeds per run | done | done |
| Macro-F1, accuracy, opt-out recall, confusion matrix, low-confidence hand-off, CLINC AUROC, latency, size; TF-IDF baseline | all done | done |
| About 10 to 15 GPU-hours | 55 min for the grid (51 runs) and 48 min for cross-validation (55 runs) on an Apple M4 Pro laptop GPU | cheaper |

## 2. Design choices

* **Model A details.** Pre-LayerNorm blocks (more stable from random weights than post-LN),
  sinusoidal positions as in Vaswani et al., GELU feed-forward (d_ff = 512), masked mean pooling,
  and our own multi-head attention. The vocabulary (words seen at least twice in dealer train +
  Bitext, capped at 4,000) has 1,791 words, so Model A has 2.57M parameters. That is a little under
  the proposal's ~3M because Bitext's wording is repetitive. The BiLSTM (hidden size 224) is sized to match.
* **Bitext stage 1** is supervised training on Bitext's 27 intents. The output layer is then replaced
  with a new 10-intent layer and the whole network is trained on dealer data.
* **Shared vocabulary.** All scratch runs on the same training data, including the no-Bitext ablation,
  use the same vocabulary (dealer training texts + Bitext text). The ablation therefore measures
  pre-training, not a vocabulary change. A data-fraction run builds its vocabulary from the share of
  the data it actually trains on.
* **Pooling for DistilBERT.** We use mean pooling instead of `[CLS]`. DistilBERT drops BERT's
  next-sentence objective, so its `[CLS]` vector is not trained as a summary. This matters most when
  the encoder is frozen.
* **Baseline** uses word 1–2-gram and character 2–5-gram TF-IDF. Character n-grams make it tolerant
  of typos, which makes it a strong baseline.
* **Early stopping** selects the epoch with the best validation macro-F1. Test data is used only
  for the final evaluation. Validation uses held-out templates too, so the kept epoch is the one
  that handles new phrasing best.
* **Template-grouped split.** Val and test hold out whole phrasing templates (see [DATA.md](DATA.md)). The proposal
  split 70/15/15 by base message; that let test reuse training templates.
* **Training length.** The proposal planned 3 to 5 epochs for DistilBERT. In the first grid the best
  epoch was the last one in 10 of the 12 runs, so the cap is now 10 epochs with early
  stopping (patience 3). The frozen ablation peaked at epochs 25 to 27 of 30, so its cap is now 80.
  Data-fraction runs scale epochs with the fraction (see the README, The runs).

## 3. Beyond the proposal

* **Rule-based rewrites instead of LLM rewrites.** The committed dataset uses the offline rule-based
  rewriter so anyone can rebuild it without an API key or cost. The proposal's LLM rewrite step is
  implemented (`python -m text2deep.datagen.build --rewriter claude`) and needs `ANTHROPIC_API_KEY`.
  `data/dealer_intents.csv` can be replaced without code changes.
* **More templates (v2).** The first results showed every model learning the training templates
  almost perfectly (macro-F1 near 1.0 on `test_seen`) but generalising much less to new phrasing, so
  we added 132 templates (204 to 336) and kept 3,000 texts. The challenge set, which is the same for
  both versions, measures what that bought; see [DATA.md](DATA.md), Versions.
* **Uncertainty and statistics.** 95% intervals from a bootstrap over test templates, paired
  bootstrap tests between models, and 5-fold template cross-validation (Dror et al. 2018;
  Berg-Kirkpatrick et al. 2012). Three seeds alone hide which templates happened to be in test.
* **Client-side checks.** Out-of-scope detection with the energy score and FPR@95 next to max-softmax,
  calibration (ECE before and after temperature scaling on validation), the hand-off rate, and an
  opt-out keyword rule in front of the model, because the 0.7 hand-off and STOP handling are what
  Merto acts on.
* **Subword tokenizer (added).** A BPE vocabulary learned from scratch on the same texts (3,582 pieces)
  almost removes unknown tokens (0.2% of test tokens, against 10.5% with the word vocabulary; 0% and
  13.2% on the challenge set) and brings Model A to 3.03M parameters, the proposal's target. It is a separate run, so the proposal's
  word-level Model A stays in the comparison.
* **More varied stage-1 data (added).** `transformer_multi_bpe` pre-trains on four public intent
  datasets instead of Bitext alone. Each dataset's intents keep their own classes (`banking77:card_arrival`).
* **Embedding baselines (added).** Frozen sentence embeddings with a linear head are a strong few-shot
  intent classifier (Casanueva et al. 2020) and the idea behind SetFit and semantic routers. They
  separate "pretrained knowledge of English" from "fine-tuning a big model". Three encoders of
  different size: MiniLM (23M), BGE-small (33M) and MPNet (110M), each with its documented pooling.
* **Strict STOP rule recommended.** Two rules are evaluated: the whole text is an opt-out word
  (strict), or an opt-out word appears anywhere (broad). The broad rule opted out every challenge text
  that cancels a visit ("cancel my appointment"); the strict rule caused no false opt-outs. Carriers
  apply the keywords to whole messages, so the strict rule is the one to deploy.
* **Cross-validation folds fixed.** The first CV run dealt templates into folds with the same random
  generator that draws the `test_seen` holdout. That holdout differs per fold, so from the second
  intent on the folds overlapped (2,331 of 3,000 texts tested, some twice). `assign_cv_split` now has
  its own generator, the test checks that every text is tested exactly once with templates of unequal
  size, and CV was rerun. Each fold had been a valid leak-free split; only the pooling was wrong.
