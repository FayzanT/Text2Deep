# Evaluation: what every number means

The metrics, the statistics, how to read each part of `results/report.html`, and the cautions for writing up results. Part of the Text2Deep documentation; start with the [README](../README.md).

## The metrics

All metrics are computed on the **held-out test set** (435 texts, 39 to 51 per intent, from
templates never used in training), which is never used for training or for choosing epochs. The "± x" after a number is the standard deviation over the 3 seeds.

| Metric | What it measures | How to read it |
|---|---|---|
| **Macro-F1** (main metric) | F1 for each intent, averaged with every intent counted equally, on test texts whose phrasing templates are not in training | 1.0 is perfect. A rare intent that is always wrong pulls it down, unlike accuracy. |
| **Macro-F1 seen templates** | the same on `test_seen`: training templates with new slot values | Much higher than macro-F1 means the model memorised phrasings rather than learning the intent. |
| **Accuracy** | share of test texts with the correct intent | Close to macro-F1 here because the classes are balanced. |
| **STOP recall** | share of real opt-outs ("pls stop texting me") classified as `stop_texting` | The most important number for Merto: a missed STOP breaks CASL/TCPA. Anything below 1.0 means some opt-outs would be ignored. |
| **OOS AUROC** (MSP, energy) | how well a confidence score separates dealer texts from 1,000 unrelated CLINC150 texts. MSP = top softmax probability (Hendrycks & Gimpel 2017); energy = log-sum-exp of the logits (Liu et al. 2020) | 0.5 = no better than chance, 1.0 = perfect. High means low confidence is a reliable "this isn't a dealer request" signal. |
| **FPR@95** | share of out-of-scope texts still accepted when 95% of dealer texts are accepted | Lower is better. The standard companion to AUROC (Podolskiy et al. 2021). |
| **OOS handed off at 0.7** | share of out-of-scope texts below the hand-off threshold | The ones a person would see instead of a wrong automatic reply. |
| **Hand-off rate** | share of test texts with top confidence below 0.7 (a predicted STOP is always honoured, never handed off) | Texts Merto would pass to a person. Lower means less human work, but only if those confident predictions are right. |
| **ECE** (before / after temperature) | average gap between confidence and accuracy (15 bins). The temperature is fitted on validation (Guo et al. 2017) | The 0.7 threshold only means "70% sure" if ECE is small. Temperature scaling never changes the predicted intent. |
| **95% CI (templates)** | bootstrap interval that resamples whole test templates | Wider than the seed spread, because it includes which templates happened to be in test. |
| **p (not better)** | paired bootstrap: share of resamples in which model A did not beat model B | Below 0.05 = a real difference on this test data (Dror et al. 2018). |
| **Params / Trainable** | model size / the part that is updated in training | The frozen DistilBERT has 66M parameters but trains only 7,690. |
| **Train time** | seconds to train on the dealer data (Bitext stage shown separately) | Depends on the hardware; compare models on the same machine. |
| **CPU latency** | median ms to classify one text on one CPU thread, including preprocessing | What a real-time reply would wait for. The scratch models and DistilBERT always pad to 48 tokens; the sentence encoders pad only to the text's length, which favours them slightly. |
| **Size (MB)** | checkpoint size on disk | What Merto would have to deploy. |

## Reading each part of the report

**Main table.** This is the core comparison. Questions to answer:

* *Do the deep models beat the baseline?* Compare `transformer_bitext` (Model A) and
  `distilbert_full` (Model B) with `tfidf_lr`. If the ± ranges overlap, the difference is within
  seed noise and should not be claimed.
* *Does Bitext pre-training help Model A?* Compare `transformer_bitext` with `transformer_scratch`.
* *Does attention beat recurrence at the same size?* Compare `transformer_bitext` with `bilstm_bitext`
  (both about 2.6M parameters, same pre-training).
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
for example `financing` predicted as `car_features` ("hi zero down possible on the pilot? thanks"). Check the
`stop_texting` row and column closely: a STOP predicted as anything else is the costly error.

**Failure cases** (`failures_<run>.csv`, and the top 10 in the HTML report). Wrong test predictions,
most confident first. Confident mistakes are the most useful to read. They are usually one of three things:

1. a wrong or ambiguous label in the dataset (fix the label);
2. two intents that genuinely overlap (consider merging them or adding clearer examples);
3. a real model weakness, such as a typo or slang word it has never seen.

Since all rewrites of one message are in the same split, one hard message often shows up as 2 or 3
errors in a row.

## Cautions when writing up the results

* **The test data is synthetic.** Template messages are more regular than real customer texts, so
  every score is probably optimistic, even with unseen templates in test. The proposal plans for
  this: real Merto texts, if they can be shared, would be the honest test.
* **The test set has only 4 to 6 templates per intent.** Which templates land in test changes the
  scores. The split seed is fixed, so all models are compared on the same templates, but the
  absolute numbers carry this extra uncertainty that the seed spread does not show. The template
  bootstrap intervals and the 5-fold cross-validation (every template tested once) address this.
* **Report the spread over seeds, not just the mean.** With 435 test texts, one text is 0.2
  percentage points of accuracy, so small gaps between models can come down to the seed.
* **Out-of-scope texts come from another domain.** CLINC150 covers banking, travel and similar
  topics. Unrelated messages a real dealership receives may be harder to tell apart.
* **The 0.7 hand-off threshold is a choice.** Raising it sends more texts to a person and makes the
  automated replies more accurate. `accuracy_when_confident` in each results JSON shows this trade-off.
