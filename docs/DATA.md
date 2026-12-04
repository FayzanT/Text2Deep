# Data card

Where every dataset comes from, how the dealer dataset is generated and split, and its known limits.
Part of the Text2Deep documentation; start with the [README](../README.md).

## At a glance

| Dataset | Made by | Size | Used for | Trains a model? |
|---|---|---|---|---|
| Dealer texts (`data/dealer_intents.csv`) | us, synthetic | 3,000 texts, 10 intents x 300 | train / validation / test / test_seen | yes |
| Challenge set (`data/challenge_set.csv`) | us, written independently | 200 texts, 10 x 20 | realistic final test | never |
| Bitext customer support | Hugging Face, synthetic | 26,872 texts, 27 intents | stage 1 of the scratch models | stage 1 only |
| Banking77, MASSIVE en-US, HWU64 | Hugging Face, written by people | 30,471 texts, 201 intents | stage 1 of `transformer_multi_bpe` only | stage 1 only |
| CLINC150 out-of-scope test | GitHub | 1,000 texts | out-of-scope detection | never |

We found no public dataset of car-dealership texts with intent labels (on Hugging Face, GitHub or in
the literature), so the dealer data is our own.

## 1. Dealer dataset

`data/dealer_intents.csv`, committed. 3,000 texts: 1,000 base messages (100 per intent) filled in from
335 distinct phrasing templates (30 to 42 per intent), each with 2 informal rewrites (short forms such
as *u, tmrw, pls*, keyboard typos, fillers, emoji, capitals). Mean length 10.6 words.

### How it is generated (`text2deep/datagen/`)

1. **Templates** (`templates.py`): short customer texts with slots, e.g. `is the {color} {year} {car}
   still available?`. They include cases near intent boundaries on purpose ("stop with the bot replies
   and get me a person" is `talk_to_person`, "cancel texts" is `stop_texting`).
2. **Slot filling**: cars, colours, years, trims, days, times, features, mileage, prices, payments,
   names, phone numbers, VINs, stock numbers, banks. A second slot of the same kind
   ("from {day} to {day2}") always gets a different value. An optional greeting or sign-off is added.
   Templates are used in turn, so every template gets about 3 base messages.
3. **Rewrites** (`noise.py`): 2 informal variants of every base message. Duplicates after
   normalisation are removed.
4. **Split** (`data.assign_grouped_splits`), see below. Deterministic: seed 519 for generation, 42 for
   the split.

| column | meaning |
|---|---|
| `text` | the raw customer text |
| `intent` | one of the 10 intents in `text2deep/intents.py` |
| `source_id` | the base message the row came from (rewrites share it) |
| `template_id` | the phrasing template the base message was filled in from, e.g. `price:04` |
| `variant` | `original`, `rule` (rule-based rewrite) or `llm` (Claude rewrite) |
| `split` | `train` (1,914) / `val` (441) / `test` (435) / `test_seen` (210) |

### The split, and why it is grouped by template

The split is grouped by **template** and stratified by intent. For each intent, 70% of its templates
are for training, 15% are held out for validation and 15% for test (4 to 6 test templates per intent).
So val and test contain only phrasings that never appear in training, which is what real customers do.
10% of the base messages from the training templates are held out as `test_seen`: same phrasings as
training, new car, colour, day or price values. The gap between `test` and `test_seen` shows how much a
model relies on memorised templates. Every rewrite of a base message stays in the same split as it.
`data.check_no_leakage` enforces all of this and rejects identical normalised texts across splits.
Templates that are identical after lower-casing ("STOP" and "stop") share one template id. The split
is stored in the CSV so everyone uses the same one. For 5-fold cross-validation,
`data.assign_cv_split` deals each intent's templates into 5 folds instead.

The proposal's split (by base message only) leaked: 147 of the 150 test base messages shared a template
with training data, and 29% of test texts had a near-copy in training (character TF-IDF cosine above
0.8). The test mostly measured new slot values in memorised phrasings, and TF-IDF scored 0.975
macro-F1. With the template split, no test text has a near-copy in training (median nearest-neighbour
cosine 0.35).

### Versions

| | v1 (`results_v1_203templates/`) | v2 (current, `results/`) |
|---|---|---|
| Templates | 204 written, 203 distinct (17 to 27 per intent) | 336 written, 335 distinct (30 to 42 per intent) |
| Split (train / val / test / test_seen) | 1,884 / 453 / 453 / 210 | 1,914 / 441 / 435 / 210 |
| Test templates per intent | 3 to 4 | 4 to 6 |

v2 adds 132 templates with more varied phrasing (indirect requests, context before the request,
Canadian context, very short and very long texts). The first v1 results showed that every model learned
the training templates almost perfectly but generalised much less to new phrasing, so variety, not
volume, was the bottleneck; v2 keeps 3,000 texts. The new templates were written without access to
the challenge set and then filtered against it: 200 were written, and those whose filled-in texts were
close in meaning (MiniLM cosine above 0.70) or wording (character TF-IDF cosine above 0.60) to a
challenge text, or shared a distinctive phrase with one, were removed. Comparing v1 and v2 results
measures what more variety buys.

### Rebuilding it

```bash
python -m text2deep.datagen.build                     # offline rule-based rewrites (what is committed)
python -m text2deep.datagen.build --rewriter claude   # LLM rewrites as in the proposal (needs ANTHROPIC_API_KEY)
```

Any CSV with the same columns can replace it (for example a hand-checked version, or real Merto texts
as an extra test set). The pipeline validates the labels and computes a split if `split` is missing.
Without a `template_id` column, each base message counts as its own template and `test_seen` is empty.

## 2. Challenge set

`data/challenge_set.csv`, committed. 200 texts, 20 per intent, written independently of the templates
to look like real customer texts: longer, messier and more indirect ("Before I drive 2 hours out there,
can you confirm the white Sorento is actually on the lot"). Median character similarity to the nearest
dealer text is 0.35 (v2), so it is not a paraphrase of the training data. It is used only for
evaluation (`python -m text2deep.challenge`), never for training, model selection or tuning.

## 3. External data

Downloaded, not committed: `python -m text2deep.download` (no account or API key).

* **Bitext Customer Support**: 26,872 texts, 27 intents, used for stage-1 training of the scratch
  models. It is itself synthetic ("hybrid synthetic": seed texts expanded by NLG and curated by
  linguists); license CDLA-Sharing-1.0. Its `{{Order Number}}`-style placeholders become `<ENTITY>`
  in preprocessing.
* **CLINC150 out-of-scope test set**: 1,000 texts that fit no intent (banking, travel, small talk and
  more), used for out-of-scope detection; license CC BY 3.0.
* **Extra stage-1 intent corpora** (training splits, all CC BY 4.0), used only by
  `transformer_multi_bpe`: Banking77 (`PolyAI/banking77`, 10,003 texts, 77 intents), MASSIVE en-US
  (`mteb/MassiveIntentClassification`, a mirror of Amazon's dataset, 11,514 texts, 60 intents) and
  HWU64 (`DeepPavlov/hwu64`, 8,954 texts, 64 intents). With Bitext that is 57,343 texts and 228
  intents; each dataset's intents stay separate classes (`banking77:card_arrival`).

## 4. Preprocessing

`text2deep/preprocess.py`, the same for every model: lower-case; replace names, phone numbers, prices,
VINs and emails with tags (`<NAME>`, `<PHONE>`, `<PRICE>`, `<VIN>`, `<EMAIL>`); collapse spaces; cut
or pad to 48 tokens. Masking keeps personal data out of the models and stops them learning
individual names or numbers.

## 5. Known limits

* **Synthetic.** Template texts are more regular than real ones, so every score is probably
  optimistic, even on unseen templates. Real Merto texts would be the honest test.
* **Labels not yet checked by a person.** The proposal planned a label check by a team member who did
  not write the data. Labels follow from templates, so checking the 335 templates checks every label.
  A few templates are ambiguous on purpose or by nature ("is the {car} available to see {day}" sits
  between availability and booking; "is this a bot?" between talk-to-person and other).
* **AI-assisted.** The templates and the challenge set were written with an AI assistant (see the
  README's Attribution). The challenge set was kept independent of v2's new templates by the filter
  above, but both share one writing style.
* **One rewriter style.** All informal variants come from one rule-based rewriter, not from many
  people. The proposal's LLM rewrite step is implemented but needs an API key and was not run.
* **One intent per text, English only.** Real texts sometimes ask two things at once.
* **Out-of-scope texts come from other domains.** Unrelated texts a dealership receives may be harder
  to separate than CLINC150's.
