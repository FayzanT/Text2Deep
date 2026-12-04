// Text2Deep group report (ENSF 519, Group 03). Build from the repository root:
//   typst compile --root . report/main.typ report/Text2Deep_Group03_Report.pdf
// Every results table is read from results/*.csv, so the report always matches the committed runs.
#import "diagrams.typ": system-diagram, data-diagram, model-a-diagram

#set document(title: "Text2Deep: Intent Classification of Car-Dealership Customer Texts")
#set page(paper: "us-letter", margin: (x: 0.65in, y: 0.6in), columns: 2, numbering: "1")
#set columns(gutter: 0.22in)
#set text(font: "New Computer Modern", size: 10pt)
#set par(justify: true, leading: 0.52em, spacing: 0.62em)
#set heading(numbering: "1.")
#show heading.where(level: 1): set text(size: 10.5pt)
#show heading.where(level: 1): set block(above: 0.85em, below: 0.5em)
#show heading.where(level: 2): set text(size: 10pt, style: "italic", weight: "regular")
#show figure.caption: set text(size: 8.5pt)
#set figure(gap: 0.4em)
#show figure: set block(spacing: 0.7em)
#set table(stroke: none, inset: (x: 3pt, y: 1.6pt))
#show table: set par(justify: false)

// ---------------------------------------------------------------- data helpers (read the results)
#let read-table(path) = {
  let rows = csv(path)
  let header = rows.at(0)
  rows.slice(1).map(r => {
    let d = (:)
    for (i, k) in header.enumerate() { d.insert(k, r.at(i)) }
    d
  })
}
#let row-of(rows, run) = rows.find(r => r.at("Run") == run)
#let pretty = (
  tfidf_lr: [TF-IDF + LR (baseline)],
  transformer_bitext: [*A*: our Transformer],
  transformer_scratch: [A without Bitext],
  bilstm_bitext: [BiLSTM, Bitext → dealer],
  distilbert_full: [*B*: DistilBERT, fine-tuned],
  distilbert_frozen: [B, frozen encoder],
  minilm_lr: [MiniLM (frozen) + LR],
  transformer_bitext_bpe: [A + BPE tokenizer],
  transformer_multi_bpe: [A + BPE + 4 stage-1 sets],
  mpnet_lr: [MPNet (frozen) + LR],
  bge_lr: [BGE-small (frozen) + LR],
)
#let pm(s) = s.replace(" ± ", "±")
// A number with exactly three decimals ("0.94" -> "0.940", "-0.03" -> "−0.030").
#let f3(x) = {
  let v = calc.round(float(x), digits: 3)
  let s = str(calc.abs(v))
  let parts = s.split(".")
  let body = if parts.len() == 1 { s + ".000" } else { s + "0" * (3 - parts.at(1).len()) }
  if v < 0 { "−" + body } else { body }
}
// Value of one column for one run in a results table, or a dash when the run is missing.
#let cell(rows, run, col) = {
  let r = rows.find(x => x.at("Run") == run)
  if r == none or r.at(col, default: "") == "" { [–] } else { pm(r.at(col)) }
}
#let main-rows = read-table("/results/main_table.csv")
#let rel-rows = read-table("/results/reliability.csv")
#let cv-rows = read-table("/results/cv_table.csv")
#let ch-rows = read-table("/results/challenge.csv")
#let ver-rows = read-table("/results/challenge_versions.csv")
#let cv-comp = read-table("/results/cv_comparisons.csv")
#let ch-comp = read-table("/results/challenge_comparisons.csv")
#let test-comp = read-table("/results/comparisons.csv")
#let order = ("tfidf_lr", "transformer_bitext", "transformer_scratch", "bilstm_bitext",
  "distilbert_full", "distilbert_frozen", "transformer_bitext_bpe", "transformer_multi_bpe",
  "minilm_lr", "bge_lr", "mpnet_lr")
// Mean only ("0.585 ± 0.031" -> "0.585").
#let mean(rows, run, col) = {
  let r = rows.find(x => x.at("Run") == run)
  if r == none { [–] } else { r.at(col).split(" ± ").at(0) }
}
// Paired comparison "a vs b" from a comparisons table: "+0.075 [0.016, 0.135]".
#let cmp(rows, a, b) = {
  let r = rows.find(x => x.at("Model") == a and x.at("vs") == b)
  if r == none { [–] } else {
    let d = float(r.at("Macro-F1 difference"))
    [#if d >= 0 [+]#f3(d) #r.at("95% CI")]
  }
}

// ---------------------------------------------------------------- title
#place(top + center, scope: "parent", float: true)[
  #text(size: 15pt, weight: "bold")[Text2Deep: Intent Classification of Car-Dealership Customer Texts]
  #v(0.3em)
  #text(size: 10pt)[Muneeb Ali · Rohan Kapila · Fayzan Toor · Youssef Saad · ENSF 519, Group 03]
  #v(0.5em)
  #block(width: 92%)[#set text(size: 10pt); #set par(justify: true)
    *Abstract.* Car-dealership customers text short, informal questions; an assistant must route each one, honour every opt-out, and hand unclear texts to a person. We classify texts into 10 intents and compare a 2.6M-parameter Transformer trained from scratch (Model A), fine-tuned DistilBERT (Model B), a TF-IDF baseline, ablations, and frozen sentence encoders with a linear head. On a 3,000-text dataset built from 335 phrasing templates, we test on held-out templates, 5-fold template cross-validation and 200 independently written texts. The proposal's random split overstated accuracy (TF-IDF 0.975 vs 0.646 macro-F1). On new phrasing, pretrained models beat Model A, and a frozen MPNet encoder with logistic regression is best (#mean(cv-rows, "mpnet_lr", "Pooled macro-F1") cross-validated macro-F1) and well calibrated. Phrasing variety helped more than more data.]
  #v(0.5em)
]

#figure(system-diagram, caption: [How the classifier fits into Merto's assistant. A predicted STOP is always honoured; any other text whose top probability is below 0.7 goes to a person.], scope: "parent", placement: top) <fig-system>

= Introduction
Merto.ai builds an AI assistant that answers car-dealership customers by text message. Dealerships take about nine hours to answer a new lead and 28% never reply @merto, and a missed opt-out ("STOP") breaks Canadian and US anti-spam law (CASL, TCPA). Before the assistant can act, it must know what a text asks for. Customers write short, informal texts such as _"still got the grey one?"_, so keyword rules break easily.

*Task.* The input is one raw customer text. The output is a probability for each of 10 intents (availability, price, book appointment, reschedule/cancel, trade-in, financing, car features, talk to a person, stop texting, other). Merto acts on the top intent, always honours a STOP, and hands a text to a person when the top probability is below 0.7 (@fig-system). The main success metric is *macro-F1* on texts the model has never seen, because every intent matters equally. We also measure STOP recall (legal risk), out-of-scope detection, calibration of the confidence that drives the hand-off, latency and size.

We compare *Model A*, a 2.6M-parameter Transformer encoder we wrote and trained from scratch (first on a public customer-service dataset, then on dealer texts), with *Model B*, the pretrained 66M-parameter DistilBERT fine-tuned on dealer texts, and a TF-IDF baseline, plus three ablations. After the first results we added two improvements to Model A and three frozen sentence encoders with a linear head.

*Main results.* Holding out whole phrasing templates shows that the proposal's random split overstated accuracy (TF-IDF 0.975 vs 0.646). On new phrasing, pretrained models beat Model A, a frozen sentence encoder with logistic regression beats fine-tuned DistilBERT, and more varied phrasing helps more than more texts.

= Background
Intent detection is the routing step of dialogue platforms such as Rasa @rasa and Dialogflow. Early systems used keyword rules or TF-IDF with linear classifiers; recurrent encoders and then pretrained Transformers (BERT @bert, DistilBERT @distilbert) became the standard. Larson et al. @clinc showed that such classifiers do well on known intents but often fail to flag out-of-scope requests; the maximum softmax probability (MSP) @msp is the standard baseline for flagging them, and the energy score @energy is a stronger alternative. Two newer options rely on large hosted models: a zero-shot LLM ties a fine-tuned RoBERTa on CLINC150 while costing about three orders of magnitude more per call @llmnlu, and hosted "System One" decision models such as TypeSafe's Jev return a typed, calibrated decision through an API in 70 to 500 ms (vendor figures) @jev. Our work is a small, self-hosted classifier of this kind for one domain, measured end to end. Template- or paraphrase-generated datasets also overstate accuracy under random splits @finegan @arora, which is why we split by template (Section 3).

= Data
*Dealer dataset.* We found no public dataset of dealership texts, so we built one (@fig-data). We wrote 335 distinct phrasing templates (30 to 42 per intent; 132 of them in a second round, @sec-variety), including cases near intent boundaries (_"stop with the bot replies and get me a person"_ is talk-to-person, _"cancel texts"_ is stop). Filling the slots (car, colour, year, day, time, price, name, phone, ...) gives 100 base texts per intent, and a rule-based rewriter adds two informal variants of each (short forms such as _u, tmrw, pls_, keyboard typos, fillers, emoji, capitals). The result is 3,000 texts, 300 per intent (balanced), 10.6 words on average. All models see the same preprocessing: lower-case; replace names, phone numbers, prices, VINs and emails with tags (`<NAME>`, ...); cut or pad to 48 tokens.

*A split without leakage.* A random split keeps the rewrites of one text together but still shares templates: 147 of the 150 test base texts had their template in training, and 29% of test texts had a near-copy in training (character TF-IDF cosine > 0.8). Such a test mostly measures new slot values in memorised sentences. We therefore split by *template* within each intent: 70/15/15% of the templates go to train/validation/test (1,914/441/435 texts), so test phrasing is never seen in training (no test text has a near-copy). 10% of the base texts of the training templates form *test_seen* (210 texts: seen phrasing, new values); the gap between test and test_seen measures memorisation. Because the test set holds only 49 templates, we also run 5-fold template cross-validation (every template is tested once) and evaluate on a *challenge set* of 200 texts (20 per intent) written independently of the templates, longer and more indirect (median similarity to the nearest dealer text 0.35).

*External data.* Bitext customer support @bitext (26,872 texts, 27 intents, itself synthetic; CDLA-Sharing-1.0) is stage-1 training data for the scratch models. The CLINC150 out-of-scope test set @clinc (1,000 texts from other domains; CC BY 3.0) measures out-of-scope detection.

#figure(data-diagram, caption: [How the dealer dataset is generated and split. Validation and test hold out whole templates; test_seen keeps training templates with new slot values.], scope: "parent", placement: top) <fig-data>

= Methods
*Model A (our code, @fig-modela).* A word-level tokenizer keeps the words seen at least twice in the training texts and Bitext. Token embeddings (d = 256, scaled by $sqrt(d)$) plus fixed sinusoidal positions @vaswani feed 4 pre-LayerNorm encoder blocks, each with our own 4-head self-attention (padding masked) and a GELU feed-forward layer of width 512 (dropout 0.1). A final LayerNorm, masked mean pooling and a linear softmax head complete the model (2.6M parameters). We use pre-LN because it trains stably from random weights without a long warm-up @preln. Training has two stages: supervised training on Bitext's 27 intents, then a new 10-intent head and training of the whole network on dealer texts. Ablations: Model A without stage 1, and a BiLSTM of the same size (2 layers, hidden 224) with the same stage 1.

#figure(model-a-diagram, caption: [Model A, written from scratch in PyTorch, and its two training stages.], scope: "parent", placement: bottom) <fig-modela>

*Model B (reused + ours).* Reused: the pretrained `distilbert-base-uncased` encoder and tokenizer @distilbert @hf. Ours: masked mean pooling (DistilBERT has no next-sentence objective, so its `[CLS]` vector is not trained as a summary), a new linear head, and two regimes: full fine-tuning, and a frozen encoder that trains only the head (7,690 parameters).

*Baseline.* Word 1–2-gram plus character 2–5-gram TF-IDF with logistic regression (C = 10); the character n-grams tolerate typos.

*Added after the first results.* (1) Model A with a BPE subword tokenizer @bpe learned from scratch (3,582 pieces, 3.0M parameters), because 10.5% of test words were unknown to the word vocabulary. (2) The same with stage 1 on 57k texts and 228 intents from Bitext, Banking77 @banking77, MASSIVE @massive and HWU64 @hwu64 (each dataset's intents kept separate). (3) Frozen sentence encoders with a logistic-regression head (C = 10) on the L2-normalised embedding: all-MiniLM-L6-v2 (23M) @minilm @sbert, bge-small-en-v1.5 (33M) @bge and all-mpnet-base-v2 (110M) @mpnet, with the pooling each model documents. Only the head is trained; frozen sentence encoders are strong few-shot intent classifiers @banking77, and SetFit @setfit builds on them.

*Training (shared).* AdamW, linear warm-up and decay, gradient clipping at 1, batch 32, and early stopping on validation macro-F1 with the best epoch restored. Learning rates: Model A 3e-4, A without Bitext 5e-4, BiLSTM 1e-3, Model B 2e-5 (up to 10 epochs, patience 3, following @bert @mosbach), frozen B 1e-3. In the data-fraction runs, epochs and patience scale with 1/fraction so that every fraction gets the same number of optimiser steps. Every run uses 3 seeds; one YAML file holds every setting, and each run's JSON stores its config, seed, dataset MD5, device and library versions. Runs used an Apple M-series GPU (MPS); latency is measured on one CPU thread, one text at a time, including preprocessing.

*Evaluation.* Macro-F1 (main), accuracy, STOP recall, and the hand-off rate at 0.7. For out-of-scope texts: AUROC and FPR\@95 of the MSP and energy scores against the dealer test texts. Calibration: expected calibration error (ECE, 15 bins) before and after temperature scaling fitted on the validation set @guo. Uncertainty: 95% intervals from a bootstrap that resamples test *templates* (challenge set: texts), and paired bootstrap tests between models @dror @bergkirkpatrick. In 5-fold template CV each intent's templates are dealt into five folds; fold _k_ is the test set, fold _k_+1 the validation set. Every text is tested exactly once, so the pooled CV predictions cover all 3,000 texts and 335 templates.

#figure(
  text(size: 7.4pt, table(
    columns: (2.2fr, 0.95fr, 1.45fr, 0.95fr, 0.95fr, 0.9fr, 0.9fr, 0.8fr, 0.85fr, 0.65fr),
    align: (left,) + (center,) * 9,
    table.hline(),
    table.header([*Model*], [*New phrasing* (test)], [*5-fold CV* (pooled, 95% CI)], [*Challenge set*], [STOP recall (test)], [OOS AUROC (energy)], [ECE after temp. scaling], [CPU latency (ms)], [Train time (s)], [Params]),
    table.hline(stroke: 0.5pt),
    ..order.map(r => (
      pretty.at(r), cell(main-rows, r, "Macro-F1"),
      [#mean(cv-rows, r, "Pooled macro-F1") #text(size: 6.5pt)[#cell(cv-rows, r, "95% CI (templates)")]],
      cell(ch-rows, r, "Macro-F1"), cell(main-rows, r, "STOP recall"), cell(rel-rows, r, "OOS AUROC (energy)"),
      cell(rel-rows, r, "ECE calibrated"), cell(main-rows, r, "CPU latency (ms)"),
      [#mean(main-rows, r, "Train time (s)")#if mean(main-rows, r, "Pre-train time (s)") != "-" [ #text(size: 6.3pt)[+#mean(main-rows, r, "Pre-train time (s)")]]],
      cell(main-rows, r, "Params"),
    )).flatten(),
    table.hline(),
  )),
  caption: [Main results (macro-F1 unless noted; mean ± std over 3 seeds; seen-template scores are in @fig-gap). The first six rows are the proposal's models and ablations; the next two are Model A improvements and the last three frozen sentence encoders with a logistic-regression head, all added after the first results. CV uses seed 0 and tests each of the 3,000 texts once; its interval resamples templates. The challenge set has 200 texts written independently of the templates. OOS: CLINC150 out-of-scope texts vs dealer test texts. Latency: one CPU thread, one text, with preprocessing. Train time: dealer-data training on one laptop GPU (mean over seeds), + stage-1 time where there is one.],
  scope: "parent", placement: top,
) <tab-main>

= Experiments <sec-exp>
*Setup.* We train the runs of @tab-main with seeds 0, 1 and 2 on the template split, plus Models A and B on 10/25/50% of the training texts (51 runs). We repeat the 11 models in 5-fold template CV (seed 0, 55 runs) and score every trained model on the challenge set, which is never used for training or selection. The grid took 55 min and CV 48 min on one laptop GPU.

*Memorised vs new phrasing.* On test\_seen every model scores 0.93 to 0.995; on new templates 0.50 to 0.82 (@fig-gap). The proposal's random split gave TF-IDF 0.975; the template split gives it #mean(main-rows, "tfidf_lr", "Macro-F1"). The test split has only 49 templates, so its intervals are wide (paired differences of ±0.1 are not significant). We therefore rely on CV and the challenge set for comparisons.

#figure(image("/results/figures/generalization_gap.png", width: 100%), placement: auto, caption: [Macro-F1 on seen templates with new slot values (test\_seen) vs new templates (test). Every model learns the templates; they differ in how far they generalise.]) <fig-gap>

*Model A vs Model B.* Pretraining wins. In CV, B beats A by #cmp(cv-comp, "distilbert_full", "transformer_bitext") macro-F1, and on the challenge set by #cmp(ch-comp, "distilbert_full", "transformer_bitext"). Model A matches B on seen templates (#mean(main-rows, "transformer_bitext", "Macro-F1 seen templates") vs #mean(main-rows, "distilbert_full", "Macro-F1 seen templates")) but it learned English only from about 29k template-like texts. It is 13 times faster than B (#mean(main-rows, "transformer_bitext", "CPU latency (ms)") vs #mean(main-rows, "distilbert_full", "CPU latency (ms)") ms) and 26 times smaller, but it does not beat TF-IDF (CV #cmp(cv-comp, "transformer_bitext", "tfidf_lr")).

*Ablations.* Bitext stage 1 adds little: A vs A without it, CV #cmp(cv-comp, "transformer_bitext", "transformer_scratch"), challenge #cmp(ch-comp, "transformer_bitext", "transformer_scratch"). Attention beats recurrence on realistic text: A vs BiLSTM on the challenge set #cmp(ch-comp, "transformer_bitext", "bilstm_bitext"). Fine-tuning all of DistilBERT instead of only its head gains little: CV #cmp(cv-comp, "distilbert_full", "distilbert_frozen"), challenge #cmp(ch-comp, "distilbert_full", "distilbert_frozen"). Both intervals include zero. Unlike Model A, fine-tuned B beats TF-IDF in CV (#cmp(cv-comp, "distilbert_full", "tfidf_lr")). A subword (BPE) vocabulary cuts unknown test tokens from 10.5% to 0.2% but lowers macro-F1 (#mean(main-rows, "transformer_bitext_bpe", "Macro-F1") vs #mean(main-rows, "transformer_bitext", "Macro-F1")), likely because word pieces learned from scratch carry less meaning than whole words. Stage 1 on 57k texts from four public intent datasets recovers part of the loss (#mean(main-rows, "transformer_multi_bpe", "Macro-F1")).

*Frozen sentence encoders.* The strongest models train no encoder weights at all. A frozen sentence encoder (MiniLM, BGE-small or MPNet) turns each text into one vector and a logistic regression is trained on top in under 2 seconds. MPNet reaches #mean(cv-rows, "mpnet_lr", "Pooled macro-F1") in CV, ahead of fine-tuned DistilBERT by #cmp(cv-comp, "mpnet_lr", "distilbert_full") and of MiniLM by #cmp(cv-comp, "mpnet_lr", "minilm_lr"). MiniLM scores #mean(ch-rows, "minilm_lr", "Macro-F1") on the challenge set. These encoders were trained contrastively on hundreds of millions of text pairs (over a billion for MiniLM and MPNet) to place paraphrases close together, which is the skill this task needs. Fine-tuning all 66M weights of DistilBERT on 237 training templates pulls it towards those templates instead.

*Training curves.* Both models fit the training texts within 3 to 4 epochs (@fig-frac, left). Model A's validation loss then rises while its validation macro-F1 holds at about 0.78: it grows over-confident, not less accurate, so temperature scaling helps it most.

*More data vs more variety.* With 10/25/50/100% of the training texts, B scores 0.39/0.53/0.61/0.62 and A 0.35/0.44/0.57/0.59 (@fig-frac): more texts from the same templates help little after 50%. More templates help more. We wrote the dataset twice: v1 had 203 templates, v2 has 335, with the same 3,000 texts. Retrained on v2, 8 of 9 models score higher on the same challenge texts, 5 with intervals above zero (@sec-variety). Model A gains most; fine-tuned DistilBERT does not change.

#figure(
  text(size: 7.8pt, table(columns: (2.7fr, 0.6fr, 0.6fr, 1.8fr), align: (left, center, center, center),
    table.hline(),
    table.header([*Model*], [v1], [v2], [Change (95% CI)]),
    table.hline(stroke: 0.5pt),
    ..ver-rows.map(r => (pretty.at(r.at("Run")), f3(r.at("Before")), f3(r.at("After")),
      [#if float(r.at("Change")) >= 0 [+]#f3(r.at("Change")) #text(size: 6.5pt)[#r.at("95% CI")]])).flatten(),
    table.hline(),
  )),
  caption: [Challenge-set macro-F1 after training on dataset v1 (203 templates) and v2 (335 templates), with the same 3,000 texts (paired bootstrap over the 200 texts). More phrasing variety helps most models.],
) <sec-variety>

#figure(image("/results/figures/curves_and_data.png", width: 100%), placement: auto, caption: [Left: train (dashed) and validation (solid) loss; dots mark the epoch early stopping restores. Right: test macro-F1 vs share of training texts (3 seeds, equal optimiser steps).]) <fig-frac>

*STOP, out-of-scope texts and calibration.* STOP recall on the test set ranges from #mean(main-rows, "bilstm_bitext", "STOP recall") (BiLSTM) to #mean(main-rows, "tfidf_lr", "STOP recall") (TF-IDF). A keyword rule in front of the model honours any text that is only an opt-out word (STOP, END, CANCEL, UNSUBSCRIBE, QUIT, REVOKE and similar, as carriers apply them @ctia); it never fires on the challenge set's other 180 texts. Matching the words anywhere in a text catches a few more opt-outs for the weak models but also opts out all 4 texts that cancel a visit (_"please cancel my appointment for tomorrow"_). Fine-tuned DistilBERT separates out-of-scope texts best (energy AUROC #mean(rel-rows, "distilbert_full", "OOS AUROC (energy)") vs #mean(rel-rows, "mpnet_lr", "OOS AUROC (energy)") for MPNet), and the energy score beats MSP for 8 of 11 models. The scratch models are over-confident (ECE #mean(rel-rows, "transformer_bitext", "ECE") for Model A); temperature scaling on the validation set roughly halves it (#mean(rel-rows, "transformer_bitext", "ECE calibrated")). The frozen encoders are well calibrated (0.04 to 0.09).

*Failure cases.* The common errors are price texts read as trade-in (_"can you knock off a couple thousand if I take it as is"_), availability read as car features (_"how many f150s do you have available with the 5.0"_), and booking vs rescheduling. Model A also fails on indirect texts and is often wrong with 0.99 confidence (_"what's the cheapest rav4 you have"_ → other).

= Discussion
*Recommendation for Merto.* Deploy a frozen sentence encoder with a logistic-regression head, behind the strict STOP rule and a temperature-scaled 0.7 hand-off. MPNet is the most accurate on new phrasing (test and CV) and the best of the encoders at flagging out-of-scope texts; at #mean(main-rows, "mpnet_lr", "CPU latency (ms)") ms per text on one CPU thread it is fast enough for SMS. MiniLM is the cheaper option (#mean(main-rows, "minilm_lr", "CPU latency (ms)") ms, 92 MB) and ties MPNet on the challenge set (#cmp(ch-comp, "mpnet_lr", "minilm_lr")). Only the head is trained, in about 2 seconds, so texts that staff label at hand-off can update the model every day. Before the model acts on its own, run it in shadow mode on real Merto texts and compare its predictions with what staff did. If out-of-scope traffic turns out to be common, consider fine-tuned DistilBERT, which detects out-of-scope texts best.

*Limitations.* All dealer texts are synthetic, written by one team with one rule-based rewriter, so every score is probably optimistic even on new templates. No second team member has checked the labels yet (checking the 335 templates would check every label). The challenge set is independent of the templates (filtered for overlap) but was written with the same AI assistant, in a similar style. The single test split has only 49 templates, and CV uses one seed. Out-of-scope texts come from other domains and are likely easier to separate than off-topic dealership texts. Texts are English and carry one intent each.

*Risks and bias.* A missed opt-out is a legal risk under CASL and the TCPA, so the strict keyword rule should never be removed; a false opt-out silences a real customer, which is why we do not match opt-out words anywhere in a text. Names, phones, prices, VINs and emails are masked before any model sees them. The data covers Canadian and US English only: French texts, other languages and dialects are untested and should go to a person.

*Future work.* Label real Merto texts as the final test set; fine-tune the sentence encoder contrastively (SetFit @setfit); add LLM paraphrases for more variety; combine MPNet with fine-tuned DistilBERT for out-of-scope detection; export to ONNX with int8 weights for lower CPU latency; support texts with two intents.

= Conclusion
We built a leak-free benchmark for dealership intent detection and compared a Transformer written from scratch with a fine-tuned pretrained model, a TF-IDF baseline, ablations and frozen sentence encoders. Every model memorises templates; the real task is new phrasing, and on it pretraining decides. Model A is the fastest neural model, but about 29k training texts cannot make up for missing general language knowledge; DistilBERT does better; a frozen sentence encoder with logistic regression is best, calibrated, and trains in seconds. Phrasing variety mattered more than data volume. For Merto we recommend MPNet (or MiniLM) with a strict STOP rule and a calibrated hand-off, validated in shadow mode on real texts.

// ---------------------------------------------------------------- not counted in the 4 pages
#pagebreak()
#set page(columns: 1)
#heading(numbering: none)[Response to Feedback]
*TA feedback on the proposal (scope):* _"Strong, useful proposal. The main risk is scope: define a minimum deliverable (dataset, scratch Transformer, DistilBERT, TF-IDF baseline) and treat the remaining experiments as stretch goals."_

*Response.* We adopted the suggested minimum deliverable and organised all other work as stretch tiers on top of it. Every experiment is a separate named run in one configuration file (`configs/experiments.yaml`), so the minimum deliverable never depends on a stretch goal and runs on its own with one command (about 6 minutes of training on a laptop GPU, from the training times in @tab-main):
#block(inset: (left: 1.5em, y: 2pt))[#text(size: 8.5pt)[`python -m text2deep.run_all --only tfidf_lr transformer_bitext distilbert_full --fractions 1.0`]]

#text(size: 9pt, table(
  columns: (1.15fr, 2.6fr, 0.5fr, 1.75fr),
  align: (left, left, center, left),
  stroke: none, inset: (x: 4pt, y: 3pt),
  table.hline(),
  table.header([*Tier*], [*Content*], [*Status*], [*Evidence*]),
  table.hline(stroke: 0.5pt),
  [*Minimum deliverable*], [3,000-text dealer dataset; Model A (Transformer from scratch, Bitext then dealer texts); Model B (fine-tuned DistilBERT); TF-IDF + LR baseline; macro-F1 on held-out texts], [done], [Sections 3 and 4; Table 1 rows TF-IDF, A, B; `data/dealer_intents.csv`; `text2deep/models/`],
  [Stretch 1: the proposal's experiments], [3 seeds; 10/25/50/100% of the data; ablations (A without Bitext, BiLSTM, frozen B); STOP recall, hand-off rate, out-of-scope AUROC, latency, size], [done], [Table 1, Figure 5, Section 5; `docs/DECISIONS.md` §1 lists each proposal item],
  [Stretch 2: trustworthy evaluation], [template-held-out split and leakage check; test\_seen; 5-fold template CV; 200-text challenge set; bootstrap intervals and paired tests; calibration; energy score], [done], [Section 3 (split), Section 4 (Evaluation), Tables 1 and 2],
  [Stretch 3: improvements], [BPE tokenizer; stage 1 on four intent datasets; frozen sentence encoders (MiniLM, BGE, MPNet); 132 more templates (v2); STOP keyword rule], [done], [Section 4 (Added after the first results), Section 5, Table 2],
  table.hline(),
))

*How we kept the scope under control.* (1) *Order:* the first implementation (commit `44ceba5`, 25 Nov) covered the minimum deliverable and the proposal's experiments, and the full proposal grid ran end to end (commit `0716e26`, 30 Nov) before any stretch-2 or stretch-3 work started. (2) *Cost:* the final grid took 55 min and cross-validation 48 min on one laptop GPU, far below the proposal's estimate of 10 to 15 GPU-hours, so the stretch goals did not put the minimum deliverable at risk. (3) *Priorities changed with evidence:* the first results on the proposal's split were inflated by template leakage (TF-IDF 0.975 macro-F1), so we moved the evaluation work (stretch 2) ahead of new models. Without it, the comparison between Model A and Model B would not have been meaningful.

*TA feedback on the proposal (dataset):* _“Clarify how the original examples are created. If the LLM generates most of the data, your test set will share its writing style, so keep at least a small hand-written or real test set, which you already mention.”_

*Response.* Section 3 and @fig-data describe the creation step by step: we wrote 335 slot templates with an AI assistant (see AI assistance below), filled the slots to give 1,000 base texts, and added two rule-based rewrites of each; no LLM rewrote any text. To keep the test set from sharing the training style, validation and test hold out whole templates (Section 3), and every model is also scored on a 200-text challenge set written separately from the templates (@tab-main). The challenge set was drafted with the same assistant and no real Merto texts were available, so a real test set is the first item of future work (Section 6).

*Changes from the proposal.* (1) Rewrites are rule-based instead of LLM-written, so the data can be rebuilt without an API key; the LLM rewriter is implemented but was not run. (2) The split holds out whole templates instead of base texts, because the proposed split leaked (Section 3). (3) DistilBERT trains for up to 10 epochs instead of 3 to 5, because the best epoch was the last one in 10 of 12 runs of the first grid. (4) Model A variants, frozen sentence encoders and extra metrics (calibration, energy score, bootstrap tests) were added after the first results (Section 4). (5) Runs used a laptop GPU instead of Colab.

#heading(numbering: none)[Contribution Statement]
- *Fayzan Toor:* the first end-to-end implementation of the proposal (data generation, preprocessing, Model A, Model B, TF-IDF baseline, training, evaluation and the HTML report builder), the run guide and the Colab notebook, and the first full experiment grid (commits `44ceba5`, `8f714fc`, `e6dc4b0`, `0716e26`, 25 to 30 Nov); the proposal document in the repository.
- *Rohan Kapila:* a first train, test and predict implementation on the `design-rohan` branch (data preparation and the TF-IDF baseline, commit `19fe49b`); formatting of the proposal and the report.
- *Muneeb Ali:* the evaluation redesign and final experiments on the `improve-eval-rigor` branch: template-held-out split and leakage check, test\_seen, 5-fold template CV (including the fold fix), the challenge set, bootstrap statistics, calibration and out-of-scope metrics, the STOP rule, dataset v2 (132 more templates), the added models (BPE, four-dataset stage 1, frozen sentence encoders), the final runs, the documentation (`docs/`), and this report (text, figures and tables).
- *Youssef Saad:* the outline and section plan of the report, mapped to the marking rubric; the review of the final report and code against the rubric and the TA feedback, including the response to the dataset feedback and the changes from the proposal.

*AI assistance.* The work on `improve-eval-rigor` (code, dataset templates, challenge set and report drafts) used an AI coding assistant (Claude), directed and checked by Muneeb Ali; see the README's Attribution section.

#bibliography("refs.bib", title: "References", style: "ieee")

#heading(numbering: none)[Appendix]
#figure(image("/results/figures/confusion_mpnet_lr.png", width: 50%), caption: [Confusion matrix of MPNet + LR on the test set (seed 0). The largest confusions are financing vs car features (11 + 8 texts), price read as car features (8) and other read as talk-to-person (8).])
#figure(image("/results/figures/curves_transformer_bitext.png", width: 100%), caption: [Model A training curves (seed 0): dealer-data loss, validation macro-F1 with the restored best epoch, and Bitext stage-1 loss.])
#figure(image("/results/figures/curves_distilbert_full.png", width: 72%), caption: [Model B training curves (seed 0). Early stopping restores epoch 4.])
