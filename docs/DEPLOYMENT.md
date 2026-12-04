# Deploying for Merto

What a production version of the classifier needs, in order. Part of the Text2Deep documentation; start with the [README](../README.md).

The models are small enough to self-host: TF-IDF and Model A answer in under 1 ms, the frozen
sentence encoders in 2 to 11 ms and DistilBERT in about 10 ms per text on one CPU thread (measured;
`results/main_table.md`), against 70 to 500 ms per call claimed for hosted "System One" APIs such as
TypeSafe's Jev. Texts never leave Merto's servers.

**Which model.** A frozen sentence encoder with the logistic-regression head (`mpnet_lr`, or
`minilm_lr` where CPU is tight). It is the most accurate on new phrasing (test split, cross-validation
and challenge set), it is well calibrated before any scaling, and only the head is trained, in about 2
seconds, so step 6 can run every day. The encoder weights are the public Hugging Face model; the
checkpoint adds a few kB. Fine-tuned DistilBERT separates out-of-scope texts best, so weigh it (or an
ensemble) if shadow mode shows much off-topic traffic. See `results/report.html` and `results/cv_table.md`.

What a production version needs, in order:

1. **An opt-out rule before the model.** Texts that are an opt-out keyword (STOP, END, UNSUBSCRIBE,
   CANCEL, QUIT, REVOKE, "opt out"; case and punctuation ignored, `stats.has_stop_keyword`) stop all
   messages without asking the model. CTIA's messaging principles and the FCC TCPA rule name these
   words; CASL and the TCPA require an opt-out to be honoured within 10 business days, and a missed
   opt-out is a legal risk while a false one silences a customer. Use the strict rule (the whole
   text is the keyword, plus fillers such as "pls"), as carriers do. Matching the words anywhere in a
   text opted out all 4 challenge texts that cancel a visit ("cancel my appointment for tomorrow"); the strict rule
   opted out none (`results/challenge_predictions.csv`, `stats.stop_keyword_override`).
2. **Calibrated hand-off.** Divide the logits by the temperature fitted on validation data (stored in
   each results JSON) so that the 0.7 threshold means "70% sure", and send everything below it, and
   anything that looks out of scope, to a person.
3. **Shadow mode first.** Run the model on real texts while people still reply, label a few hundred
   of them, and go live only if accuracy there is close to the challenge-set score. All our training
   data is synthetic, so this is the step that decides whether the model is ready.
4. **Serving.** A FastAPI endpoint around `predict.IntentPredictor`. Exporting the encoder to ONNX
   with dynamic int8 quantisation roughly halves its size and latency with almost no accuracy loss
   in published benchmarks (philschmid.de, Optimum); measure it on Merto's CPU.
5. **Monitoring.** Track per day: the distribution of top confidence, the hand-off rate, the share of
   texts that look out of scope, the mix of predicted intents, and how often staff override the model.
   A shift in any of these is the first sign of drift (Google, "Rules of ML", #8, #10, #29).
6. **Learning from hand-offs.** Every text a person handles gets the person's choice as a label.
   Review the queue weekly, retrain once a few hundred new labels exist, and release a new model only
   if macro-F1 on held-out templates and STOP recall do not drop.
7. **Privacy.** Mask personal data before anything is logged or labelled. `preprocess.normalize`
   already masks names, phone numbers, prices, VINs and emails; a library such as Microsoft Presidio
   (with custom rules for Canadian postal codes) is the next step, and no masker is perfect.
