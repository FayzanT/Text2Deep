"""Classify customer texts with a trained checkpoint and show how Merto would route them.

Usage::

    python -m text2deep.predict --checkpoint checkpoints/distilbert_full__frac1__seed0 "still got the grey one?"
    python -m text2deep.predict --checkpoint checkpoints/transformer_bitext__frac1__seed0   # interactive

Routing (proposal Figure 1): STOP is always honoured, low-confidence texts go to a person, and
everything else triggers the intent's action.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from text2deep.intents import INTENT_ACTIONS, INTENTS, STOP_INTENT
from text2deep.preprocess import normalize
from text2deep.utils import load_json


class IntentPredictor:
    """Loads any checkpoint written by ``experiment.py`` and returns intent probabilities."""

    def __init__(self, checkpoint_dir: str | Path):
        ckpt = Path(checkpoint_dir)
        self.meta = load_json(ckpt / "meta.json")
        kind = self.meta["model"]
        if kind == "tfidf_lr":
            import joblib

            pipe = joblib.load(ckpt / "model.joblib")
            self._predict = lambda texts: self._tfidf_probs(pipe, texts)
            return
        if kind == "embed_lr":
            import joblib

            from text2deep.models.sentence_encoder import SentenceEncoder

            clf = joblib.load(ckpt / "model.joblib")
            source = ckpt / "encoder" if (ckpt / "encoder").exists() else self.meta["encoder"]
            encoder = SentenceEncoder(str(source), torch.device("cpu"), max_len=int(self.meta["max_len"]),
                                      pooling=self.meta.get("pooling", "mean"))
            self._predict = lambda texts: self._tfidf_probs(clf, encoder.embed(texts))
            return

        max_len = int(self.meta["max_len"])
        if kind in {"transformer", "bilstm"}:
            from text2deep.models import build_scratch_model
            from text2deep.tokenizer import load_tokenizer

            tok = load_tokenizer(ckpt / "tokenizer.json")
            model = build_scratch_model(kind, len(tok), len(INTENTS), max_len=max_len, **self.meta["model_kwargs"])
            encode = lambda texts: tok.batch_encode(texts, max_len)  # noqa: E731
        elif kind == "distilbert":
            from transformers import AutoConfig, AutoModel, AutoTokenizer

            from text2deep.models.distilbert import DistilBertClassifier, make_hf_encode_fn

            # Build the architecture without downloading weights; the checkpoint holds all of them.
            encoder = AutoModel.from_config(AutoConfig.from_pretrained(self.meta["pretrained_name"]))
            model = DistilBertClassifier(len(INTENTS), dropout=self.meta["dropout"], encoder=encoder)
            encode = make_hf_encode_fn(AutoTokenizer.from_pretrained(ckpt / "hf_tokenizer"), max_len)
        else:
            raise ValueError(f"unknown model type {kind}")
        model.load_state_dict(torch.load(ckpt / "model.pt", map_location="cpu"))
        model.eval()

        @torch.no_grad()
        def predict(texts: list[str]) -> np.ndarray:
            enc = encode(texts)
            return model(enc["input_ids"], enc["attention_mask"]).softmax(-1).numpy()

        self._predict = predict

    @staticmethod
    def _tfidf_probs(clf, inputs) -> np.ndarray:
        """Probabilities over all 10 intents from a scikit-learn classifier (texts or embeddings)."""
        probs = np.zeros((len(inputs), len(INTENTS)))
        probs[:, clf.classes_] = clf.predict_proba(inputs)
        return probs

    def predict_proba(self, raw_texts: list[str]) -> np.ndarray:
        return self._predict([normalize(t) for t in raw_texts])


def route(intent: str, confidence: float, threshold: float) -> str:
    """Merto's next step for a prediction."""
    if intent == STOP_INTENT:
        return "Stop all messages (opt-out)"
    if confidence < threshold:
        return "Pass to a person (low confidence)"
    return INTENT_ACTIONS[intent]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--threshold", type=float, default=0.7)
    parser.add_argument("--top", type=int, default=3)
    parser.add_argument("texts", nargs="*")
    args = parser.parse_args()

    predictor = IntentPredictor(args.checkpoint)

    def show(text: str) -> None:
        probs = predictor.predict_proba([text])[0]
        order = probs.argsort()[::-1]
        best = INTENTS[order[0]]
        print(f"\n> {text}\n  normalised: {normalize(text)}")
        for i in order[: args.top]:
            print(f"  {INTENTS[i]:<18} {probs[i]:.3f}")
        print(f"  -> {route(best, float(probs[order[0]]), args.threshold)}")

    if args.texts:
        for t in args.texts:
            show(t)
        return
    print("Type a customer text (empty line to quit).")
    while True:
        text = input("> ").strip()
        if not text:
            break
        show(text)


if __name__ == "__main__":
    main()
