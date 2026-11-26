"""Run offline inference from a saved checkpoint, optionally applying a validation threshold."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import torch
from torch.utils.data import DataLoader

from train import Encoder, Rows, normalize, pad


def load_predictor(run):
    """Return ordered class names and a batched function mapping raw texts to probabilities."""
    config = json.loads((run/"config.json").read_text())
    labels = config["classes"]
    if config["model"] == "baseline":
        baseline = joblib.load(run/"model.joblib")
        def predict(texts):
            return baseline.predict_proba([normalize(t) for t in texts])
        return labels, predict

    vocab = {}
    tokenizer = None
    distil = config["model"] in ["distilbert","frozen"]
    if distil:
        from transformers import AutoConfig, AutoTokenizer, AutoModelForSequenceClassification
        tokenizer = AutoTokenizer.from_pretrained(run/"tokenizer",local_files_only=True)
        model = AutoModelForSequenceClassification.from_config(AutoConfig.from_pretrained(run/"tokenizer"))
    else:
        vocab = json.loads((run/"vocab.json").read_text())
        model = Encoder(len(vocab)+2,len(labels),config["model"])
    model.load_state_dict(torch.load(run/"model.pt",map_location="cpu",weights_only=True))
    model.eval()
    def predict(texts):
        rows = Rows([normalize(t) for t in texts],[0]*len(texts),vocab,tokenizer)
        probabilities = []
        with torch.inference_mode():
            for ids,_ in DataLoader(rows,batch_size=32,collate_fn=pad):
                scores = model(input_ids=ids,attention_mask=ids.ne(0)).logits if distil else model(ids)
                probabilities.append(scores.softmax(1).numpy())
        return np.concatenate(probabilities)
    return labels, predict


if __name__ == "__main__":
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("run",type=Path)
    ap.add_argument("text")
    a = ap.parse_args()
    torch.set_num_threads(2)
    labels, predict = load_predictor(a.run)
    probs = predict([a.text])[0]
    idx = probs.argmax()
    result = dict(intent=labels[idx],confidence=float(probs[idx]))
    calibration = a.run/"referral.json"
    if calibration.exists():
        threshold = json.loads(calibration.read_text())["uncertainty_threshold"]
        result["route"] = "human review" if 1-float(probs[idx]) >= threshold else labels[idx]
    print(json.dumps(result,indent=2))
