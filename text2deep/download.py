"""Download the external datasets into ``data/external/``.

* Bitext Customer Support (≈27k messages, 27 intents) -> bitext.csv   (pre-training for Model A / BiLSTM)
* CLINC150 out-of-scope test queries (1,000)          -> clinc_oos_test.csv (out-of-scope AUROC)
* Banking77 (10,003), MASSIVE en-US (11,514), HWU64 (8,954) training texts -> intent_corpora.csv
  (optional extra stage-1 data for the scratch models; all CC BY 4.0)

Usage::

    python -m text2deep.download [--out data/external]
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

import pandas as pd

BITEXT_HF_ID = "bitext/Bitext-customer-support-llm-chatbot-training-dataset"
CLINC_URL = "https://raw.githubusercontent.com/clinc/oos-eval/master/data/data_full.json"


def download_bitext(out_dir: Path) -> Path:
    """Fetch Bitext from the Hugging Face Hub and keep only the customer text and its intent."""
    from datasets import load_dataset

    ds = load_dataset(BITEXT_HF_ID, split="train")
    df = pd.DataFrame({"text": ds["instruction"], "intent": ds["intent"], "category": ds["category"]})
    path = out_dir / "bitext.csv"
    df.to_csv(path, index=False)
    print(f"Bitext: {len(df)} rows, {df.intent.nunique()} intents -> {path}")
    return path


# Extra public intent datasets (training splits only): Hugging Face id, config, text column.
INTENT_CORPORA = {
    "banking77": ("PolyAI/banking77", None, "text"),
    "massive": ("mteb/MassiveIntentClassification", "en", "text"),  # mirror of AmazonScience/massive en-US
    "hwu64": ("DeepPavlov/hwu64", None, "utterance"),
}


def download_intent_corpora(out_dir: Path) -> Path:
    """Fetch the extra intent datasets into one file: text, intent ("<source>:<label>"), source."""
    from datasets import load_dataset

    frames = []
    for source, (hf_id, config, text_col) in INTENT_CORPORA.items():
        ds = load_dataset(hf_id, config, split="train")
        label = ds.features["label"]
        names = label.names if hasattr(label, "names") else None
        intents = [f"{source}:{names[y] if names else y}" for y in ds["label"]]
        frames.append(pd.DataFrame({"text": ds[text_col], "intent": intents, "source": source}))
    df = pd.concat(frames, ignore_index=True)
    path = out_dir / "intent_corpora.csv"
    df.to_csv(path, index=False)
    print(f"intent corpora: {df.groupby('source').size().to_dict()} -> {path}")
    return path


def download_clinc_oos(out_dir: Path) -> Path:
    """Fetch CLINC150 (data_full.json from the authors' GitHub) and keep the out-of-scope test set."""
    with urllib.request.urlopen(CLINC_URL, timeout=60) as response:
        data = json.load(response)
    df = pd.DataFrame(data["oos_test"], columns=["text", "intent"])
    path = out_dir / "clinc_oos_test.csv"
    df.to_csv(path, index=False)
    print(f"CLINC150 out-of-scope test: {len(df)} rows -> {path}")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="data/external")
    parser.add_argument("--skip-bitext", action="store_true")
    parser.add_argument("--skip-clinc", action="store_true")
    parser.add_argument("--skip-intent-corpora", action="store_true")
    args = parser.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not args.skip_clinc:
        download_clinc_oos(out_dir)
    if not args.skip_bitext:
        download_bitext(out_dir)
    if not args.skip_intent_corpora:
        download_intent_corpora(out_dir)


if __name__ == "__main__":
    main()
