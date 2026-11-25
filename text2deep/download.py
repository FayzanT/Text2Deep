"""Download the external datasets into ``data/external/``.

* Bitext Customer Support (≈27k messages, 27 intents) -> bitext.csv   (pre-training for Model A / BiLSTM)
* CLINC150 out-of-scope test queries (1,000)          -> clinc_oos_test.csv (out-of-scope AUROC)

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
    args = parser.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not args.skip_clinc:
        download_clinc_oos(out_dir)
    if not args.skip_bitext:
        download_bitext(out_dir)


if __name__ == "__main__":
    main()
