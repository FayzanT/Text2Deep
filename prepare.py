"""Create the frozen dealership split and optionally fetch external evaluation/training data."""
import argparse
import hashlib
import json
import random
import urllib.request
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parent / "data"
BITEXT = "https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset/resolve/main/Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv"
CLINC = "https://raw.githubusercontent.com/clinc/oos-eval/master/data/data_full.json"


SLOTS = {
    "vehicle": ["Civic", "RAV4", "Forester", "Corolla"],
    "day": ["on Friday", "tomorrow", "next Tuesday", "this Saturday"],
    "channel": ["on Marketplace", "in your weekend flyer", "on Instagram", "on the used inventory page"],
    "colour": ["silver", "blue", "white", "black"],
    "unit": ["B42", "K710", "R905", "M18"],
    "amount": ["$18,500", "twenty grand", "$24k", "$31,000"],
    "person": ["my sister", "my dad", "my partner", "my neighbour"],
    "delay": ["ten minutes", "half an hour", "twenty minutes", "an hour"],
    "miles": ["180,000", "220k", "295000", "310,000"],
    "topic": ["the warranty", "the quote", "the inspection", "the listing"],
    "contact": ["my work phone", "this number", "our shared mobile", "my personal cell"]
}


def sections(name):
    result = {}
    for line in (DATA/name).read_text().splitlines():
        if line.startswith("["):
            label = line[1:-1]
            result[label] = []
        elif line.strip():
            result[label].append(line.split("|"))
    return result


def build():
    originals = sections("families.txt")
    patterns = sections("rewrite_patterns.txt")
    rng = random.Random(519)
    rows = []
    assert originals.keys() == patterns.keys()
    for label, families in originals.items():
        assert len(families) == len(patterns[label]) == 20
        order = list(range(20))
        rng.shuffle(order)
        for rank, idx in enumerate(order):
            split = "train" if rank < 14 else "val" if rank < 17 else "test"
            family = f"{label.replace(' ', '_')}-{idx:02}"
            slot, *templates = patterns[label][idx]
            assert len(templates) == 3 and all("*" in t for t in templates)
            variants = [families[idx]]
            for value in SLOTS[slot]:
                variants.append([t.replace("*", value) for t in templates])
            for instance, phrases in enumerate(variants):
                assert len(phrases)==3
                for wording, text in enumerate(phrases):
                    rows.append((text,label,family,f"{family}.{instance}",split,wording))
    df = pd.DataFrame(rows,columns=["text","intent","source_id","original_id","split","wording"])
    canonical = df.text.str.lower().str.replace(r"[^a-z0-9]+"," ",regex=True).str.strip()
    if canonical.duplicated().any():
        raise ValueError(df.loc[canonical.duplicated(False),["text","source_id"]].to_string())
    assert len(df)==3000 and df.original_id.nunique()==1000 and df.source_id.nunique()==200
    assert df.groupby("source_id").split.nunique().max()==1 and df.groupby("original_id").size().eq(3).all()
    assert df.groupby("intent").size().eq(300).all()
    assert df.split.value_counts().to_dict()=={"train":2100,"val":450,"test":450}
    df.to_csv(DATA/"dealer.csv",index=False,lineterminator="\n")

def fetch(url, path, expected_hash):
    if not path.exists():
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)
        if hashlib.sha256(tmp.read_bytes()).hexdigest() != expected_hash:
            tmp.unlink()
            raise ValueError(f"Downloaded {path.name} differs from the reference data.")
        tmp.replace(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected_hash:
        raise ValueError(f"Existing {path.name} differs from the reference data.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--external", action="store_true")
    args = ap.parse_args()
    build()
    if args.external:
        fetch(BITEXT, DATA / "bitext.csv", "6f81102b0100b97b8468eb04368033a23206bf1fde9d53500d5806ec1001a434")
        fetch(CLINC, DATA / "clinc.json", "36923c3705a59e08fe9c3883d8bc2dd966ef93e22cb78ac41171782a698d56e0")
