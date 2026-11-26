"""Fetch the pinned original HF checkpoint on a login node for offline training."""
import argparse
from pathlib import Path
import shutil
from urllib.request import urlopen

MODEL = "distilbert/distilbert-base-uncased"
REVISION = "12040accade4e8a0f71eabdb258fecc2e7e948be"

if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("destination",type=Path)
    dest = parser.parse_args().destination
    dest.mkdir(parents=True,exist_ok=True)
    for name in ["config.json","tokenizer.json","tokenizer_config.json","vocab.txt","model.safetensors"]:
        url = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}"
        path = dest/name
        tmp = dest/(name+".part")
        with urlopen(url,timeout=120) as response, tmp.open("wb") as out:
            shutil.copyfileobj(response,out)
        tmp.replace(path)
        print(name,flush=True)
