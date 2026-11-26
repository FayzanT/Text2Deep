"""Fit one intent classifier and export its checkpoint, metrics, curves and predictions."""
import argparse
import hashlib
import atexit
from collections import Counter
import json
from pathlib import Path
import random
import re
import time

from filelock import FileLock, Timeout
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, recall_score, roc_auc_score
from sklearn.pipeline import make_pipeline
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
MODEL_ID = "distilbert/distilbert-base-uncased"
REVISION = "12040accade4e8a0f71eabdb258fecc2e7e948be"


def normalize(text):
    """Mask structured identifiers before lowercasing. Dealer samples have no actual names."""
    text = re.sub(r'\b[A-HJ-NPR-Z0-9]{17}\b', ' VINID ', text, flags=re.I)
    text = re.sub(r'(?<!\w)(?:\+?1[-. ]?)?\(?\d{3}\)?[-. ]?\d{3}[-. ]?\d{4}\b', ' PHONEID ', text)
    return re.sub(r'\$\s*\d[\d,.]*', ' PRICEID ', text).lower().strip()


def tokens(text):
    return re.findall(r"[a-z]+|\d+|[^\w\s]", text)[:48] or ["<unk>"]


class Rows(Dataset):
    def __init__(self, texts, labels, vocab, tokenizer):
        if tokenizer is None:
            self.ids = [[vocab.get(w, 1) for w in tokens(t)] for t in texts]
        else:
            self.ids = tokenizer(list(texts), truncation=True, max_length=48)["input_ids"]
        self.labels = list(labels)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        return self.ids[i], self.labels[i]


def pad(batch):
    ids, labels = zip(*batch)
    ids = nn.utils.rnn.pad_sequence([torch.tensor(x) for x in ids], batch_first=True)
    return ids, torch.tensor(labels)


class Encoder(nn.Module):
    """Random embedding + positional embedding + Transformer or bidirectional LSTM."""
    def __init__(self, vocab_size, classes, kind):
        super().__init__()
        self.kind = kind
        d = 224
        self.embedding = nn.Embedding(vocab_size, d, padding_idx=0)
        if kind == "bilstm":
            self.body = nn.LSTM(d, 176, num_layers=3, dropout=.1, bidirectional=True, batch_first=True)
            width = 352
        else:
            self.position = nn.Embedding(48, d)
            layer = nn.TransformerEncoderLayer(d, 4, 4*d, .1, batch_first=True, activation="gelu")
            self.body = nn.TransformerEncoder(layer, 4, enable_nested_tensor=False)
            # Independently initialize the cloned layer matrices.
            for block in self.body.layers:
                for p in block.parameters():
                    if p.dim() > 1:
                        nn.init.xavier_uniform_(p)
            width = d
        self.head = nn.Linear(width, classes)

    def forward(self, ids):
        mask = ids.ne(0)
        x = self.embedding(ids)
        if self.kind == "bilstm":
            packed = nn.utils.rnn.pack_padded_sequence(x, mask.sum(1).cpu(), batch_first=True, enforce_sorted=False)
            x, _ = self.body(packed)
            x, _ = nn.utils.rnn.pad_packed_sequence(x, batch_first=True)
        else:
            x = self.body(x + self.position(torch.arange(ids.size(1), device=ids.device)),
                          src_key_padding_mask=~mask)
        return self.head((x * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True))


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("model", choices=["baseline","scratch","bitext","bilstm","distilbert","frozen"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--fraction", type=float, choices=[.1,.25,.5,1.], default=1.)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--pretrained", default=MODEL_ID, help="HF ID or local checkpoint directory")
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--output", type=Path, default=ROOT/"runs")
    a = ap.parse_args()
    if a.device == "cuda" and not torch.cuda.is_available():
        ap.error("CUDA is unavailable in this PyTorch installation. Use --device cpu.")
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    random.seed(a.seed)
    out = a.output / f"{a.model}_s{a.seed}_f{a.fraction:g}"
    out.mkdir(parents=True, exist_ok=True)
    lock = FileLock(out/".training.lock")
    try:
        lock.acquire(timeout=0)
    except Timeout:
        lock.acquire()
        if (out/"metrics.json").exists():
            lock.release()
            return
    atexit.register(lock.release)
    (out/"metrics.json").unlink(missing_ok=True)

    df = pd.read_csv(DATA/"dealer.csv")
    classes = sorted(df.intent.unique())
    code = {label:i for i,label in enumerate(classes)}
    df["y"] = df.intent.map(code)
    df["clean"] = df.text.map(normalize)
    tr, va, te = [df[df.split == s].copy() for s in ["train","val","test"]]
    assert not (set(tr.source_id) & set(va.source_id) or set(tr.source_id) & set(te.source_id) or set(va.source_id) & set(te.source_id))
    # Nested, stratified source-family subsets; held-out rows are identical for every run.
    groups = []
    for _, rows in tr.groupby("intent"):
        ids = sorted(rows.source_id.unique())
        random.Random(519).shuffle(ids)
        groups.append(ids)
    # Interleave labels before taking a prefix; balances partial levels and gives
    # exactly 14, 35, 70, or 140 train families in this corpus.
    schedule = [source for level in zip(*groups, strict=True) for source in level]
    chosen = schedule[:round(len(schedule) * a.fraction)]
    tr = tr[tr.source_id.isin(chosen)]
    path = DATA/"clinc.json"
    oos = []
    if path.exists():
        oos = [normalize(t) for t,_ in json.loads(path.read_text())["oos_test"]]
    is_distil = a.model in ("distilbert","frozen")
    epochs = a.epochs or (3 if is_distil else 12)
    cfg = dict(vars(a), dataset_sha256=hashlib.sha256((DATA/"dealer.csv").read_bytes()).hexdigest(), output=str(a.output), classes=classes, train_rows=len(tr), train_families=len(chosen),
               max_tokens=48, effective_epochs=epochs, hardware=(torch.cuda.get_device_name() if a.device.startswith("cuda") else "CPU"))
    history = []
    def save_config():
        (out/"config.json").write_text(json.dumps(cfg,indent=2))
    if a.model == "baseline":
        estimator = make_pipeline(TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True), LogisticRegression(max_iter=1000,random_state=a.seed))
        start = time.perf_counter()
        estimator.fit(tr.clean,tr.y)
        seconds = time.perf_counter()-start
        weights = estimator[-1]
        total = trainable = weights.coef_.size + weights.intercept_.size
        ckpt = out/"model.joblib"
        joblib.dump(estimator,ckpt)
        def predict(texts):
            return estimator.predict_proba(texts)
    else:
        transfer = a.model in ("bitext","bilstm")
        if transfer and not (DATA/"bitext.csv").is_file():
            ap.error("Bitext is missing. Run python prepare.py --external first.")
        pre = pd.read_csv(DATA/"bitext.csv") if transfer else None
        pre_labels = sorted(pre.intent.unique()) if transfer else []
        vocab = {}
        tokenizer = None
        if is_distil:
            from transformers import AutoTokenizer, AutoModelForSequenceClassification
            opts = {} if Path(a.pretrained).is_dir() else {"revision":REVISION}
            tokenizer = AutoTokenizer.from_pretrained(a.pretrained, **opts)
            model = AutoModelForSequenceClassification.from_pretrained(a.pretrained,num_labels=len(classes), **opts)
            if a.model == "frozen":
                model.distilbert.requires_grad_(False)
            tokenizer.save_pretrained(out/"tokenizer")
            model.config.save_pretrained(out/"tokenizer")
        else:
            corpus = list(tr.clean)
            if transfer:
                corpus += pre.instruction.map(normalize).tolist()
            counter = Counter(w for t in corpus for w in tokens(t))
            vocab = {w:i+2 for i,w in enumerate(sorted(counter))}
            (out/"vocab.json").write_text(json.dumps(vocab))
            model = Encoder(len(vocab)+2,len(pre_labels) if transfer else len(classes),a.model)
        model.to(a.device)
        def loader(texts, ys, shuffle=False):
            return DataLoader(Rows(texts,ys,vocab,tokenizer),batch_size=a.batch,shuffle=shuffle,collate_fn=pad)
        def logits(ids):
            if is_distil:
                return model(input_ids=ids,attention_mask=ids.ne(0)).logits
            return model(ids)
        loss_fn = nn.CrossEntropyLoss()
        def epoch(data, opt=None):
            model.train(opt is not None)
            if a.model == "frozen":
                model.distilbert.eval()
            loss_sum, n, probs = 0.,0,[]
            with torch.set_grad_enabled(opt is not None):
                for ids, y in data:
                    ids,y = ids.to(a.device),y.to(a.device)
                    scores = logits(ids)
                    loss = loss_fn(scores,y)
                    if opt is not None:
                        opt.zero_grad()
                        loss.backward()
                        nn.utils.clip_grad_norm_(model.parameters(),1.)
                        opt.step()
                    else:
                        probs.append(scores.detach().softmax(1).cpu().numpy())
                    loss_sum += loss.item()*len(y)
                    n += len(y)
            return loss_sum/n, np.concatenate(probs) if probs else None
        training = loader(tr.clean,tr.y,True)
        validation = loader(va.clean,va.y)
        start = time.perf_counter()
        if transfer:
            predata = loader(pre.instruction.map(normalize),pre.intent.map(dict(zip(pre_labels,range(len(pre_labels))))),True)
            epoch(predata,torch.optim.AdamW(model.parameters(),lr=.0004))
            model.head = nn.Linear(model.head.in_features,len(classes)).to(a.device)
        cfg["dealer_lr"] = .001 if a.model == "frozen" else .00002 if is_distil else .0004
        opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=cfg["dealer_lr"])
        ckpt = out/"model.pt"
        best, stale = -1, 0
        for i in range(epochs):
            loss,_ = epoch(training,opt)
            vloss,p = epoch(validation)
            score = f1_score(va.y,p.argmax(1),average="macro")
            history.append(dict(epoch=i+1,train_loss=loss,val_loss=vloss,val_macro_f1=score))
            print(a.model,i+1,round(loss,4),round(score,4),flush=True)
            if score > best:
                best, stale = score,0
                cfg["best_epoch"] = i+1
                torch.save({k:v.detach().cpu().half() if v.is_floating_point() else v.cpu() for k,v in model.state_dict().items()},ckpt)
            else:
                stale += 1
                if stale == 3:
                    break
        seconds = time.perf_counter()-start
        model.load_state_dict(torch.load(ckpt,map_location="cpu",weights_only=True))
        total = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        pd.DataFrame(history).to_csv(out/"history.csv",index=False)
        def predict(texts):
            return epoch(loader(texts,[0]*len(texts)))[1]
    save_config()
    p = predict(te.clean.tolist())
    yhat = p.argmax(1)
    stop = code["stop texting"]
    estimates = te[["text","intent","source_id","original_id","wording"]].copy()
    estimates["prediction"] = [classes[i] for i in yhat]
    estimates["confidence"] = p.max(1)
    estimates.to_csv(out/"predictions.csv",index=False)
    # Warm-up then measure batch-one end-to-end prediction on identical raw inputs.
    def one(t):
        predict([normalize(t)])
    one(te.text.iloc[0])
    elapsed = []
    for t in te.text.sample(30,random_state=519):
        tick = time.perf_counter()
        one(t)
        elapsed.append((time.perf_counter()-tick)*1000)
    metrics = dict(model=a.model,seed=a.seed,fraction=a.fraction,train_rows=len(tr),train_families=len(chosen),
                   macro_f1=f1_score(te.y,yhat,average="macro"),accuracy=accuracy_score(te.y,yhat),
                   optout_recall=recall_score(te.y==stop,yhat==stop),optout_caught=int(((te.y==stop)&(yhat==stop)).sum()),
                   optout_total=int((te.y==stop).sum()),params=int(total),trainable=int(trainable),
                   training_sec=seconds,median_ms=np.median(elapsed),checkpoint_mb=ckpt.stat().st_size/1e6)
    if oos:
        q = predict(oos)
        metrics["oos_auroc"] = roc_auc_score([0]*len(p)+[1]*len(q),np.r_[1-p.max(1),1-q.max(1)])
    pending = out/"metrics.pending"
    pending.write_text(json.dumps(metrics,indent=2))
    pending.replace(out/"metrics.json")
    print(metrics,flush=True)


if __name__ == "__main__":
    main()
