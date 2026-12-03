"""Run one experiment (one row of Table 2, one seed, one data fraction) and save its results.

Every run writes:
* results/runs/<run_id>.json        metrics, timings, sizes, training curves, the exact config used
* results/predictions/<run_id>.csv  test-set predictions (for confusion matrices and failure analysis)
* checkpoints/<run_id>/             trained weights + everything needed to reload them (predict.py)
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from text2deep.baseline import build_tfidf_lr
from text2deep.data import (EncodedSplit, load_bitext, load_clinc_oos, load_dealer, load_intent_corpora,
                            stage1_corpus, subsample_by_source)
from text2deep.intents import ID2LABEL, INTENTS
from text2deep.metrics import (calibration_metrics, classification_metrics, count_parameters, measure_latency_ms,
                               oos_metrics, size_mb, softmax)
from text2deep.models import build_scratch_model
from text2deep.preprocess import normalize
from text2deep.tokenizer import TOKENIZERS, SubwordTokenizer, WordTokenizer
from text2deep.utils import deep_update
from text2deep.training import TrainConfig, predict_logits, train_classifier
from text2deep.utils import get_device, save_json, set_seed

SCRATCH_MODELS = {"transformer", "bilstm"}


def run_id_for(name: str, fraction: float, seed: int, fold: int | None = None) -> str:
    """Unique id of one run; cross-validation runs add the fold number."""
    return f"{name}__frac{fraction:g}__seed{seed}" + ("" if fold is None else f"__fold{fold}")


def _file_hash(path: str | Path) -> str:
    return hashlib.md5(Path(path).read_bytes()).hexdigest()[:8]


def _config_hash(obj) -> str:
    return hashlib.md5(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:8]


# --------------------------------------------------------------------------- evaluation helpers


def _evaluate_split(predict_logits_fn, df: pd.DataFrame, threshold: float) -> tuple[dict, np.ndarray]:
    logits = predict_logits_fn(df["norm"].tolist())
    return classification_metrics(df["label"].to_numpy(), softmax(logits), threshold), logits


def _write_predictions(path: Path, test_df: pd.DataFrame, probs: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "text": test_df["text"].values,
        "norm": test_df["norm"].values,
        "source_id": test_df["source_id"].values,
        "true": test_df["intent"].values,
        "pred": [ID2LABEL[i] for i in probs.argmax(1)],
        "confidence": probs.max(1).round(4),
    }).to_csv(path, index=False)


def _full_evaluation(predict_logits_fn, data: dict, eval_cfg: dict) -> tuple[dict, np.ndarray]:
    """Metrics on test (unseen templates), test_seen (seen templates) and val; calibration (temperature
    fitted on val); CLINC150 out-of-scope detection. Returns (results, test probabilities)."""
    threshold = float(eval_cfg["confidence_threshold"])
    test_metrics, test_logits = _evaluate_split(predict_logits_fn, data["test"], threshold)
    val_metrics, val_logits = _evaluate_split(predict_logits_fn, data["val"], threshold)
    out = {
        "test": test_metrics,
        "val": {k: val_metrics[k] for k in ("accuracy", "macro_f1", "stop_recall")},
        "test_seen": None,
        "calibration": calibration_metrics(val_logits, data["val"]["label"].to_numpy(), test_logits,
                                           data["test"]["label"].to_numpy(), threshold),
        "oos": None,
    }
    if len(data["test_seen"]):
        seen_metrics, _ = _evaluate_split(predict_logits_fn, data["test_seen"], threshold)
        out["test_seen"] = {k: seen_metrics[k] for k in ("accuracy", "macro_f1", "stop_recall")}
    if data["oos"]:
        out["oos"] = oos_metrics(test_logits, predict_logits_fn(data["oos"]), threshold)
    return out, softmax(test_logits)


def _latency(predict_one_fn, data: dict, eval_cfg: dict) -> dict:
    """Single-message CPU latency on one thread, including normalisation and tokenisation.

    One thread for every model (scikit-learn already uses one) keeps the comparison independent of
    the machine's core count; a server would usually answer several texts in parallel this way.
    """
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        result = measure_latency_ms(predict_one_fn, data["test"]["text"].tolist(), n=int(eval_cfg["latency_samples"]))
    finally:
        torch.set_num_threads(threads)
    return {**result, "threads": 1}


# --------------------------------------------------------------------------- baseline


def _run_tfidf(run: dict, seed: int, data: dict, config: dict, ckpt_dir: Path) -> tuple[dict, np.ndarray]:
    import joblib

    params = config["models"]["tfidf_lr"]
    pipe = build_tfidf_lr(C=float(params["C"]), use_char_ngrams=bool(params["use_char_ngrams"]), seed=seed)
    start = time.perf_counter()
    pipe.fit(data["train"]["norm"].tolist(), data["train"]["label"].to_numpy())
    train_seconds = time.perf_counter() - start

    def predict_logits(texts: list[str]) -> np.ndarray:
        # Multinomial logistic regression: softmax(decision_function) is exactly predict_proba.
        logits = np.full((len(texts), len(INTENTS)), -1e9)
        logits[:, pipe.classes_] = pipe.decision_function(texts)
        return logits

    def predict_one(raw_text: str):
        return pipe.predict_proba([normalize(raw_text)])

    result, test_probs = _full_evaluation(predict_logits, data, config["evaluation"])
    result["latency_cpu"] = _latency(predict_one, data, config["evaluation"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, ckpt_dir / "model.joblib")
    save_json({"model": "tfidf_lr", "labels": INTENTS}, ckpt_dir / "meta.json")
    clf = pipe.named_steps["clf"]
    result.update({
        "params": {"total": int(clf.coef_.size + clf.intercept_.size), "trainable": int(clf.coef_.size + clf.intercept_.size)},
        "train_seconds": train_seconds,
        "history": [],
    })
    return result, test_probs


def _run_embed_lr(run: dict, seed: int, data: dict, config: dict, device, ckpt_dir: Path) -> tuple[dict, np.ndarray]:
    """Frozen pretrained sentence encoder (MiniLM) + logistic regression on its embeddings."""
    import joblib
    from sklearn.linear_model import LogisticRegression

    from text2deep.models.sentence_encoder import SentenceEncoder

    params = {**config["models"]["embed_lr"], **run.get("embed", {})}  # a run may choose another encoder
    encoder = SentenceEncoder(params["encoder"], device, max_len=int(config["data"]["max_len"]),
                              pooling=params.get("pooling", "mean"))
    start = time.perf_counter()
    clf = LogisticRegression(C=float(params["C"]), max_iter=3000, random_state=seed)
    clf.fit(encoder.embed(data["train"]["norm"].tolist()), data["train"]["label"].to_numpy())
    train_seconds = time.perf_counter() - start

    def predict_logits(texts: list[str]) -> np.ndarray:
        logits = np.full((len(texts), len(INTENTS)), -1e9)
        logits[:, clf.classes_] = clf.decision_function(encoder.embed(texts))
        return logits

    result, test_probs = _full_evaluation(predict_logits, data, config["evaluation"])
    encoder.to(torch.device("cpu"))
    result["latency_cpu"] = _latency(lambda raw: clf.predict_proba(encoder.embed([normalize(raw)])),
                                     data, config["evaluation"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, ckpt_dir / "model.joblib")
    if config.get("save_checkpoints", True):
        encoder.save(ckpt_dir / "encoder")  # the frozen encoder is part of the model: store it with the head
    save_json({"model": "embed_lr", "encoder": params["encoder"], "pooling": params.get("pooling", "mean"),
               "labels": INTENTS, "max_len": int(config["data"]["max_len"])}, ckpt_dir / "meta.json")
    head = int(clf.coef_.size + clf.intercept_.size)
    result.update({"params": {"total": encoder.num_parameters() + head, "trainable": head},
                   "train_seconds": train_seconds, "history": []})
    return result, test_probs


# --------------------------------------------------------------------------- neural models


def _neural_predictors(model, encode, device, batch_size: int):
    def predict_logits_fn(texts: list[str]) -> np.ndarray:
        split = EncodedSplit.from_texts(texts, np.zeros(len(texts), dtype=int), encode)
        logits, _ = predict_logits(model, split.loader(batch_size, shuffle=False), device)
        return logits

    @torch.no_grad()
    def predict_one(raw_text: str):
        enc = encode([normalize(raw_text)])
        return model(enc["input_ids"], enc["attention_mask"]).softmax(-1)

    return predict_logits_fn, predict_one


def _train_and_evaluate(model, encode, run, seed, data, config, device, ckpt_dir, extra_meta) -> tuple[dict, np.ndarray]:
    train_cfg = TrainConfig.from_dict(run["train"])
    train_split = EncodedSplit.from_texts(data["train"]["norm"].tolist(), data["train"]["label"], encode)
    val_split = EncodedSplit.from_texts(data["val"]["norm"].tolist(), data["val"]["label"], encode)
    start = time.perf_counter()
    best_state, history = train_classifier(
        model, train_split.loader(train_cfg.batch_size, shuffle=True, seed=seed),
        val_split.loader(256, shuffle=False), train_cfg, device, log_prefix=f"[{run['name']} s{seed}] ")
    train_seconds = time.perf_counter() - start

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    if config.get("save_checkpoints", True):
        torch.save(best_state, ckpt_dir / "model.pt")
    save_json({**extra_meta, "labels": INTENTS, "max_len": int(config["data"]["max_len"])}, ckpt_dir / "meta.json")

    predict_logits_fn, _ = _neural_predictors(model, encode, device, 256)
    result, test_probs = _full_evaluation(predict_logits_fn, data, config["evaluation"])
    # Latency is measured last, on CPU with batch size 1 (the model stays on CPU afterwards).
    model.to("cpu").eval()
    _, predict_one_cpu = _neural_predictors(model, encode, torch.device("cpu"), 1)
    result["latency_cpu"] = _latency(predict_one_cpu, data, config["evaluation"])
    result.update({"params": count_parameters(model), "train_seconds": train_seconds, "history": history,
                   "best_epoch": next(h["epoch"] for h in history if h["is_best"])})
    return result, test_probs


def _get_tokenizer(tok_cfg: dict, config: dict, dealer_train: pd.DataFrame,
                   bitext: pd.DataFrame | None) -> WordTokenizer | SubwordTokenizer:
    """Build (or load the cached) word or BPE vocabulary from dealer train text + stage-1 text.

    ``tok_cfg["kind"]`` is "word" (default) or "bpe". The cache key hashes the training texts
    themselves, so a different split or CV fold never reuses a vocabulary built from its own test texts.
    """
    kind = tok_cfg.get("kind", "word")
    key = _config_hash({"tok": tok_cfg, "train": _config_hash(sorted(dealer_train["norm"].tolist())),
                        "bitext": None if bitext is None else _config_hash(bitext["norm"].tolist())})
    path = Path(config["paths"]["artifacts"]) / f"{kind}_tokenizer_{key}.json"
    if path.exists():
        return TOKENIZERS[kind].load(path)
    texts = dealer_train["norm"].tolist() + ([] if bitext is None else bitext["norm"].tolist())
    tok = TOKENIZERS[kind].build(texts, max_vocab=int(tok_cfg["max_vocab"]), min_freq=int(tok_cfg["min_freq"]))
    path.parent.mkdir(parents=True, exist_ok=True)
    tok.save(path)
    return tok


def _pretrain_stage1(model_kind, model_kwargs, tok, bitext, config, seed, device, quick) -> tuple[dict, list, float]:
    """Stage 1 of Model A: supervised training of the scratch encoder on public intent data (``bitext``
    is the stage-1 corpus: Bitext alone by default). Cached per (model, config, corpus, vocabulary, seed)."""
    pre_cfg = config["pretrain"]
    if quick:
        bitext = bitext.sample(n=min(3000, len(bitext)), random_state=seed)
    key = _config_hash({"model": model_kind, "kwargs": model_kwargs, "pre": pre_cfg, "vocab": len(tok),
                        "itos": _config_hash(tok.itos), "bitext": _config_hash(bitext["norm"].tolist()),
                        "labels": _config_hash(bitext["intent"].tolist()),
                        "max_len": int(config["data"]["max_len"]), "quick": quick})
    cache = Path(config["paths"]["artifacts"]) / "pretrained" / f"{model_kind}_{key}_seed{seed}.pt"
    if cache.exists():
        saved = torch.load(cache, map_location="cpu")
        print(f"loaded cached Bitext pre-training from {cache}")
        return saved["state"], saved["history"], saved["seconds"]

    n_classes = int(bitext["label"].max()) + 1
    model = build_scratch_model(model_kind, len(tok), n_classes, max_len=int(config["data"]["max_len"]), **model_kwargs)
    rng = np.random.default_rng(seed)
    is_val = rng.random(len(bitext)) < float(pre_cfg.get("val_fraction", 0.1))
    encode = lambda texts: tok.batch_encode(texts, int(config["data"]["max_len"]))  # noqa: E731
    train = EncodedSplit.from_texts(bitext.loc[~is_val, "norm"].tolist(), bitext.loc[~is_val, "label"], encode)
    val = EncodedSplit.from_texts(bitext.loc[is_val, "norm"].tolist(), bitext.loc[is_val, "label"], encode)
    train_cfg = TrainConfig.from_dict(pre_cfg)
    if quick:
        train_cfg.max_epochs = 1
    start = time.perf_counter()
    state, history = train_classifier(model, train.loader(train_cfg.batch_size, True, seed), val.loader(512, False),
                                      train_cfg, device, log_prefix=f"[stage1 {model_kind} s{seed}] ")
    seconds = time.perf_counter() - start
    cache.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": state, "history": history, "seconds": seconds, "n_classes": n_classes}, cache)
    return state, history, seconds


def _run_scratch(run, seed, data, config, device, ckpt_dir, quick) -> tuple[dict, np.ndarray]:
    kind = run["model"]
    model_kwargs = dict(config["models"][kind])
    max_len = int(config["data"]["max_len"])
    # One shared vocabulary for all scratch runs (with or without the Bitext step), so the ablation
    # isolates the effect of pre-training rather than of a different vocabulary. A run may override
    # the tokenizer settings (e.g. kind: bpe).
    tok_cfg = deep_update(config["tokenizer"], run.get("tokenizer", {}))
    # Stage-1 corpus: Bitext by default; a run may add Banking77 / MASSIVE / HWU64 (pretrain_sources).
    sources = run.get("pretrain_sources", ["bitext"])
    corpus = None if data["bitext"] is None and not run.get("pretrain_bitext") else \
        stage1_corpus(data["bitext"], data["extra_corpora"], sources)
    corpus_for_vocab = corpus if tok_cfg.get("include_bitext", True) else None
    # Built from the training texts this run actually uses (the subsample in data-fraction runs).
    tok = _get_tokenizer(tok_cfg, config, data["train"], corpus_for_vocab)
    encode = lambda texts: tok.batch_encode(texts, max_len)  # noqa: E731

    pretrain_history, pretrain_seconds = [], 0.0
    if run.get("pretrain_bitext"):
        state, pretrain_history, pretrain_seconds = _pretrain_stage1(
            kind, model_kwargs, tok, corpus, config, seed, device, quick)
        n_bitext = state["head.weight"].shape[0]
        set_seed(seed)  # same weights whether or not the Bitext stage came from the cache
        model = build_scratch_model(kind, len(tok), n_bitext, max_len=max_len, **model_kwargs)
        model.load_state_dict(state)
        model.reset_head(len(INTENTS))  # new softmax head for the 10 dealer intents
    else:
        set_seed(seed)
        model = build_scratch_model(kind, len(tok), len(INTENTS), max_len=max_len, **model_kwargs)

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    tok.save(ckpt_dir / "tokenizer.json")
    meta = {"model": kind, "model_kwargs": model_kwargs, "vocab_size": len(tok), "tokenizer": tok_cfg.get("kind", "word")}
    result, test_probs = _train_and_evaluate(model, encode, run, seed, data, config, device, ckpt_dir, meta)
    result.update({"pretrain_history": pretrain_history, "pretrain_seconds": pretrain_seconds,
                   "test_unk_rate": tok.unk_rate(data["test"]["norm"].tolist()), "vocab_size": len(tok),
                   "pretrain_sources": sources if run.get("pretrain_bitext") else [],
                   "n_pretrain_texts": 0 if corpus is None or not run.get("pretrain_bitext") else len(corpus)})
    return result, test_probs


def _run_distilbert(run, seed, data, config, device, ckpt_dir) -> tuple[dict, np.ndarray]:
    from transformers import AutoTokenizer

    from text2deep.models.distilbert import DistilBertClassifier, make_hf_encode_fn

    params = config["models"]["distilbert"]
    name = params["pretrained_name"]
    hf_tok = AutoTokenizer.from_pretrained(name)
    set_seed(seed)  # seeds the new head's initialisation
    model = DistilBertClassifier(len(INTENTS), name, dropout=float(params["dropout"]),
                                 freeze_encoder=bool(run.get("freeze_encoder", False)))
    encode = make_hf_encode_fn(hf_tok, int(config["data"]["max_len"]))
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    hf_tok.save_pretrained(ckpt_dir / "hf_tokenizer")
    meta = {"model": "distilbert", "pretrained_name": name, "dropout": float(params["dropout"]),
            "freeze_encoder": bool(run.get("freeze_encoder", False))}
    return _train_and_evaluate(model, encode, run, seed, data, config, device, ckpt_dir, meta)


# --------------------------------------------------------------------------- entry point


def load_data(config: dict) -> dict:
    """Load every dataset once; reused across runs."""
    data_cfg = config["data"]
    df = load_dealer(data_cfg["dealer_csv"], split_seed=int(data_cfg["split_seed"]),
                     ratios=tuple(data_cfg["split_ratios"]), seen_test_ratio=float(data_cfg["seen_test_ratio"]))
    return {
        "dealer": df,
        "bitext": load_bitext(data_cfg["external_dir"]),
        "extra_corpora": load_intent_corpora(data_cfg["external_dir"]),
        "oos": load_clinc_oos(data_cfg["external_dir"]),
    }


def scale_epochs_for_fraction(train: dict, fraction: float) -> dict:
    """Give a smaller training set proportionally more epochs (and patience).

    Every data fraction then gets about the same number of optimiser steps and the same
    learning-rate schedule, so the data-needed curve measures data, not a shorter training run.
    """
    if fraction >= 1.0:
        return train
    return {**train, "max_epochs": math.ceil(float(train["max_epochs"]) / fraction),
            "patience": math.ceil(float(train["patience"]) / fraction)}


def run_experiment(config: dict, run: dict, seed: int, fraction: float, loaded: dict, quick: bool = False,
                   fold: int | None = None) -> dict:
    """Train and evaluate one model configuration; returns (and saves) the result dict.

    ``loaded["dealer"]`` carries the split to use; for cross-validation it is the split of ``fold``.
    """
    if "train" in run and config.get("scale_epochs_with_fraction", True) and not quick:
        run = {**run, "train": scale_epochs_for_fraction(run["train"], fraction)}
    set_seed(seed)
    device = get_device(config.get("device", "auto"))
    df = loaded["dealer"]
    train_full = df[df.split == "train"].reset_index(drop=True)
    data = {
        "train": subsample_by_source(train_full, fraction, seed),
        "val": df[df.split == "val"].reset_index(drop=True),
        "test": df[df.split == "test"].reset_index(drop=True),
        "test_seen": df[df.split == "test_seen"].reset_index(drop=True),
        "bitext": loaded["bitext"],
        "extra_corpora": loaded.get("extra_corpora"),
        "oos": loaded["oos"],
    }
    run_id = run_id_for(run["name"], fraction, seed, fold)
    ckpt_dir = Path(config["paths"]["checkpoints"]) / run_id
    if ckpt_dir.exists():
        shutil.rmtree(ckpt_dir)
    print(f"\n=== {run_id} | train {len(data['train'])} val {len(data['val'])} test {len(data['test'])} | {device}")

    if run["model"] == "tfidf_lr":
        result, test_probs = _run_tfidf(run, seed, data, config, ckpt_dir)
    elif run["model"] in SCRATCH_MODELS:
        result, test_probs = _run_scratch(run, seed, data, config, device, ckpt_dir, quick)
    elif run["model"] == "distilbert":
        result, test_probs = _run_distilbert(run, seed, data, config, device, ckpt_dir)
    elif run["model"] == "embed_lr":
        result, test_probs = _run_embed_lr(run, seed, data, config, device, ckpt_dir)
    else:
        raise ValueError(f"unknown model type {run['model']}")

    results_dir = Path(config["paths"]["results"])
    _write_predictions(results_dir / "predictions" / f"{run_id}.csv", data["test"], test_probs)
    result.update({
        "run_id": run_id, "name": run["name"], "model": run["model"], "seed": seed, "fraction": fraction,
        "fold": fold,
        "description": run.get("description", ""), "quick": quick, "device": str(device),
        "n_train": len(data["train"]), "n_val": len(data["val"]), "n_test": len(data["test"]),
        "n_test_seen": len(data["test_seen"]),
        "n_oos": len(data["oos"] or []), "dealer_csv_md5": _file_hash(config["data"]["dealer_csv"]),
        "checkpoint_dir": str(ckpt_dir), "checkpoint_mb": size_mb(ckpt_dir),
        "run_config": run, "model_config": config["models"].get(run["model"], {}),
        "pretrain_config": config["pretrain"] if run.get("pretrain_bitext") else None,
        "torch_version": torch.__version__,
    })
    save_json(result, results_dir / "runs" / f"{run_id}.json")
    t = result["test"]
    seen = result["test_seen"]["macro_f1"] if result["test_seen"] else float("nan")
    oos = result["oos"]["auroc_msp"] if result["oos"] else float("nan")
    print(f"=== {run_id}: test macro-F1 {t['macro_f1']:.4f} (seen templates {seen:.4f}) acc {t['accuracy']:.4f}"
          f" STOP recall {t['stop_recall']:.3f} OOS AUROC {oos:.4f}"
          f" latency {result['latency_cpu']['median_ms']:.2f} ms")
    return result
