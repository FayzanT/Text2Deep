"""Run one experiment (one row of Table 2, one seed, one data fraction) and save its results.

Every run writes:
* results/runs/<run_id>.json        metrics, timings, sizes, training curves, the exact config used
* results/predictions/<run_id>.csv  test-set predictions (for confusion matrices and failure analysis)
* checkpoints/<run_id>/             trained weights + everything needed to reload them (predict.py)
"""

from __future__ import annotations

import hashlib
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from text2deep.baseline import build_tfidf_lr
from text2deep.data import EncodedSplit, load_bitext, load_clinc_oos, load_dealer, subsample_by_source
from text2deep.intents import ID2LABEL, INTENTS
from text2deep.metrics import classification_metrics, count_parameters, measure_latency_ms, oos_auroc, size_mb
from text2deep.models import build_scratch_model
from text2deep.preprocess import normalize
from text2deep.tokenizer import WordTokenizer
from text2deep.training import TrainConfig, predict_proba, train_classifier
from text2deep.utils import get_device, save_json, set_seed

SCRATCH_MODELS = {"transformer", "bilstm"}


def run_id_for(name: str, fraction: float, seed: int) -> str:
    return f"{name}__frac{fraction:g}__seed{seed}"


def _file_hash(path: str | Path) -> str:
    return hashlib.md5(Path(path).read_bytes()).hexdigest()[:8]


def _config_hash(obj) -> str:
    return hashlib.md5(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:8]


# --------------------------------------------------------------------------- evaluation helpers


def _evaluate_split(predict_probs_fn, df: pd.DataFrame, threshold: float) -> tuple[dict, np.ndarray]:
    probs = predict_probs_fn(df["norm"].tolist())
    return classification_metrics(df["label"].to_numpy(), probs, threshold), probs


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


def _full_evaluation(predict_probs_fn, data: dict, eval_cfg: dict) -> tuple[dict, np.ndarray]:
    """Test + val metrics and CLINC150 out-of-scope AUROC."""
    threshold = float(eval_cfg["confidence_threshold"])
    test_metrics, test_probs = _evaluate_split(predict_probs_fn, data["test"], threshold)
    val_metrics, _ = _evaluate_split(predict_probs_fn, data["val"], threshold)
    out = {
        "test": test_metrics,
        "val": {k: val_metrics[k] for k in ("accuracy", "macro_f1", "stop_recall")},
        "oos_auroc": None,
    }
    if data["oos"]:
        out["oos_auroc"] = oos_auroc(test_probs, predict_probs_fn(data["oos"]))
    return out, test_probs


def _latency(predict_one_fn, data: dict, eval_cfg: dict) -> dict:
    """Single-message CPU latency, including normalisation and tokenisation."""
    return measure_latency_ms(predict_one_fn, data["test"]["text"].tolist(), n=int(eval_cfg["latency_samples"]))


# --------------------------------------------------------------------------- baseline


def _run_tfidf(run: dict, seed: int, data: dict, config: dict, ckpt_dir: Path) -> tuple[dict, np.ndarray]:
    import joblib

    params = config["models"]["tfidf_lr"]
    pipe = build_tfidf_lr(C=float(params["C"]), use_char_ngrams=bool(params["use_char_ngrams"]), seed=seed)
    start = time.perf_counter()
    pipe.fit(data["train"]["norm"].tolist(), data["train"]["label"].to_numpy())
    train_seconds = time.perf_counter() - start

    def predict_probs(texts: list[str]) -> np.ndarray:
        probs = np.zeros((len(texts), len(INTENTS)))
        probs[:, pipe.classes_] = pipe.predict_proba(texts)
        return probs

    def predict_one(raw_text: str):
        return pipe.predict_proba([normalize(raw_text)])

    result, test_probs = _full_evaluation(predict_probs, data, config["evaluation"])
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


# --------------------------------------------------------------------------- neural models


def _neural_predictors(model, encode, device, batch_size: int):
    def predict_probs(texts: list[str]) -> np.ndarray:
        split = EncodedSplit.from_texts(texts, np.zeros(len(texts), dtype=int), encode)
        probs, _ = predict_proba(model, split.loader(batch_size, shuffle=False), device)
        return probs

    @torch.no_grad()
    def predict_one(raw_text: str):
        enc = encode([normalize(raw_text)])
        return model(enc["input_ids"], enc["attention_mask"]).softmax(-1)

    return predict_probs, predict_one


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

    predict_probs, _ = _neural_predictors(model, encode, device, 256)
    result, test_probs = _full_evaluation(predict_probs, data, config["evaluation"])
    # Latency is measured last, on CPU with batch size 1 (the model stays on CPU afterwards).
    model.to("cpu").eval()
    _, predict_one_cpu = _neural_predictors(model, encode, torch.device("cpu"), 1)
    result["latency_cpu"] = _latency(predict_one_cpu, data, config["evaluation"])
    result.update({"params": count_parameters(model), "train_seconds": train_seconds, "history": history,
                   "best_epoch": next(h["epoch"] for h in history if h["is_best"])})
    return result, test_probs


def _get_word_tokenizer(config: dict, dealer_train: pd.DataFrame, bitext: pd.DataFrame | None) -> WordTokenizer:
    """Build (or load the cached) vocabulary from dealer train text + Bitext text."""
    tok_cfg = config["tokenizer"]
    key = _config_hash({"tok": tok_cfg, "data": _file_hash(config["data"]["dealer_csv"]),
                        "bitext": bitext is not None, "n_bitext": 0 if bitext is None else len(bitext)})
    path = Path(config["paths"]["artifacts"]) / f"word_tokenizer_{key}.json"
    if path.exists():
        return WordTokenizer.load(path)
    texts = dealer_train["norm"].tolist() + ([] if bitext is None else bitext["norm"].tolist())
    tok = WordTokenizer.build(texts, max_vocab=int(tok_cfg["max_vocab"]), min_freq=int(tok_cfg["min_freq"]))
    path.parent.mkdir(parents=True, exist_ok=True)
    tok.save(path)
    return tok


def _pretrain_on_bitext(model_kind, model_kwargs, tok, bitext, config, seed, device, quick) -> tuple[dict, list, float]:
    """Stage 1 of Model A: train the scratch encoder on Bitext intents. Cached per (model, config, seed)."""
    pre_cfg = config["pretrain"]
    if quick:
        bitext = bitext.sample(n=min(3000, len(bitext)), random_state=seed)
    key = _config_hash({"model": model_kind, "kwargs": model_kwargs, "pre": pre_cfg, "vocab": len(tok),
                        "itos": _config_hash(tok.itos), "n": len(bitext), "quick": quick})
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
                                      train_cfg, device, log_prefix=f"[bitext-pretrain {model_kind} s{seed}] ")
    seconds = time.perf_counter() - start
    cache.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": state, "history": history, "seconds": seconds, "n_classes": n_classes}, cache)
    return state, history, seconds


def _run_scratch(run, seed, data, config, device, ckpt_dir, quick) -> tuple[dict, np.ndarray]:
    kind = run["model"]
    model_kwargs = dict(config["models"][kind])
    max_len = int(config["data"]["max_len"])
    # One shared vocabulary for all scratch runs (with or without the Bitext step), so the ablation
    # isolates the effect of pre-training rather than of a different vocabulary.
    bitext_for_vocab = data["bitext"] if config["tokenizer"].get("include_bitext", True) else None
    tok = _get_word_tokenizer(config, data["train_full"], bitext_for_vocab)
    encode = lambda texts: tok.batch_encode(texts, max_len)  # noqa: E731

    pretrain_history, pretrain_seconds = [], 0.0
    if run.get("pretrain_bitext"):
        if data["bitext"] is None:
            raise FileNotFoundError("Bitext not found. Run `python -m text2deep.download` first.")
        state, pretrain_history, pretrain_seconds = _pretrain_on_bitext(
            kind, model_kwargs, tok, data["bitext"], config, seed, device, quick)
        n_bitext = state["head.weight"].shape[0]
        model = build_scratch_model(kind, len(tok), n_bitext, max_len=max_len, **model_kwargs)
        model.load_state_dict(state)
        model.reset_head(len(INTENTS))  # new softmax head for the 10 dealer intents
    else:
        set_seed(seed)
        model = build_scratch_model(kind, len(tok), len(INTENTS), max_len=max_len, **model_kwargs)

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    tok.save(ckpt_dir / "tokenizer.json")
    meta = {"model": kind, "model_kwargs": model_kwargs, "vocab_size": len(tok)}
    result, test_probs = _train_and_evaluate(model, encode, run, seed, data, config, device, ckpt_dir, meta)
    result.update({"pretrain_history": pretrain_history, "pretrain_seconds": pretrain_seconds,
                   "test_unk_rate": tok.unk_rate(data["test"]["norm"].tolist()), "vocab_size": len(tok)})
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
                     ratios=tuple(data_cfg["split_ratios"]))
    return {
        "dealer": df,
        "bitext": load_bitext(data_cfg["external_dir"]),
        "oos": load_clinc_oos(data_cfg["external_dir"]),
    }


def run_experiment(config: dict, run: dict, seed: int, fraction: float, loaded: dict, quick: bool = False) -> dict:
    """Train and evaluate one model configuration; returns (and saves) the result dict."""
    set_seed(seed)
    device = get_device(config.get("device", "auto"))
    df = loaded["dealer"]
    train_full = df[df.split == "train"].reset_index(drop=True)
    data = {
        "train_full": train_full,
        "train": subsample_by_source(train_full, fraction, seed),
        "val": df[df.split == "val"].reset_index(drop=True),
        "test": df[df.split == "test"].reset_index(drop=True),
        "bitext": loaded["bitext"],
        "oos": loaded["oos"],
    }
    run_id = run_id_for(run["name"], fraction, seed)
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
    else:
        raise ValueError(f"unknown model type {run['model']}")

    results_dir = Path(config["paths"]["results"])
    _write_predictions(results_dir / "predictions" / f"{run_id}.csv", data["test"], test_probs)
    result.update({
        "run_id": run_id, "name": run["name"], "model": run["model"], "seed": seed, "fraction": fraction,
        "description": run.get("description", ""), "quick": quick, "device": str(device),
        "n_train": len(data["train"]), "n_val": len(data["val"]), "n_test": len(data["test"]),
        "n_oos": len(data["oos"] or []), "dealer_csv_md5": _file_hash(config["data"]["dealer_csv"]),
        "checkpoint_dir": str(ckpt_dir), "checkpoint_mb": size_mb(ckpt_dir),
        "run_config": run, "model_config": config["models"].get(run["model"], {}),
        "pretrain_config": config["pretrain"] if run.get("pretrain_bitext") else None,
        "torch_version": torch.__version__,
    })
    save_json(result, results_dir / "runs" / f"{run_id}.json")
    t = result["test"]
    print(f"=== {run_id}: test macro-F1 {t['macro_f1']:.4f} acc {t['accuracy']:.4f} STOP recall {t['stop_recall']:.3f}"
          f" OOS AUROC {result['oos_auroc'] if result['oos_auroc'] is None else round(result['oos_auroc'], 4)}"
          f" latency {result['latency_cpu']['median_ms']:.2f} ms")
    return result
