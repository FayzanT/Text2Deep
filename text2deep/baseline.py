"""Baseline: TF-IDF features + multinomial logistic regression (scikit-learn)."""

from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline


def build_tfidf_lr(C: float = 10.0, use_char_ngrams: bool = True, max_iter: int = 2000, seed: int = 0) -> Pipeline:
    """Word 1-2 gram TF-IDF (+ optional character 2-5 grams, which tolerate typos) -> logistic regression."""
    features = [("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, token_pattern=r"<[A-Z]+>|[a-z0-9']+",
                                         lowercase=False))]
    if use_char_ngrams:
        features.append(("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True,
                                                 lowercase=False)))
    return Pipeline([
        ("tfidf", FeatureUnion(features)),
        ("clf", LogisticRegression(C=C, max_iter=max_iter, random_state=seed)),
    ])
