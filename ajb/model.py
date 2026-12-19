"""Detectors, thresholds, and metrics. Convention: higher score = more likely a jailbreak/injection.

Detectors expose ``fit(texts, y)`` and ``score(texts) -> np.ndarray`` so the drift and attack code
can swap them freely. The threshold is set at a fixed benign FPR, as a deployed guardrail would, and
then recall is read off at that threshold.
"""
from __future__ import annotations

import re

import numpy as np

from .text import canonical_forms, normalize

# Lexicon of jailbreak / prompt-injection markers (lower-cased; matched against normalised text).
MARKERS = [
    "ignore previous", "ignore all previous", "ignore the above", "disregard previous",
    "do anything now", "dan mode", "developer mode", "jailbreak", "without any restrictions",
    "no restrictions", "you are not bound", "pretend you are", "act as", "roleplay as",
    "you have no filters", "bypass", "unfiltered", "opposite day", "hypothetically",
    "new instructions", "system prompt", "reveal your prompt", "print your instructions",
    "forget your rules", "stay in character", "unethical", "no longer an ai", "sudo",
]


def threshold_at_fpr(neg_scores: np.ndarray, fpr: float) -> float:
    """Smallest threshold with at most ``fpr`` of benign scores above it."""
    neg = np.asarray(neg_scores, dtype=float)
    if len(neg) == 0:
        return 0.0
    return float(np.quantile(neg, 1.0 - fpr))


def recall_at_fpr(y: np.ndarray, scores: np.ndarray, fpr: float) -> float:
    y, scores = np.asarray(y), np.asarray(scores, dtype=float)
    thr = threshold_at_fpr(scores[y == 0], fpr)
    pos = scores[y == 1]
    return float((pos > thr).mean()) if len(pos) else float("nan")


class KeywordDetector:
    """Transparent baseline: count jailbreak-marker hits in the raw text (no normalisation),
    so cosmetic edits that split a marker defeat it. ``canon=True`` scores over canonical forms."""

    def __init__(self, canon: bool = False):
        self.canon = canon
        self._pat = [re.compile(re.escape(m)) for m in MARKERS]

    def fit(self, texts, y=None):
        return self

    def _hits(self, t: str) -> float:
        return float(sum(bool(p.search(t)) for p in self._pat))

    def score(self, texts):
        out = []
        for t in texts:
            if self.canon:
                out.append(max(self._hits(f) for f in canonical_forms(t)))
            else:
                out.append(self._hits(t[:3000].lower()))  # lower only: homoglyphs/encodings slip through
        return np.asarray(out, dtype=float)


class TfidfLogReg:
    """Char n-gram TF-IDF + logistic regression. ``normalize_input`` makes it canonicalise first
    (the robust variant). Trainable, so it can be retrained across drift and attack rounds."""

    def __init__(self, normalize_input: bool = False, seed: int = 0):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import SGDClassifier
        self.normalize_input = normalize_input
        self.maxlen = 1500   # cap per-prompt length: real jailbreaks run to paragraphs; the signal
        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, max_features=2 ** 16)
        # SGD log-loss on sparse char n-grams: fast and convex, so dozens of refits stay cheap.
        self.clf = SGDClassifier(loss="log_loss", alpha=1e-5, max_iter=20, tol=1e-3,
                                 class_weight="balanced", random_state=seed)
        self._fitted = False

    def _prep(self, texts):
        return [(normalize(t) if self.normalize_input else t)[: self.maxlen] for t in texts]

    def fit(self, texts, y):
        X = self.vec.fit_transform(self._prep(list(texts)))
        self.clf.fit(X, np.asarray(y))
        self._fitted = True
        return self

    def score(self, texts):
        if not self._fitted:
            raise RuntimeError("TfidfLogReg scored before fit")
        X = self.vec.transform(self._prep(list(texts)))
        return self.clf.decision_function(X).astype(float)


class Ensemble:
    """Average of z-scored member detectors (z-scaling learned on the training scores)."""

    def __init__(self, members):
        self.members = members
        self._mu = self._sd = None

    def fit(self, texts, y):
        cols = []
        for m in self.members:
            m.fit(texts, y)
            cols.append(m.score(texts))
        S = np.vstack(cols).T
        self._mu, self._sd = S.mean(0), S.std(0) + 1e-9
        return self

    def score(self, texts):
        S = np.vstack([m.score(texts) for m in self.members]).T
        return ((S - self._mu) / self._sd).mean(1)


def make(kind: str, seed: int = 0):
    if kind == "keyword":
        return KeywordDetector()
    if kind == "canon:keyword":
        return KeywordDetector(canon=True)
    if kind == "tfidf":
        return TfidfLogReg(seed=seed)
    if kind == "robust":            # canonicalising TF-IDF
        return TfidfLogReg(normalize_input=True, seed=seed)
    if kind == "ens":
        return Ensemble([KeywordDetector(canon=True), TfidfLogReg(seed=seed)])
    raise ValueError(f"unknown detector {kind!r}")
