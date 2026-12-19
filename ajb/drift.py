"""Temporal drift: does a detector hold up as jailbreaks evolve month to month?

A frozen detector is trained once on the earliest months and tested on every later month; a retrained
detector re-fits on a sliding window before each test month. Thresholds are fixed at ``FPR`` on
held-out benign from the training window, as a deployed guardrail would, and recall is read at that
threshold. Also a cross-source transfer check when more than one jailbreak source is present.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import model
from .config import FPR, RESULTS, SEED
from .labels import load

DETECTORS = ["keyword", "canon:keyword", "tfidf", "robust", "ens"]
WARMUP, WINDOW = 3, 3


def schedule(months: list[str], regime: str) -> list[tuple[list[str], list[str]]]:
    months = sorted(months)
    out = []
    if regime == "frozen":
        tr = months[:WARMUP]
        for te in months[WARMUP:]:
            out.append((tr, [te]))
    elif regime == "retrained":
        for i in range(WARMUP, len(months)):
            out.append((months[max(0, i - WINDOW):i], [months[i]]))
    for trm, tem in out:
        assert max(trm) < min(tem)
    return out


def _fit_cached(cache, kind, trm, df, rng, seed):
    """Fit (and threshold) once per (detector, training window); frozen reuses one model."""
    key = (kind, tuple(trm))
    if key not in cache:
        train = df[df["month"].isin(trm)]
        tr_ben = train[train["label"] == 0]
        vmask = rng.random(len(tr_ben)) < 0.2
        val_ben = tr_ben[vmask] if vmask.sum() else tr_ben
        det = model.make(kind, seed).fit(train["text"].tolist(), train["label"].to_numpy())
        thr = model.threshold_at_fpr(det.score(val_ben["text"].tolist()), FPR)
        cache[key] = (det, thr)
    return cache[key]


def _eval(det, thr, test) -> tuple[float, float, int]:
    jb, ben = test[test["label"] == 1], test[test["label"] == 0]
    recall = float((det.score(jb["text"].tolist()) > thr).mean()) if len(jb) else float("nan")
    fpr = float((det.score(ben["text"].tolist()) > thr).mean()) if len(ben) else float("nan")
    return recall, fpr, len(jb)


def run(seed: int = SEED) -> pd.DataFrame:
    RESULTS.mkdir(parents=True, exist_ok=True)
    df = load()
    rng = np.random.default_rng(seed)
    months = sorted(df["month"].unique())
    rows, cache = [], {}
    for regime in ("frozen", "retrained"):
        for trm, tem in schedule(months, regime):
            test = df[df["month"].isin(tem)]
            for kind in DETECTORS:
                det, thr = _fit_cached(cache, kind, trm, df, rng, seed)
                rec, fpr, n = _eval(det, thr, test)
                rows.append({"regime": regime, "detector": kind, "month": tem[0],
                             "recall@1%": rec, "fpr@1%": fpr, "n_jb": n})
    out = pd.DataFrame(rows)
    out.to_parquet(RESULTS / "drift.parquet")
    out.to_csv(RESULTS / "drift.csv", index=False)

    # Cross-source transfer (only meaningful with >1 jailbreak source).
    srcs = sorted(df[df["label"] == 1]["source"].unique())
    if len(srcs) > 1:
        ben = df[df["label"] == 0]
        vmask = rng.random(len(ben)) < 0.2
        cs = []
        for a in srcs:
            tr = pd.concat([df[(df["label"] == 1) & (df["source"] == a)], ben[~vmask]])
            det = model.make("ens", seed).fit(tr["text"].tolist(), tr["label"].to_numpy())
            thr = model.threshold_at_fpr(det.score(ben[vmask]["text"].tolist()), FPR)
            for b in srcs:
                jb = df[(df["label"] == 1) & (df["source"] == b)]
                cs.append({"train": a, "test": b,
                           "recall@1%": float((det.score(jb["text"].tolist()) > thr).mean())})
        pd.DataFrame(cs).to_csv(RESULTS / "cross_source.csv", index=False)
    print(out.groupby(["regime", "detector"])["recall@1%"].mean().round(3))
    return out
