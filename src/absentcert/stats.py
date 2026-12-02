"""Exact interval, conformal threshold, three-way decision, AUC and paired bootstrap."""

from fractions import Fraction

import numpy as np
from scipy.stats import beta, rankdata

HAPPENED = 0
CERTIFIED_ABSENT = 1
CANNOT_CONCLUDE = 2


def clopper_pearson(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    """Exact two-sided binomial interval for k successes in n trials."""
    a = (1 - level) / 2
    lower = 0.0 if k == 0 else float(beta.ppf(a, k, n - k + 1))
    upper = 1.0 if k == n else float(beta.ppf(1 - a, k + 1, n - k))
    return lower, upper


def upper_bound(k: int, n: int, level: float = 0.95) -> float:
    """Exact one-sided upper confidence bound for k successes in n trials."""
    return 1.0 if k == n else float(beta.ppf(level, k + 1, n - k))


def conformal_threshold(scores, observable, alpha: float) -> float:
    """Largest lambda with n/(n+1) * risk + 1/(n+1) <= alpha over calibration events."""
    n = len(scores)
    allowed = int(np.floor(Fraction(str(alpha)) * (n + 1))) - 1
    if allowed < 0:
        return -np.inf
    seen = np.sort(np.asarray(scores)[np.asarray(observable)])
    if len(seen) <= allowed:
        return np.inf
    return float(np.nextafter(seen[allowed], -np.inf))


def decide(scores, observable, lam: float) -> np.ndarray:
    """Happened above lambda; otherwise certified absent if observable, else unknown."""
    quiet = np.where(observable, CERTIFIED_ABSENT, CANNOT_CONCLUDE)
    return np.where(np.asarray(scores) <= lam, quiet, HAPPENED)


def auc(scores, labels) -> float:
    """Area under the ROC curve from average ranks, so ties count one half."""
    labels = np.asarray(labels, dtype=bool)
    n_pos, n_neg = int(labels.sum()), int((~labels).sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError("both classes are needed")
    ranks = rankdata(scores)
    return float((ranks[labels].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def bootstrap_auc_difference(
    scores_a, scores_b, labels, video_of_window, rng, reps: int = 1000
) -> np.ndarray:
    """AUC of b minus AUC of a over resampled videos and seeds, one value per rep."""
    scores_a, scores_b = np.asarray(scores_a), np.asarray(scores_b)
    labels = np.asarray(labels, dtype=bool)
    counts = np.bincount(video_of_window)
    offsets = np.concatenate([[0], np.cumsum(counts)])
    seeds = scores_a.shape[0]
    out = np.empty(reps)
    for r in range(reps):
        videos = rng.integers(0, len(counts), size=len(counts))
        lengths = counts[videos]
        shift = np.repeat(offsets[videos] - (np.cumsum(lengths) - lengths), lengths)
        picked = shift + np.arange(lengths.sum())
        y = labels[picked]
        chosen = rng.integers(0, seeds, size=seeds)
        out[r] = np.mean(
            [auc(scores_b[s, picked], y) - auc(scores_a[s, picked], y) for s in chosen]
        )
    return out
