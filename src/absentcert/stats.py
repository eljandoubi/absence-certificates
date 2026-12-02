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


def clustered_rate(outcomes, rng, reps: int = 2000, level: float = 0.95) -> dict:
    """Rate of a rows by events table with an interval that resamples whole events."""
    outcomes = np.asarray(outcomes, dtype=bool)
    rows, events = outcomes.shape
    if events == 0:
        return {"k": 0, "n": 0, "rate": None, "lo": None, "hi": None}
    per_event = outcomes.sum(axis=0)
    picks = rng.integers(0, events, size=(reps, events))
    rates = per_event[picks].mean(axis=1) / rows
    tail = (1 - level) / 2
    lo, hi = np.quantile(rates, [tail, 1 - tail])
    return {
        "k": int(per_event.sum()),
        "n": rows * events,
        "rate": float(per_event.mean() / rows),
        "lo": float(lo),
        "hi": float(hi),
    }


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
    if lam == -np.inf:  # too few calibration events to set a threshold: no decision
        return np.full(np.shape(scores), CANNOT_CONCLUDE)
    quiet = np.where(observable, CERTIFIED_ABSENT, CANNOT_CONCLUDE)
    return np.where(np.asarray(scores) <= lam, quiet, HAPPENED)


def false_absence_at_undecided(scores, observable, happened, share: float) -> float:
    """False-absence rate at the largest lambda leaving at most share undecided."""
    scores, observable = np.asarray(scores), np.asarray(observable)
    happened = np.asarray(happened)
    if not happened.any():
        return float("nan")
    hidden = np.sort(scores[~observable])
    allowed = int(np.floor(Fraction(str(share)) * len(scores)))
    lam = np.inf if len(hidden) <= allowed else np.nextafter(hidden[allowed], -np.inf)
    wrong = (scores <= lam) & observable & happened
    return float(wrong.sum() / happened.sum())


def auc(scores, labels) -> float:
    """Area under the ROC curve from average ranks, so ties count one half."""
    labels = np.asarray(labels, dtype=bool)
    n_pos, n_neg = int(labels.sum()), int((~labels).sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError("both classes are needed")
    ranks = rankdata(scores)
    return float((ranks[labels].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def bootstrap_difference(metric, scores_a, scores_b, counts, rng, reps: int = 1000):
    """Metric of b minus metric of a per bootstrap draw, leaving out the nan draws."""
    # scores: (seeds, rows); unit u owns counts[u] consecutive rows
    scores_a, scores_b = np.asarray(scores_a), np.asarray(scores_b)
    offsets = np.concatenate([[0], np.cumsum(counts)])
    seeds = scores_a.shape[0]
    out = np.empty(reps)
    for r in range(reps):
        units = rng.integers(0, len(counts), size=len(counts))
        lengths = counts[units]
        shift = np.repeat(offsets[units] - (np.cumsum(lengths) - lengths), lengths)
        picked = shift + np.arange(lengths.sum())
        chosen = rng.integers(0, seeds, size=seeds)
        out[r] = np.mean(
            [metric(scores_b[s], picked) - metric(scores_a[s], picked) for s in chosen]
        )
    return out[~np.isnan(out)]
