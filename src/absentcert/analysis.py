"""Bins, the plain-classifier table and the re-split study of certification."""

import numpy as np
from scipy.stats import spearmanr

from .stats import (
    CANNOT_CONCLUDE,
    CERTIFIED_ABSENT,
    HAPPENED,
    auc,
    clopper_pearson,
    clustered_rate,
    conformal_threshold,
    decide,
    upper_bound,
)

DURATION_LABELS = ("1", "2", "3-4", "5-8")
OCCLUSION_LABELS = ("0", "(0,0.15]", "(0.15,0.30]", "(0.30,0.50]", "(0.50,1]")
GAP_LABELS = ("0-1", "2-3", "4-6", "7+")
OCCLUSION_EDGES = np.array([0.0, 0.15, 0.30, 0.50])
ALPHAS = (0.01, 0.05, 0.10)
MIN_BIN_VIDEOS = 20


def duration_bin(duration) -> np.ndarray:
    """Index of the duration bin (1, 2, 3-4, 5-8) of event durations."""
    return np.digitize(duration, [2, 3, 5])


def occlusion_bin(fraction) -> np.ndarray:
    """Index of the occluded-fraction bin: exactly 0, then four half-open steps."""
    return np.searchsorted(OCCLUSION_EDGES, fraction, side="left")


def gap_bin(gap_min) -> np.ndarray:
    """Index of the closest-approach bin (0-1, 2-3, 4-6, 7 or more)."""
    return np.digitize(gap_min, [2, 4, 7])


def masked_mean(flags, mask) -> float:
    """Mean of flags where mask holds, NaN when no video qualifies."""
    return float(np.mean(flags[mask])) if mask.any() else float("nan")


def rate(k, n) -> dict:
    """Count, rate and exact 95 percent interval; an empty cell gives None."""
    k, n = int(k), int(n)
    if n == 0:
        return {"k": k, "n": n, "rate": None, "lo": None, "hi": None}
    lo, hi = clopper_pearson(k, n)
    return {"k": k, "n": n, "rate": k / n, "lo": lo, "hi": hi}


def labels_of(videos) -> dict:
    """The label arrays that the analyses use, from a VideoSet."""
    return {
        "happened": videos.happened,
        "duration": videos.duration,
        "gap_min": videos.gap_min,
        "determinable": videos.determinable,
        "occluded_fraction": videos.occluded_fraction,
        "observable": videos.observable,
    }


def _by_group(wrong, population, groups, names) -> dict:
    return {
        name: rate(
            (wrong & population & (groups == i)).sum(),
            (population & (groups == i)).sum(),
        )
        for i, name in enumerate(names)
    }


def called_absent(logit) -> np.ndarray:
    """A plain classifier calls a video absent when its logit is at most 0."""
    return np.asarray(logit) <= 0


def plain_table(logit, labels: dict) -> dict:
    """False absence and false presence of a classifier at the logit threshold 0."""
    logit = np.asarray(logit)
    happened = labels["happened"]
    absent = ~happened
    missed = called_absent(logit)
    by_duration = duration_bin(labels["duration"])
    by_occlusion = occlusion_bin(labels["occluded_fraction"])
    by_gap = gap_bin(labels["gap_min"])
    return {
        "auc": auc(logit, happened),
        "false_absence": rate((missed & happened).sum(), happened.sum()),
        "false_presence": rate((~missed & absent).sum(), absent.sum()),
        "false_absence_by_duration": _by_group(
            missed, happened, by_duration, DURATION_LABELS
        ),
        "false_absence_by_occlusion": _by_group(
            missed, happened, by_occlusion, OCCLUSION_LABELS
        ),
        "false_presence_by_gap": _by_group(~missed, absent, by_gap, GAP_LABELS),
    }


def pooled_false_absence(logits, labels: dict, rng, reps: int = 2000) -> dict:
    """False absence by duration and occlusion, seeds pooled, events resampled whole."""
    missed = called_absent(logits)
    groups = {
        "false_absence_by_duration": (
            duration_bin(labels["duration"]),
            DURATION_LABELS,
        ),
        "false_absence_by_occlusion": (
            occlusion_bin(labels["occluded_fraction"]),
            OCCLUSION_LABELS,
        ),
    }
    return {
        key: {
            name: clustered_rate(missed[:, labels["happened"] & (bins == i)], rng, reps)
            for i, name in enumerate(names)
        }
        for key, (bins, names) in groups.items()
    }


def evaluate_split(decision, labels: dict, test) -> dict:
    """Risk, shares and per-bin rates of the decisions made on the test videos."""
    happened = labels["happened"][test]
    absent = ~happened
    certified = decision == CERTIFIED_ABSENT
    undecided = decision == CANNOT_CONCLUDE
    flagged = decision == HAPPENED
    wrong = certified & happened
    by_duration = duration_bin(labels["duration"][test])
    by_occlusion = occlusion_bin(labels["occluded_fraction"][test])
    by_gap = gap_bin(labels["gap_min"][test])
    return {
        "failures": int(wrong.sum()),
        "events": int(happened.sum()),
        "risk": masked_mean(wrong, happened),
        "upper_bound": upper_bound(int(wrong.sum()), int(happened.sum())),
        "absent_certified": masked_mean(certified, absent),
        "absent_flagged": masked_mean(flagged, absent),
        "absent_undecided": masked_mean(undecided, absent),
        "event_detected": masked_mean(flagged, happened),
        "event_undecided": masked_mean(undecided, happened),
        "certified_not_determinable": masked_mean(
            ~labels["determinable"][test], certified & absent
        ),
        "risk_by_duration": [
            masked_mean(wrong, happened & (by_duration == i))
            for i in range(len(DURATION_LABELS))
        ],
        "undecided_by_occlusion": [
            masked_mean(undecided, by_occlusion == i)
            for i in range(len(OCCLUSION_LABELS))
        ],
        "videos_by_occlusion": [
            int((by_occlusion == i).sum()) for i in range(len(OCCLUSION_LABELS))
        ],
        "flagged_by_occlusion": [
            masked_mean(flagged, by_occlusion == i)
            for i in range(len(OCCLUSION_LABELS))
        ],
        "certified_by_occlusion": [
            masked_mean(certified, absent & (by_occlusion == i))
            for i in range(len(OCCLUSION_LABELS))
        ],
        "certified_by_gap": [
            masked_mean(certified, absent & (by_gap == i))
            for i in range(len(GAP_LABELS))
        ],
    }


def shortest_safe_duration(mean_risk, alpha: float):
    """Shortest bin from which every longer bin is measured and at most alpha."""
    safe = None
    for i in reversed(range(len(mean_risk))):
        if not mean_risk[i] <= alpha:  # an unmeasured (nan) bin is not safe
            break
        safe = DURATION_LABELS[i]
    return safe


def _mean(rows, key) -> list:
    values = np.ma.masked_invalid(np.array([r[key] for r in rows], dtype=float))
    return values.mean(axis=0).filled(np.nan).tolist()


def occlusion_spearman(share, videos) -> float:
    """Spearman correlation of bin index and share over bins with enough videos."""
    keep = np.asarray(videos) >= MIN_BIN_VIDEOS
    if keep.sum() < 3:
        return float("nan")
    return float(spearmanr(np.arange(len(share))[keep], np.asarray(share)[keep])[0])


def summarise(rows: list, alpha: float) -> dict:
    """Distribution over re-splits of the risk, and mean shares and bins."""
    reps = len(rows)
    risk = np.array([r["risk"] for r in rows])
    bound = np.array([r["upper_bound"] for r in rows])
    lam = np.array([r["lambda"] for r in rows])
    by_duration = np.ma.masked_invalid(
        np.array([r["risk_by_duration"] for r in rows], dtype=float)
    )
    duration_mean = by_duration.mean(axis=0).filled(np.nan)
    # sd over the re-splits that measure the bin / sqrt(their number): the error of
    # the re-split average on this pool and this model, not a sampling error
    duration_se = by_duration.std(axis=0, ddof=1) / np.sqrt(by_duration.count(axis=0))
    duration_se = duration_se.filled(np.nan)
    undecided = np.array(_mean(rows, "undecided_by_occlusion"))
    videos = np.array(_mean(rows, "videos_by_occlusion"))
    finite = np.isfinite(lam)
    return {
        "alpha": alpha,
        "splits": reps,
        "lambda_median": float(np.median(lam[finite])) if finite.any() else None,
        "lambda_not_finite": int((~finite).sum()),
        "risk_mean": float(risk.mean()),
        "risk_sd": float(risk.std(ddof=1)),
        "risk_resplit_mc_se": float(risk.std(ddof=1) / np.sqrt(reps)),
        "risk_q05": float(np.quantile(risk, 0.05)),
        "risk_q50": float(np.quantile(risk, 0.50)),
        "risk_q95": float(np.quantile(risk, 0.95)),
        "share_risk_above_alpha": float((risk > alpha).mean()),
        "share_bound_above_alpha": float((bound > alpha).mean()),
        "risk_by_duration": {
            name: {"mean": float(m), "resplit_mc_se": float(s)}
            for name, m, s in zip(
                DURATION_LABELS, duration_mean, duration_se, strict=True
            )
        },
        "shortest_safe_duration": shortest_safe_duration(duration_mean, alpha),
        "undecided_by_occlusion": dict(
            zip(OCCLUSION_LABELS, undecided.tolist(), strict=True)
        ),
        "videos_by_occlusion": dict(
            zip(OCCLUSION_LABELS, videos.tolist(), strict=True)
        ),
        "flagged_by_occlusion": dict(
            zip(OCCLUSION_LABELS, _mean(rows, "flagged_by_occlusion"), strict=True)
        ),
        "undecided_occlusion_spearman": occlusion_spearman(undecided, videos),
        "certified_by_occlusion": dict(
            zip(OCCLUSION_LABELS, _mean(rows, "certified_by_occlusion"), strict=True)
        ),
        "certified_by_gap": dict(
            zip(GAP_LABELS, _mean(rows, "certified_by_gap"), strict=True)
        ),
        **{
            key: float(np.mean([r[key] for r in rows]))
            for key in (
                "absent_certified",
                "absent_flagged",
                "absent_undecided",
                "event_detected",
                "event_undecided",
                "certified_not_determinable",
            )
        },
    }


def resplit_study(
    scores,
    observable,
    labels: dict,
    reps: int = 200,
    calib_share: float = 0.4,
    seed: int = 0,
) -> dict:
    """Calibrate on a random share of the pool and test on the rest, reps times."""
    rng = np.random.default_rng(seed)
    n = len(scores)
    rows = {alpha: [] for alpha in ALPHAS}
    for _ in range(reps):
        order = rng.permutation(n)
        calibration, test = order[: int(calib_share * n)], order[int(calib_share * n) :]
        events = calibration[labels["happened"][calibration]]
        for alpha in ALPHAS:
            lam = conformal_threshold(scores[events], observable[events], alpha)
            row = evaluate_split(
                decide(scores[test], observable[test], lam), labels, test
            )
            row["lambda"] = lam
            rows[alpha].append(row)
    return {str(alpha): summarise(r, alpha) for alpha, r in rows.items()}


def to_jsonable(obj):
    """Python numbers, lists and dicts from numpy values; NaN becomes None."""
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, np.ndarray)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, (np.integer, int)) and not isinstance(obj, bool):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return None if np.isnan(obj) else float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj
