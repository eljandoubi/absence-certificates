"""How far does motion alone score the event, with no contact in the first frames?"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from absentcert.analysis import to_jsonable
from absentcert.canvas import BLUE, GREY, RED, H, W
from absentcert.dataset import VideoSet, make_set, window_table
from absentcert.sim import FAR_GAP
from absentcert.stats import auc

FRAMES = 3
FIT_VIDEOS = 2000
TEST_VIDEOS = 2000
REPS = 2000
RIDGE = 1e-3
SEED = 0


def centroids(frames: np.ndarray, code: int) -> np.ndarray:
    """Centre of the visible pixels of one colour per frame, nan when none shows."""
    mask = frames == code
    count = mask.sum(axis=(2, 3))
    rows = (mask.sum(axis=3) * np.arange(H)).sum(axis=2)
    cols = (mask.sum(axis=2) * np.arange(W)).sum(axis=2)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.stack([rows / count, cols / count], axis=-1)


def mean_step(path: np.ndarray) -> np.ndarray:
    """Mean distance between consecutive points of each path, nan when none is known."""
    step = np.linalg.norm(np.diff(path, axis=1), axis=2)
    known = np.isfinite(step)
    total = np.where(known, step, 0.0).sum(axis=1)
    count = known.sum(axis=1)
    return np.where(count > 0, total / np.maximum(count, 1), np.nan)


def span_features(videos: VideoSet, video, start) -> np.ndarray:
    """Blue displacement and blue-red offset displacement over the first frames."""
    at = np.asarray(start)[:, None] + np.arange(FRAMES)
    blue = centroids(videos.frames, BLUE)[np.asarray(video)[:, None], at]
    red = centroids(videos.frames, RED)[np.asarray(video)[:, None], at]
    return np.stack([mean_step(blue), mean_step(blue - red)], axis=1)


def clean_span(videos: VideoSet, video, start) -> np.ndarray:
    """True where no frame of the span holds contact or a grey pixel."""
    busy = (videos.frames == GREY).any(axis=(2, 3)) | videos.contact
    at = np.asarray(start)[:, None] + np.arange(FRAMES)
    return ~busy[np.asarray(video)[:, None], at].any(axis=1)


def rows_of(videos: VideoSet, level: str):
    """Video, first frame of the span and label of each clip or each window."""
    if level == "clip":
        index = np.arange(len(videos))
        return index, np.zeros(len(videos), dtype=int), videos.happened
    return window_table(videos)


def fit_logistic(x, y, ridge: float = RIDGE):
    """Score function of a ridge logistic regression on standardised features."""
    fill = np.nanmean(x, axis=0)
    x = np.where(np.isfinite(x), x, fill)
    centre, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale == 0] = 1.0
    z = (x - centre) / scale
    y = np.asarray(y, dtype=float)

    def loss(w):
        logit = z @ w[:-1] + w[-1]
        value = np.mean(np.logaddexp(0, logit) - y * logit) + ridge * w[:-1] @ w[:-1]
        residual = (expit(logit) - y) / len(y)
        return value, np.append(z.T @ residual + 2 * ridge * w[:-1], residual.sum())

    w = minimize(loss, np.zeros(z.shape[1] + 1), jac=True, method="L-BFGS-B").x

    def score(features):
        features = np.where(np.isfinite(features), features, fill)
        return ((features - centre) / scale) @ w[:-1] + w[-1]

    return score


def bootstrap_auc(scores, labels, video, rng, reps: int = REPS) -> list:
    """95 percent interval of the AUC when whole videos are resampled."""
    ids, first, count = np.unique(video, return_index=True, return_counts=True)
    values = []
    for _ in range(reps):
        picks = rng.integers(0, len(ids), size=len(ids))
        sizes = count[picks]
        shift = np.repeat(first[picks] - (np.cumsum(sizes) - sizes), sizes)
        rows = shift + np.arange(sizes.sum())
        if labels[rows].any() and not labels[rows].all():
            values.append(auc(scores[rows], labels[rows]))
    return np.quantile(values, [0.025, 0.975]).tolist()


def split_rows(videos: VideoSet, level: str, clean_only: bool):
    """Features, labels and videos of the rows, only the clean spans if asked."""
    video, start, label = rows_of(videos, level)
    keep = np.ones(len(label), dtype=bool)
    if clean_only:
        keep = clean_span(videos, video, start)
    return span_features(videos, video, start)[keep], label[keep], video[keep]


def one_cell(fit, test, level: str, clean_only: bool, reps: int, rng) -> dict:
    """Fit on the fit videos and score the test videos, on clean spans or on all."""
    fit_x, fit_y, _ = split_rows(fit, level, clean_only)
    x, label, video = split_rows(test, level, clean_only)
    scores = fit_logistic(fit_x, fit_y)(x)
    blue = np.where(np.isfinite(x[:, 0]), x[:, 0], np.nanmean(fit_x[:, 0]))
    return {
        "rows": len(label),
        "positive": int(label.sum()),
        "fit_rows": len(fit_y),
        "auc": auc(scores, label),
        "interval": bootstrap_auc(scores, label, video, rng, reps),
        "auc_blue_displacement": auc(blue, label),
    }


def displacement_by_kind(videos: VideoSet) -> dict:
    """Mean blue displacement of the clips free of contact and grey, by kind."""
    video, start, _ = rows_of(videos, "clip")
    clean = clean_span(videos, video, start)
    blue = span_features(videos, video, start)[clean, 0]
    kind = np.where(videos.happened, 0, np.where(videos.gap_min < FAR_GAP, 1, 2))
    kind = kind[clean]
    return {
        name: {"clips": int((kind == i).sum()), "mean": float(blue[kind == i].mean())}
        for i, name in enumerate(("event", "near_miss", "far"))
    }


def study(fit_videos: int, test_videos: int, reps: int) -> dict:
    """Everything that results/shortcut.json holds."""
    fit = make_set("val", fit_videos)
    test = make_set("test", test_videos)
    rng = np.random.default_rng(SEED)
    return {
        "frames": FRAMES,
        "fit": {"stream": "val", "videos": fit_videos},
        "test": {"stream": "test", "videos": test_videos},
        "reps": reps,
        "ridge": RIDGE,
        "seed": SEED,
        "blue_displacement_by_kind": displacement_by_kind(test),
        **{
            level: {
                "clean": one_cell(fit, test, level, True, reps, rng),
                "all": one_cell(fit, test, level, False, reps, rng),
            }
            for level in ("clip", "window")
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--fit-videos", type=int, default=FIT_VIDEOS)
    parser.add_argument("--test-videos", type=int, default=TEST_VIDEOS)
    parser.add_argument("--reps", type=int, default=REPS)
    args = parser.parse_args()
    result = study(args.fit_videos, args.test_videos, args.reps)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "shortcut.json"
    path.write_text(json.dumps(to_jsonable(result), indent=1) + "\n")
    print(path)


if __name__ == "__main__":
    main()
