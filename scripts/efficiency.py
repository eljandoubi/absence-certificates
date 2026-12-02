"""Do clips certified absent by a first-stage detector help a second detector?"""

import argparse
import hashlib
import json
import os
import sys
import time
from itertools import product
from pathlib import Path

import numpy as np
import torch

from absentcert.analysis import to_jsonable
from absentcert.dataset import make_set, window_table
from absentcert.models import window_logits
from absentcert.runs import SEEDS, STEPS, load_net
from absentcert.stats import (
    auc,
    bootstrap_difference,
    conformal_threshold,
    false_absence_at_undecided,
)
from absentcert.training import train_window_detector

ALPHA = 0.05
UNDECIDED_SHARE = 0.10
CALIBRATION = 800
UNLABELLED = 5000
CHUNK = 1000
EXTRA_CAP = 3000
TEST_VIDEOS = 2000
SIZES = (100, 300, 1000)
REPS = 2000


def certify_pool(first, lam: float):
    """Videos of the unlabelled stream that the first detector certifies absent."""
    extras = None
    seen = certified = events_inside = 0
    for start in range(0, UNLABELLED, CHUNK):
        chunk = make_set("unlabelled", CHUNK, start)
        _, _, clip = window_logits(first, chunk)
        keep = (clip <= lam) & chunk.observable
        seen += len(chunk)
        certified += int(keep.sum())
        events_inside += int((keep & chunk.happened).sum())
        room = EXTRA_CAP - (0 if extras is None else len(extras))
        part = chunk.take(np.flatnonzero(keep)[:room])
        extras = part if extras is None else extras.concat(part)
    return extras, seen, certified, events_inside


def without_events(videos):
    """The videos that hold no event, read from the simulator labels."""
    return videos.take(np.flatnonzero(~videos.happened))


def run_one(work: Path, out: Path, n: int, seed: int, clean: bool = False) -> None:
    started = time.time()
    first = load_net(work, "window", n, seed)
    calib = make_set("calib", CALIBRATION)
    _, _, calib_clip = window_logits(first, calib)
    events = calib.happened
    lam = conformal_threshold(calib_clip[events], calib.observable[events], ALPHA)
    extras, seen, certified, events_inside = certify_pool(first, lam)
    if clean:
        extras = without_events(extras)
    _, _, extra_labels = window_table(extras)
    train = make_set(f"train{seed}", n)
    second, _ = train_window_detector(
        train.concat(extras), STEPS[n], seed, n_labelled=n
    )
    test = make_set("test", TEST_VIDEOS)
    base_window, _, base_clip = window_logits(first, test)
    aug_window, _, aug_clip = window_logits(second, test)
    _, _, window_labels = window_table(test)
    identity = run_identity(n, seed, clean)
    np.savez(
        scores_path(work, n, seed, clean),
        run_id=identity,
        base_window=base_window,
        aug_window=aug_window,
        base_clip=base_clip,
        aug_clip=aug_clip,
    )
    result = {
        "n": n,
        "seed": seed,
        "run_id": identity,
        "lambda": None if not np.isfinite(lam) else float(lam),
        "unlabelled": seen,
        "certified": certified,
        "certified_that_hold_an_event": events_inside,
        "extras_used": len(extras),
        "extras_that_hold_an_event": int(extras.happened.sum()),
        "extra_windows": len(extra_labels),
        "extra_windows_with_contact": int(extra_labels.sum()),
        "auc_base": auc(base_window, window_labels),
        "auc_with_extras": auc(aug_window, window_labels),
        "false_absence_base": false_absence_at_undecided(
            base_clip, test.observable, test.happened, UNDECIDED_SHARE
        ),
        "false_absence_with_extras": false_absence_at_undecided(
            aug_clip, test.observable, test.happened, UNDECIDED_SHARE
        ),
        "seconds": round(time.time() - started, 1),
        "load_average": round(os.getloadavg()[0], 1),
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / f"run_n{n}_s{seed}.json").write_text(
        json.dumps(to_jsonable(result), indent=1) + "\n"
    )
    print(n, seed, result["auc_base"], result["auc_with_extras"], flush=True)


def interval(values) -> list:
    return np.quantile(values, [0.025, 0.975]).tolist()


def stem(clean: bool) -> str:
    return "eff_clean" if clean else "eff"


def scores_path(work: Path, n: int, seed: int, clean: bool = False) -> Path:
    """Test-set scores of both detectors, which the aggregation reads."""
    return work / f"{stem(clean)}_n{n}_s{seed}.npz"


def run_identity(n: int, seed: int, clean: bool = False) -> str:
    """Hash of the configuration and the seed of a run, kept in its log and scores."""
    config = {
        "n": n,
        "seed": seed,
        "clean": clean,
        "steps": STEPS[n],
        "alpha": ALPHA,
        "undecided_share": UNDECIDED_SHARE,
        "calibration": CALIBRATION,
        "unlabelled": UNLABELLED,
        "chunk": CHUNK,
        "extra_cap": EXTRA_CAP,
        "test_videos": TEST_VIDEOS,
    }
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:16]


def logged_identity(out: Path, n: int, seed: int):
    """The run identity in a run log, None when there is no log or it has none."""
    log = out / f"run_n{n}_s{seed}.json"
    return json.loads(log.read_text()).get("run_id") if log.exists() else None


def scored_identity(work: Path, n: int, seed: int, clean: bool = False):
    """The run identity in a score file, None when there is no file or it has none."""
    path = scores_path(work, n, seed, clean)
    if not path.exists():
        return None
    with np.load(path) as scores:
        return str(scores["run_id"]) if "run_id" in scores.files else None


def run_is_done(work: Path, out: Path, n: int, seed: int, clean: bool = False) -> bool:
    """A run is done when its log and its scores both carry its current identity."""
    want = run_identity(n, seed, clean)
    return (
        logged_identity(out, n, seed) == want
        and scored_identity(work, n, seed, clean) == want
    )


def run_missing(work: Path, out: Path, clean: bool = False) -> list:
    """Run every (N, seed) that is not done and return the pairs that ran."""
    ran = []
    for n in SIZES:
        for seed in SEEDS:
            if not run_is_done(work, out, n, seed, clean):
                run_one(work, out, n, seed, clean)
                ran.append((n, seed))
    return ran


def sizes_with_scores(work: Path, clean: bool = False) -> list:
    """Sizes scored for every seed; a size missing some seeds or all of them stops."""
    sizes = []
    for n in SIZES:
        paths = [scores_path(work, n, seed, clean) for seed in SEEDS]
        missing = [p.name for p in paths if not p.exists()]
        if missing and len(missing) < len(paths):
            sys.exit(f"scores missing for N = {n}: {', '.join(missing)}")
        if not missing:
            sizes.append(n)
    if not sizes:
        sys.exit(f"no scores to aggregate in {work}")
    return sizes


def check_pairs(work: Path, out: Path, sizes: list, clean: bool = False) -> None:
    """Stop unless every log and every score file carries the identity of its run."""
    for n, seed in product(sizes, SEEDS):
        want = run_identity(n, seed, clean)
        logged = logged_identity(out, n, seed)
        scored = scored_identity(work, n, seed, clean)
        if not logged == scored == want:
            sys.exit(
                f"N = {n}, seed {seed}: the log has run identity {logged or 'none'}, "
                f"the scores {scored or 'none'}, this configuration {want}; "
                "run it again"
            )


def aggregate(work: Path, out: Path, clean: bool = False) -> None:
    sizes = sizes_with_scores(work, clean)
    check_pairs(work, out, sizes, clean)
    test = make_set("test", TEST_VIDEOS)
    video_of_window, _, window_labels = window_table(test)
    window_counts = np.bincount(video_of_window, minlength=len(test))
    assert (window_counts > 0).all(), "a test video has no window"
    video_counts = np.ones(len(test), dtype=int)
    rng = np.random.default_rng(0)

    def window_auc(scores, picked):
        return auc(scores[picked], window_labels[picked])

    def window_auc_of_draw(scores, picked):
        """The window AUC of a bootstrap draw, nan when it holds one class only."""
        labels = window_labels[picked]
        if labels.all() or not labels.any():
            return np.nan
        return window_auc(scores, picked)

    def false_absence(scores, picked):
        return false_absence_at_undecided(
            scores[picked],
            test.observable[picked],
            test.happened[picked],
            UNDECIDED_SHARE,
        )

    summary = {}
    for n in sizes:
        files = [np.load(scores_path(work, n, s, clean)) for s in SEEDS]
        base_w = np.stack([f["base_window"] for f in files])
        aug_w = np.stack([f["aug_window"] for f in files])
        base_c = np.stack([f["base_clip"] for f in files])
        aug_c = np.stack([f["aug_clip"] for f in files])
        everything = np.arange(base_w.shape[1])
        everyone = np.arange(len(test))
        auc_diff = [
            window_auc(a, everything) - window_auc(b, everything)
            for b, a in zip(base_w, aug_w, strict=True)
        ]
        fa_diff = [
            false_absence(a, everyone) - false_absence(b, everyone)
            for b, a in zip(base_c, aug_c, strict=True)
        ]
        boot_auc = bootstrap_difference(
            window_auc_of_draw, base_w, aug_w, window_counts, rng, REPS
        )
        boot_fa = bootstrap_difference(
            false_absence, base_c, aug_c, video_counts, rng, REPS
        )
        summary[str(n)] = {
            "run_ids": [run_identity(n, seed, clean) for seed in SEEDS],
            "auc_difference_per_seed": auc_diff,
            "auc_difference_mean": float(np.mean(auc_diff)),
            "auc_difference_interval": interval(boot_auc),
            "auc_difference_skipped_draws": REPS - len(boot_auc),
            "false_absence_difference_per_seed": fa_diff,
            "false_absence_difference_mean": float(np.mean(fa_diff)),
            "false_absence_difference_interval": interval(boot_fa),
            "false_absence_difference_skipped_draws": REPS - len(boot_fa),
        }
    out.mkdir(parents=True, exist_ok=True)
    path = out / "efficiency_summary.json"
    path.write_text(json.dumps(to_jsonable(summary), indent=1) + "\n")
    print(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["run", "aggregate", "all"])
    parser.add_argument("--work", type=Path, required=True, help="weights folder")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--n", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument(
        "--clean",
        action="store_true",
        help="control: drop the certified videos that hold an event",
    )
    args = parser.parse_args()
    out = args.out or Path(
        "results/efficiency_clean" if args.clean else "results/efficiency"
    )
    torch.set_num_threads(4)
    if args.command == "run":
        run_one(args.work, out, args.n, args.seed, args.clean)
    if args.command == "all":
        run_missing(args.work, out, args.clean)
    if args.command in ("aggregate", "all"):
        aggregate(args.work, out, args.clean)


if __name__ == "__main__":
    main()
