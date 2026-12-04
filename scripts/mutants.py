"""Apply hand-made faults one at a time to a copy of the code and run the tests."""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# reads the mutated copy of src, so it fails on every fault
GUARD = "tests/test_scripts.py::test_every_mutant_targets_exactly_one_place"

# (name, file under src/absentcert or scripts/NAME, text that occurs once, replacement)
MUTANTS = [
    ("disk radius is strict", "canvas.py", "<= radius**2", "< radius**2"),
    ("gap off by one", "geometry.py", "(distance - 1)", "(distance)"),
    (
        "cover limit 25 percent",
        "observe.py",
        "COVER_LIMIT = 0.20",
        "COVER_LIMIT = 0.25",
    ),
    ("margin of one pixel", "observe.py", "MARGIN = 2", "MARGIN = 1"),
    (
        "union counts the overlap twice",
        "observe.py",
        "return grey_union / (area_a + area_b - area_i)",
        "return grey_union / (area_a + area_b)",
    ),
    (
        "pixel rule ignores touching grey",
        "observe.py",
        "clear = ~_touches_sprite(frames)",
        "clear = np.ones(len(frames), dtype=bool)",
    ),
    (
        "truth rule accepts exactly 20 percent",
        "observe.py",
        "cover_fraction(box_red, box_blue, grey) < COVER_LIMIT",
        "cover_fraction(box_red, box_blue, grey) <= COVER_LIMIT",
    ),
    (
        "contact needs a gap of 0",
        "sim.py",
        "return self.gap < 0",
        "return self.gap <= 0",
    ),
    (
        "near frames stop at 3 pixels",
        "sim.py",
        "self.gap <= NEAR_GAP",
        "self.gap < NEAR_GAP",
    ),
    (
        "event duration only bounded",
        "sim.py",
        "return (count == target) & (last - first + 1 == count)",
        "return (count <= target) & (last - first + 1 == count)",
    ),
    (
        "near miss gap only bounded",
        "sim.py",
        "return (count == 0) & (closest == target)",
        "return (count == 0) & (closest <= target)",
    ),
    (
        "circle drawn over the square",
        "sim.py",
        "        stamp(frame, blue[t], BLUE_MASK, BLUE)\n"
        "        stamp(frame, red[t], RED_MASK, RED)\n",
        "        stamp(frame, red[t], RED_MASK, RED)\n"
        "        stamp(frame, blue[t], BLUE_MASK, BLUE)\n",
    ),
    ("stride of three", "windows.py", "STRIDE = 2", "STRIDE = 3"),
    (
        "window label needs every frame",
        "windows.py",
        "flags[s : s + WINDOW].any()",
        "flags[s : s + WINDOW].all()",
    ),
    (
        "threshold without the plus one",
        "stats.py",
        "(n + 1))) - 1",
        "(n + 1)))",
    ),
    (
        "threshold on the score itself",
        "stats.py",
        "return float(np.nextafter(seen[allowed], -np.inf))",
        "return float(seen[allowed])",
    ),
    (
        "decision keeps lambda itself as happened",
        "stats.py",
        "np.asarray(scores) <= lam",
        "np.asarray(scores) < lam",
    ),
    (
        "ties ranked in order",
        "stats.py",
        "ranks = rankdata(scores)",
        'ranks = rankdata(scores, method="ordinal")',
    ),
    (
        "undecided share ignores observability",
        "stats.py",
        "wrong = (scores <= lam) & observable & happened",
        "wrong = (scores <= lam) & happened",
    ),
    (
        "extras keep their simulator label",
        "training.py",
        "labels & (video_idx < n_labelled)",
        "labels & (video_idx <= n_labelled)",
    ),
    (
        "positives drawn by window",
        "training.py",
        "pos = self.pos[self.first[video] + within]",
        "pos = self.pos[rng.integers(0, len(self.pos), size=half)]",
    ),
    (
        "duration bin edges moved",
        "analysis.py",
        "np.digitize(duration, [2, 3, 5])",
        "np.digitize(duration, [2, 3, 6])",
    ),
    (
        "occlusion bin edge on the right",
        "analysis.py",
        'np.searchsorted(OCCLUSION_EDGES, fraction, side="left")',
        'np.searchsorted(OCCLUSION_EDGES, fraction, side="right")',
    ),
    (
        "every certified video counts as wrong",
        "analysis.py",
        "wrong = certified & happened",
        "wrong = certified",
    ),
    (
        "equal risk is not safe",
        "analysis.py",
        "if not mean_risk[i] <= alpha:",
        "if not mean_risk[i] < alpha:",
    ),
    (
        "grid trusts the training log",
        "scripts/grid.sh",
        'if [ -z "$FORCE" ] && [ -s "$checkpoint" ]; then',
        'if [ -z "$FORCE" ] && [ -f "results/train/${kind}_n${n}_s${seed}.json" ];'
        " then",
    ),
    (
        "grid accepts an empty checkpoint",
        "scripts/grid.sh",
        'if [ -z "$FORCE" ] && [ -s "$checkpoint" ]; then',
        'if [ -z "$FORCE" ] && [ -e "$checkpoint" ]; then',
    ),
    (
        "grid ignores FORCE",
        "scripts/grid.sh",
        'if [ -z "$FORCE" ] && [ -s "$checkpoint" ]; then',
        'if [ -s "$checkpoint" ]; then',
    ),
    (
        "grid looks for another checkpoint name",
        "scripts/grid.sh",
        'checkpoint="$work/${kind}_n${n}_s${seed}.pt"',
        'checkpoint="$work/${kind}_n${n}_s${seed}.pth"',
    ),
    (
        "grid does not check the checkpoint after training",
        "scripts/grid.sh",
        'if [ ! -s "$checkpoint" ]; then',
        "if false; then",
    ),
    ("grid goes on after a failed job", "scripts/grid.sh", "set -e\n", ""),
    (
        "training leaves the checkpoint under its partial name",
        "scripts/train.py",
        "    partial.replace(checkpoint)\n",
        "",
    ),
    (
        "efficiency run is done with its log alone",
        "scripts/efficiency.py",
        "        and scored_identity(work, n, seed, clean) == want\n",
        "",
    ),
    (
        "efficiency run is done with its log or its scores",
        "scripts/efficiency.py",
        "and scored_identity(work, n, seed, clean) == want",
        "or scored_identity(work, n, seed, clean) == want",
    ),
    (
        "control scores kept under the main name",
        "scripts/efficiency.py",
        'return work / f"{stem(clean)}_n{n}_s{seed}.npz"',
        'return work / f"eff_n{n}_s{seed}.npz"',
    ),
    (
        "all runs the runs that are done",
        "scripts/efficiency.py",
        "if not run_is_done(work, out, n, seed, clean):",
        "if run_is_done(work, out, n, seed, clean):",
    ),
    (
        "aggregate goes on without scores",
        "scripts/efficiency.py",
        "if not sizes:",
        "if False:",
    ),
    (
        "aggregate skips a partly scored size",
        "scripts/efficiency.py",
        "if missing and len(missing) < len(paths):",
        "if False:",
    ),
    (
        "H2 contradicted at equality",
        "verdicts.py",
        'if any(c["mean"] > c["alpha"] + tolerance * c["mc_se"] for c in cells):',
        'if any(c["mean"] >= c["alpha"] + tolerance * c["mc_se"] for c in cells):',
    ),
    (
        "H2 tolerance fixed at two",
        "verdicts.py",
        'c["alpha"] + tolerance * c["mc_se"]',
        'c["alpha"] + 2 * c["mc_se"]',
    ),
    (
        "re-split standard error without the root",
        "analysis.py",
        '"risk_resplit_mc_se": float(risk.std(ddof=1) / np.sqrt(reps)),',
        '"risk_resplit_mc_se": float(risk.std(ddof=1) / reps),',
    ),
    (
        "a logit of zero is called present",
        "analysis.py",
        "return np.asarray(logit) <= 0",
        "return np.asarray(logit) < 0",
    ),
    (
        "pooled bins count absent videos",
        "analysis.py",
        'missed[:, labels["happened"] & (bins == i)]',
        "missed[:, bins == i]",
    ),
    (
        "pooled occlusion bins use the duration",
        "analysis.py",
        'occlusion_bin(labels["occluded_fraction"]),',
        'duration_bin(labels["duration"]),',
    ),
    (
        "clustered rate not divided by the rows",
        "stats.py",
        "rates = per_event[picks].mean(axis=1) / rows",
        "rates = per_event[picks].mean(axis=1)",
    ),
    (
        "clustered interval of 90 percent",
        "stats.py",
        "tail = (1 - level) / 2",
        "tail = 1 - level",
    ),
    (
        "no-tolerance row lists the wrong cells",
        "scripts/report.py",
        'above = [c for c in res["cells"] if c["mean"] > c["alpha"]]',
        'above = [c for c in res["cells"] if c["mean"] < c["alpha"]]',
    ),
    (
        "pooled empty cell shown as an interval",
        "scripts/report.py",
        'if cell["rate"] is None:',
        "if False:",
    ),
    (
        "extras table swaps main and control",
        "scripts/report.py",
        "tuple(run[k] for k in keys for run in (main, control))",
        "tuple(run[k] for k in keys for run in (control, main))",
    ),
    (
        "evaluate goes on without checkpoints",
        "scripts/evaluate.py",
        "if not found:",
        "if False:",
    ),
    (
        "calibrate goes on without scores",
        "scripts/calibrate.py",
        "if not found:",
        "if False:",
    ),
    (
        "bootstrap draws no units",
        "stats.py",
        "units = rng.integers(0, len(counts), size=len(counts))",
        "units = np.arange(len(counts))",
    ),
    (
        "bootstrap draws no seeds",
        "stats.py",
        "chosen = rng.integers(0, seeds, size=seeds)",
        "chosen = np.zeros(seeds, dtype=int)",
    ),
    (
        "decision flags every video when no threshold can be set",
        "stats.py",
        "    if lam == -np.inf:  # too few calibration events to set a threshold: no "
        "decision\n"
        "        return np.full(np.shape(scores), CANNOT_CONCLUDE)\n",
        "",
    ),
    ("learning rate never decays", "training.py", "    sched.step()\n", ""),
    (
        "clip batches ignore the class",
        "training.py",
        "                rng.choice(events if len(events) else group, half),\n"
        "                rng.choice(absent if len(absent) else group, batch - half),\n",
        "                rng.choice(group, batch),\n",
    ),
    (
        "certified share over every video of the bin",
        "analysis.py",
        "masked_mean(certified, absent & (by_occlusion == i))",
        "masked_mean(certified, by_occlusion == i)",
    ),
    (
        "undecided share over the absent videos of the bin",
        "analysis.py",
        "masked_mean(undecided, by_occlusion == i)",
        "masked_mean(undecided, absent & (by_occlusion == i))",
    ),
    (
        "events detected counted over absent videos",
        "analysis.py",
        '"event_detected": masked_mean(flagged, happened),',
        '"event_detected": masked_mean(flagged, absent),',
    ),
    (
        "events undecided counted over absent videos",
        "analysis.py",
        '"event_undecided": masked_mean(undecided, happened),',
        '"event_undecided": masked_mean(undecided, absent),',
    ),
    (
        "H3 margin of 1.5 standard errors",
        "verdicts.py",
        'if _all(c["mean"] - 2 * c["mc_se"] > level for c in cells):',
        'if _all(c["mean"] - 1.5 * c["mc_se"] > level for c in cells):',
    ),
    (
        "H3 margin of 3 standard errors",
        "verdicts.py",
        'if _all(c["mean"] - 2 * c["mc_se"] > level for c in cells):',
        'if _all(c["mean"] - 3 * c["mc_se"] > level for c in cells):',
    ),
    (
        "H2 supported with no seed",
        "verdicts.py",
        'elif _all(c["mean"] <= c["alpha"] for c in cells):',
        'elif all(c["mean"] <= c["alpha"] for c in cells):',
    ),
    (
        "H4 contradicted by a missing correlation",
        "verdicts.py",
        'elif _all(c["rho"] is not None and c["rho"] < 0.8 for c in cells):',
        'elif _all(c["rho"] is None or c["rho"] < 0.8 for c in cells):',
    ),
    (
        "touching grey needs a shared side",
        "observe.py",
        "            near |= padded[:, dy : dy + H, dx : dx + W]\n",
        "            if dy == 1 or dx == 1:\n"
        "                near |= padded[:, dy : dy + H, dx : dx + W]\n",
    ),
    (
        "checkpoint loaded with pickle",
        "runs.py",
        'map_location="cpu", weights_only=True',
        'map_location="cpu", weights_only=False',
    ),
    (
        "AUC difference with the sign flipped",
        "scripts/efficiency.py",
        "window_auc(a, everything) - window_auc(b, everything)",
        "window_auc(b, everything) - window_auc(a, everything)",
    ),
    (
        "miss difference with the sign flipped",
        "scripts/efficiency.py",
        "false_absence(a, everyone) - false_absence(b, everyone)",
        "false_absence(b, everyone) - false_absence(a, everyone)",
    ),
    (
        "window counts from the first frame of each window",
        "scripts/efficiency.py",
        "video_of_window, _, window_labels = window_table(test)",
        "_, video_of_window, window_labels = window_table(test)",
    ),
    (
        "pool keeps hidden videos above lambda",
        "scripts/efficiency.py",
        "keep = (clip <= lam) & chunk.observable",
        "keep = (clip <= lam) | ~chunk.observable",
    ),
    (
        "pool keeps hidden videos at or below lambda",
        "scripts/efficiency.py",
        "keep = (clip <= lam) & chunk.observable",
        "keep = clip <= lam",
    ),
    (
        "cap of the extras applies to each chunk",
        "scripts/efficiency.py",
        "room = EXTRA_CAP - (0 if extras is None else len(extras))",
        "room = EXTRA_CAP",
    ),
    (
        "control keeps the videos that hold an event",
        "scripts/efficiency.py",
        "    if clean:\n        extras = without_events(extras)\n",
        "",
    ),
    (
        "run logs the events among the certified videos as extras",
        "scripts/efficiency.py",
        '"extras_that_hold_an_event": int(extras.happened.sum()),',
        '"extras_that_hold_an_event": events_inside,',
    ),
    (
        "efficiency table divides by the certified videos",
        "scripts/report.py",
        'r["extras_that_hold_an_event"] / max(1, r["extras_used"])',
        'r["certified_that_hold_an_event"] / max(1, r["certified"])',
    ),
    (
        "pool table swaps the two kinds of rejected videos",
        "scripts/report.py",
        'pool["absent_determinable_not_observable_with_occluded_frame"],',
        'pool["absent_determinable_not_observable_without_occluded_frame"],',
    ),
    (
        "rejected videos with an occluded frame count every video",
        "scripts/evaluate.py",
        "(absent & determinable & ~observable & (occluded > 0)).sum()",
        "(absent & determinable & ~observable & (occluded >= 0)).sum()",
    ),
    (
        "calibrate treats every video as observable",
        "scripts/calibrate.py",
        'resplit_study(video, labels["observable"], labels, reps=args.reps)',
        'resplit_study(video, np.ones_like(labels["observable"]), labels, '
        "reps=args.reps)",
    ),
    (
        "grey window spans nine frames",
        "dataset.py",
        "grey[i, s : s + WINDOW].any()",
        "grey[i, s : s + WINDOW + 1].any()",
    ),
    (
        "grey windows counted over every unlabelled video",
        "scripts/grey_windows.py",
        "accepted = chunk.take(chunk.observable)",
        "accepted = chunk",
    ),
    (
        "positive windows with grey ignore the contact",
        "scripts/grey_windows.py",
        '"positive_windows_with_grey": int((contact & grey).sum()),',
        '"positive_windows_with_grey": int(grey.sum()),',
    ),
    (
        "an unmeasured duration bin counts as safe",
        "analysis.py",
        "if not mean_risk[i] <= alpha:",
        "if mean_risk[i] > alpha:",
    ),
    (
        "duration error counts every re-split",
        "analysis.py",
        "np.sqrt(by_duration.count(axis=0))",
        "np.sqrt(reps)",
    ),
    (
        "bootstrap keeps the draws without a value",
        "stats.py",
        "    return out[~np.isnan(out)]",
        "    return out",
    ),
    (
        "miss rate without an event is zero",
        "stats.py",
        'return float("nan")',
        "return 0.0",
    ),
    (
        "window AUC of a draw with one class is computed",
        "scripts/efficiency.py",
        "if labels.all() or not labels.any():",
        "if False:",
    ),
    (
        "skipped AUC draws not counted",
        "scripts/efficiency.py",
        '"auc_difference_skipped_draws": REPS - len(boot_auc),',
        '"auc_difference_skipped_draws": 0,',
    ),
    (
        "skipped miss draws not counted",
        "scripts/efficiency.py",
        '"false_absence_difference_skipped_draws": REPS - len(boot_fa),',
        '"false_absence_difference_skipped_draws": 0,',
    ),
    (
        "aggregate does not check the runs",
        "scripts/efficiency.py",
        "    check_pairs(work, out, sizes, clean)\n",
        "",
    ),
    (
        "summary lists no run identities",
        "scripts/efficiency.py",
        '            "run_ids": [run_identity(n, seed, clean) for seed in SEEDS],\n',
        "",
    ),
    (
        "run identity leaves out the seed",
        "scripts/efficiency.py",
        '        "seed": seed,\n        "clean": clean,\n',
        '        "clean": clean,\n',
    ),
    (
        "log written without its identity",
        "scripts/efficiency.py",
        '        "run_id": identity,\n',
        "",
    ),
    (
        "scores written without their identity",
        "scripts/efficiency.py",
        "        run_id=identity,\n",
        "",
    ),
    (
        "report accepts the logs of another run",
        "scripts/report.py",
        "    if logged != listed:",
        "    if False:",
    ),
    (
        "report accepts a gain that the log does not give",
        "scripts/report.py",
        "            if abs(gain - aggregated) > TOLERANCE:",
        "            if False:",
    ),
    (
        "report tolerance of a thousandth",
        "scripts/report.py",
        "TOLERANCE = 1e-9",
        "TOLERANCE = 1e-3",
    ),
    (
        "duration column calls an unmeasured bin none",
        "scripts/report.py",
        'return "not established" if longest["mean"] is None else "none"',
        'return "none"',
    ),
    (
        "duration column looks at the shortest bin",
        "scripts/report.py",
        'longest = cell["risk_by_duration"][DURATION_LABELS[-1]]',
        'longest = cell["risk_by_duration"][DURATION_LABELS[0]]',
    ),
    (
        "shortcut table shows the blue displacement as the model AUC",
        "scripts/report.py",
        "f\"{cell['auc']:.3f} [{low:.3f}, {high:.3f}]\",",
        "f\"{cell['auc_blue_displacement']:.3f} [{low:.3f}, {high:.3f}]\",",
    ),
    (
        "shortcut table swaps the clean and the all rows",
        "scripts/report.py",
        'if kind == "clean" else "all"',
        'if kind == "all" else "clean"',
    ),
    (
        "labelled share over the extra windows alone",
        "scripts/report.py",
        'pct(own / (own + run["extra_windows"]))',
        'pct(own / run["extra_windows"])',
    ),
    (
        "labelled negatives of the first seed for every seed",
        "scripts/report.py",
        "            own = labelled[seed]\n",
        "            own = labelled[0]\n",
    ),
    (
        "labelled negatives read for another size",
        "scripts/report.py",
        '    if counts["n"] != 100:',
        "    if False:",
    ),
    (
        "motion read from four frames",
        "scripts/shortcut.py",
        "FRAMES = 3",
        "FRAMES = 4",
    ),
    (
        "clean span ignores the grey pixels",
        "scripts/shortcut.py",
        "    busy = (videos.frames == GREY).any(axis=(2, 3)) | videos.contact\n",
        "    busy = videos.contact\n",
    ),
    (
        "clean span ignores the contact",
        "scripts/shortcut.py",
        "    busy = (videos.frames == GREY).any(axis=(2, 3)) | videos.contact\n",
        "    busy = (videos.frames == GREY).any(axis=(2, 3))\n",
    ),
    (
        "mean step divides by every step",
        "scripts/shortcut.py",
        "total / np.maximum(count, 1)",
        "total / step.shape[1]",
    ),
    (
        "second motion feature is the red displacement",
        "scripts/shortcut.py",
        "np.stack([mean_step(blue), mean_step(blue - red)], axis=1)",
        "np.stack([mean_step(blue), mean_step(red)], axis=1)",
    ),
    (
        "missing motion filled with zero",
        "scripts/shortcut.py",
        "fill = np.nanmean(x, axis=0)",
        "fill = np.zeros(x.shape[1])",
    ),
    (
        "constant motion feature left unscaled",
        "scripts/shortcut.py",
        "    scale[scale == 0] = 1.0\n",
        "",
    ),
    (
        "motion predictor fitted on the test videos",
        "scripts/shortcut.py",
        'fit = make_set("val", fit_videos)',
        'fit = make_set("test", fit_videos)',
    ),
    (
        "AUC of the blue displacement reads the offset",
        "scripts/shortcut.py",
        "blue = np.where(np.isfinite(x[:, 0]), x[:, 0], np.nanmean(fit_x[:, 0]))",
        "blue = np.where(np.isfinite(x[:, 1]), x[:, 1], np.nanmean(fit_x[:, 1]))",
    ),
    (
        "far clips start at a closest gap above 7",
        "scripts/shortcut.py",
        "videos.gap_min < FAR_GAP",
        "videos.gap_min <= FAR_GAP",
    ),
    (
        "AUC draw with one class is computed",
        "scripts/shortcut.py",
        "if labels[rows].any() and not labels[rows].all():",
        "if labels[rows].any():",
    ),
    (
        "AUC interval of 90 percent",
        "scripts/shortcut.py",
        "np.quantile(values, [0.025, 0.975])",
        "np.quantile(values, [0.05, 0.95])",
    ),
    (
        "AUC draw reads the rows of the first videos",
        "scripts/shortcut.py",
        "shift = np.repeat(first[picks] - (np.cumsum(sizes) - sizes), sizes)",
        "shift = np.repeat(first[picks], sizes)",
    ),
    (
        "motion predictor with a stronger ridge",
        "scripts/shortcut.py",
        "RIDGE = 1e-3",
        "RIDGE = 1e-2",
    ),
    (
        "motion bootstrap from another seed",
        "scripts/shortcut.py",
        "SEED = 0",
        "SEED = 1",
    ),
]


def source_path(root: Path, filename: str) -> Path:
    """Package files are named by their short name, script files as scripts/NAME."""
    if filename.startswith("scripts/"):
        return root / filename
    return root / "src" / "absentcert" / filename


def run_tests(work: Path) -> tuple[bool, str]:
    env = dict(os.environ, PYTHONPATH=str(work / "src"), PYTHONDONTWRITEBYTECODE="1")
    done = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-x",
            "-p",
            "no:cacheprovider",
            "--deselect",
            GUARD,
            "tests",
        ],
        cwd=work,
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
    )
    failing = [line for line in done.stdout.splitlines() if line.startswith("FAILED")]
    return done.returncode != 0, failing[0] if failing else done.stdout.splitlines()[-1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "mutants.txt")
    args = parser.parse_args()
    lines = []
    with tempfile.TemporaryDirectory(prefix="mutants_") as tmp:
        work = Path(tmp)
        shutil.copytree(ROOT / "src", work / "src")
        shutil.copytree(ROOT / "tests", work / "tests")
        shutil.copytree(ROOT / "scripts", work / "scripts")
        shutil.copytree(ROOT / "results", work / "results")
        shutil.copy(ROOT / "README.md", work / "README.md")
        env = dict(os.environ, PYTHONPATH=str(work / "src"))
        where = subprocess.run(
            [sys.executable, "-c", "import absentcert; print(absentcert.__file__)"],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        if not where.startswith(str(work)):
            sys.exit(f"tests would import the original package: {where}")
        failed, detail = run_tests(work)
        if failed:
            sys.exit(f"the tests fail on the unchanged copy: {detail}")
        caught = 0
        for name, filename, old, new in MUTANTS:
            path = source_path(work, filename)
            original = path.read_text()
            if original.count(old) != 1:
                sys.exit(f"{name}: the text occurs {original.count(old)} times")
            path.write_text(original.replace(old, new))
            try:
                failed, detail = run_tests(work)
            finally:
                path.write_text(original)
            caught += failed
            lines.append(f"{'caught  ' if failed else 'SURVIVED'} {name}: {detail}")
            print(lines[-1], flush=True)
    lines.append(f"{caught} of {len(MUTANTS)} caught")
    print(lines[-1])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
