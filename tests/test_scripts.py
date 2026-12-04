import importlib.util
import json
import os
import subprocess
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pytest

from absentcert.canvas import GREY
from absentcert.dataset import VideoSet, make_set, window_table
from absentcert.models import count_parameters
from absentcert.runs import SEEDS, load_net, run_name
from absentcert.sim import Occluder, build_video

ROOT = Path(__file__).resolve().parents[1]


def load_script(name):
    spec = importlib.util.spec_from_file_location(
        f"script_{name}", ROOT / "scripts" / f"{name}.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_fill_readme_replaces_only_the_marked_block(tmp_path):
    report = load_script("report")
    readme = tmp_path / "README.md"
    readme.write_text(
        "intro\n<!-- table:pool -->\nold\n<!-- end:pool -->\nkeep\n"
        "<!-- table:plain -->\nold plain\n<!-- end:plain -->\n"
    )
    report.fill_readme(readme, {"pool": "| a |\n|---|\n| 1 |"})
    text = readme.read_text()
    assert "| a |\n|---|\n| 1 |\n<!-- end:pool -->" in text
    assert "old\n<!-- end:pool -->" not in text
    assert "keep" in text
    assert "old plain" in text


def test_table_and_number_formatting():
    report = load_script("report")
    assert report.table(["a", "b"], [(1, 2)]) == "| a | b |\n|---|---|\n| 1 | 2 |"
    assert report.pct(0.1234) == "12.3"
    assert report.pct(None) == "n/a"
    assert report.interval(0.1, 0.05, 0.2) == "10.0 [5.0, 20.0]"


def test_pool_composition_on_five_hand_made_videos():
    evaluate = load_script("evaluate")
    labels = {
        "happened": np.array([True, True, False, False, False]),
        "duration": np.array([1, 6, 0, 0, 0]),
        "gap_min": np.array([-1, -1, 0, 9, 3]),
        "occluded_fraction": np.array([0, 0.2, 0, 0.6, 0.1]),
        "determinable": np.array([True, True, True, False, True]),
        "observable": np.array([True, False, True, False, False]),
    }
    out = evaluate.composition(labels)
    assert out["events"] == 2
    assert out["events_by_duration"] == {"1": 1, "2": 0, "3-4": 0, "5-8": 1}
    assert out["absent_by_gap"] == {"0-1": 1, "2-3": 1, "4-6": 0, "7+": 1}
    assert list(out["videos_by_occlusion"].values()) == [2, 1, 1, 0, 1]
    assert out["share_observable"] == 0.4
    assert out["share_observable_events"] == 0.5
    assert out["share_observable_absent"] == 1 / 3
    assert out["share_determinable_absent"] == 2 / 3
    assert out["absent_determinable_not_observable"] == 1
    assert out["absent_observable_not_determinable"] == 0


def test_pool_table_splits_the_rejected_absent_videos_by_occluded_frames(tmp_path):
    evaluate = load_script("evaluate")
    report = load_script("report")
    labels = {
        "happened": np.array([False] * 4 + [True]),
        "duration": np.array([0, 0, 0, 0, 2]),
        "gap_min": np.array([5, 6, 7, 8, -1]),
        "occluded_fraction": np.array([0.3, 0.1, 0.0, 0.0, 0.0]),
        "determinable": np.ones(5, dtype=bool),
        "observable": np.array([False, False, False, True, False]),
    }
    out = evaluate.composition(labels)
    assert out["absent_determinable_not_observable"] == 3
    assert out["absent_determinable_not_observable_with_occluded_frame"] == 2
    assert out["absent_determinable_not_observable_without_occluded_frame"] == 1
    write_json(tmp_path / "pool.json", out)
    table = report.section_pool(tmp_path)
    assert "| of those, with an occluded frame | 2 |" in table
    assert "| of those, without an occluded frame | 1 |" in table


def test_without_events_keeps_only_the_videos_that_hold_none():
    efficiency = load_script("efficiency")
    videos = make_set("val", 40)
    clean = efficiency.without_events(videos)
    assert 0 < len(clean) < len(videos)
    assert not clean.happened.any()
    assert len(clean) == int((~videos.happened).sum())


def test_every_mutant_targets_exactly_one_place():
    mutants = load_script("mutants")
    for name, filename, old, new in mutants.MUTANTS:
        text = mutants.source_path(ROOT, filename).read_text()
        assert text.count(old) == 1, name
        assert old != new, name


# a stand-in interpreter: it records its arguments and saves the checkpoint
FAKE_PYTHON = """#!/bin/sh
echo "$*" >> "$FAKE_LOG"
shift
while [ $# -gt 0 ]; do
  case "$1" in
    --kind) kind=$2 ;;
    --n) n=$2 ;;
    --seed) seed=$2 ;;
    --work) work=$2 ;;
  esac
  shift
done
if [ -z "$FAKE_NO_CHECKPOINT" ]; then
  mkdir -p "$work"
  echo weights > "$work/${kind}_n${n}_s${seed}.pt"
fi
"""
GRID_JOBS = [
    (kind, n, seed) for seed in SEEDS for kind in ("window", "clip") for n in (100, 300)
]


def run_grid(tmp_path, work, **extra):
    """Run grid.sh in a clone that already holds a training log of every model."""
    clone = tmp_path / "clone"
    (clone / "results" / "train").mkdir(parents=True, exist_ok=True)
    for job in GRID_JOBS:
        (clone / "results" / "train" / f"{run_name(*job)}.json").write_text("{}")
    fake = tmp_path / "fake_python"
    fake.write_text(FAKE_PYTHON)
    fake.chmod(0o755)
    log = tmp_path / "calls.log"
    log.write_text("")
    env = {key: value for key, value in os.environ.items() if key != "FORCE"}
    env.update(PYTHON=str(fake), FAKE_LOG=str(log), SIZES="100 300")
    env.update(extra)
    done = subprocess.run(
        ["sh", str(ROOT / "scripts" / "grid.sh"), str(work)],
        cwd=clone,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    return done, log.read_text().splitlines()


def save_checkpoints(work, jobs):
    work.mkdir(exist_ok=True)
    for job in jobs:
        (work / f"{run_name(*job)}.pt").write_bytes(b"weights")


def test_grid_trains_every_model_when_only_the_logs_are_there(tmp_path):
    work = tmp_path / "work"
    done, calls = run_grid(tmp_path, work)
    assert done.returncode == 0, done.stderr
    assert calls == [
        f"scripts/train.py --kind {kind} --n {n} --seed {seed} --work {work}"
        for kind, n, seed in GRID_JOBS
    ]
    saved = sorted(path.name for path in work.iterdir())
    assert saved == sorted(f"{run_name(*job)}.pt" for job in GRID_JOBS)


def test_grid_skips_the_models_that_have_a_checkpoint(tmp_path):
    work = tmp_path / "work"
    save_checkpoints(work, GRID_JOBS)
    done, calls = run_grid(tmp_path, work)
    assert done.returncode == 0, done.stderr
    assert calls == []


def test_grid_trains_again_a_model_whose_checkpoint_is_empty_or_missing(tmp_path):
    work = tmp_path / "work"
    save_checkpoints(work, GRID_JOBS)
    (work / f"{run_name('clip', 100, 1)}.pt").write_bytes(b"")
    (work / f"{run_name('window', 300, 2)}.pt").unlink()
    done, calls = run_grid(tmp_path, work)
    assert done.returncode == 0, done.stderr
    assert calls == [
        f"scripts/train.py --kind clip --n 100 --seed 1 --work {work}",
        f"scripts/train.py --kind window --n 300 --seed 2 --work {work}",
    ]


def test_grid_force_trains_every_model_again(tmp_path):
    work = tmp_path / "work"
    save_checkpoints(work, GRID_JOBS)
    done, calls = run_grid(tmp_path, work, FORCE="1")
    assert done.returncode == 0, done.stderr
    assert len(calls) == len(GRID_JOBS)


def test_grid_stops_when_a_job_fails_although_an_old_checkpoint_is_there(tmp_path):
    work = tmp_path / "work"
    save_checkpoints(work, GRID_JOBS)
    done, _ = run_grid(tmp_path, work, PYTHON="false", FORCE="1")
    assert done.returncode != 0


def test_grid_fails_when_a_job_leaves_no_checkpoint(tmp_path):
    done, calls = run_grid(tmp_path, tmp_path / "work", FAKE_NO_CHECKPOINT="1")
    assert done.returncode != 0
    assert "no checkpoint" in done.stderr
    assert len(calls) == 1


def test_train_script_saves_the_checkpoint_that_load_net_reads(tmp_path, monkeypatch):
    train = load_script("train")
    work, logs = tmp_path / "work", tmp_path / "logs"
    argv = ["--kind", "window", "--n", "8", "--seed", "0", "--steps", "2"]
    argv += ["--work", str(work), "--out", str(logs)]
    monkeypatch.setattr(sys, "argv", ["train.py", *argv])
    monkeypatch.setattr(train.torch, "set_num_threads", lambda count: None)
    train.main()
    assert [path.name for path in work.iterdir()] == [f"{run_name('window', 8, 0)}.pt"]
    assert count_parameters(load_net(work, "window", 8, 0)) == 65109
    assert (logs / f"{run_name('window', 8, 0)}.json").exists()


def efficiency_folders(tmp_path):
    work, out = tmp_path / "work", tmp_path / "out"
    work.mkdir()
    out.mkdir()
    return work, out


def write_log(out, n, seed, identity):
    """A run log that holds only its identity, or nothing when identity is None."""
    write_json(
        out / f"run_n{n}_s{seed}.json", {} if identity is None else {"run_id": identity}
    )


def write_scores(efficiency, work, n, seed, identity, clean=False):
    """A score file with one dummy array and the identity, unless it is None."""
    arrays = {"base_window": np.zeros(1)}
    if identity is not None:
        arrays["run_id"] = identity
    np.savez(efficiency.scores_path(work, n, seed, clean), **arrays)


def test_the_run_identity_follows_the_configuration_and_the_seed(monkeypatch):
    efficiency = load_script("efficiency")
    base = efficiency.run_identity(100, 0)
    assert efficiency.run_identity(100, 0) == base
    others = [
        efficiency.run_identity(100, 1),
        efficiency.run_identity(300, 0),
        efficiency.run_identity(100, 0, clean=True),
    ]
    for name, value in (
        ("ALPHA", 0.1),
        ("UNDECIDED_SHARE", 0.2),
        ("CALIBRATION", 700),
        ("UNLABELLED", 4000),
        ("CHUNK", 500),
        ("EXTRA_CAP", 2000),
        ("TEST_VIDEOS", 1000),
    ):
        with monkeypatch.context() as patched:
            patched.setattr(efficiency, name, value)
            others.append(efficiency.run_identity(100, 0))
    with monkeypatch.context() as patched:
        patched.setitem(efficiency.STEPS, 100, 601)
        others.append(efficiency.run_identity(100, 0))
    assert len({base, *others}) == 1 + len(others)


def test_the_control_keeps_its_scores_apart_from_the_main_scores(tmp_path):
    efficiency = load_script("efficiency")
    paths = [
        efficiency.scores_path(tmp_path, n, seed, clean)
        for n, seed, clean in product((100, 300), SEEDS, (False, True))
    ]
    assert len(set(paths)) == len(paths)
    assert paths[0].name == "eff_n100_s0.npz"
    assert paths[1].name == "eff_clean_n100_s0.npz"


def test_a_run_is_done_only_with_its_log_and_its_scores(tmp_path):
    efficiency = load_script("efficiency")
    work, out = efficiency_folders(tmp_path)
    mine = efficiency.run_identity(100, 0)
    assert not efficiency.run_is_done(work, out, 100, 0)
    write_log(out, 100, 0, mine)
    assert not efficiency.run_is_done(work, out, 100, 0)
    (out / "run_n100_s0.json").unlink()
    write_scores(efficiency, work, 100, 0, mine)
    assert not efficiency.run_is_done(work, out, 100, 0)
    write_log(out, 100, 0, mine)
    assert efficiency.run_is_done(work, out, 100, 0)
    assert not efficiency.run_is_done(work, out, 100, 0, clean=True)
    assert not efficiency.run_is_done(work, out, 100, 1)


@pytest.mark.parametrize(
    ("logged", "scored"),
    [
        ("other", "mine"),
        ("mine", "other"),
        (None, "mine"),
        ("mine", None),
        (None, None),
        ("other", "other"),
    ],
)
def test_a_run_is_not_done_when_its_files_do_not_carry_its_identity(
    tmp_path, logged, scored
):
    efficiency = load_script("efficiency")
    work, out = efficiency_folders(tmp_path)
    names = {"mine": efficiency.run_identity(100, 0), "other": "0123456789abcdef"}
    write_log(out, 100, 0, names.get(logged))
    write_scores(efficiency, work, 100, 0, names.get(scored))
    assert not efficiency.run_is_done(work, out, 100, 0)


def test_all_runs_again_every_run_that_is_not_done(tmp_path, monkeypatch):
    efficiency = load_script("efficiency")
    work, out = efficiency_folders(tmp_path)
    pairs = list(product(efficiency.SIZES, SEEDS))
    for n, seed in pairs:
        identity = efficiency.run_identity(n, seed)
        write_log(out, n, seed, identity)
        write_scores(efficiency, work, n, seed, identity)
    efficiency.scores_path(work, 100, 0).unlink()
    write_log(out, 100, 1, efficiency.run_identity(300, 1))
    write_log(out, 300, 2, None)
    ran = []
    monkeypatch.setattr(
        efficiency, "run_one", lambda w, o, n, seed, clean=False: ran.append((n, seed))
    )
    assert efficiency.run_missing(work, out) == ran
    assert ran == [(100, 0), (100, 1), (300, 2)]


def test_aggregate_stops_without_scores_and_keeps_the_summary(tmp_path):
    efficiency = load_script("efficiency")
    work, out = efficiency_folders(tmp_path)
    summary = out / "efficiency_summary.json"
    before = '{"100": {"auc_difference_mean": -0.03}}\n'
    summary.write_text(before)
    with pytest.raises(SystemExit) as stop:
        efficiency.aggregate(work, out)
    assert stop.value.code
    for seed in (0, 1):
        (work / f"eff_n100_s{seed}.npz").write_bytes(b"")
    with pytest.raises(SystemExit) as stop:
        efficiency.aggregate(work, out)
    assert "eff_n100_s2.npz" in str(stop.value.code)
    assert summary.read_text() == before


def test_all_with_logs_but_no_scores_fails_and_keeps_the_summary(tmp_path, monkeypatch):
    efficiency = load_script("efficiency")
    work, out = efficiency_folders(tmp_path)
    for n, seed in product(efficiency.SIZES, SEEDS):
        (out / f"run_n{n}_s{seed}.json").write_text("{}")
    summary = out / "efficiency_summary.json"
    summary.write_text('{"100": {}}\n')
    argv = ["efficiency.py", "all", "--work", str(work), "--out", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(efficiency.torch, "set_num_threads", lambda count: None)
    with pytest.raises(FileNotFoundError):
        efficiency.main()
    assert summary.read_text() == '{"100": {}}\n'


def tiny_test_set(efficiency, monkeypatch, videos=24):
    """The test stream shrunk to a few videos, with a short bootstrap."""
    monkeypatch.setattr(efficiency, "TEST_VIDEOS", videos)
    monkeypatch.setattr(efficiency, "REPS", 40)
    return make_set("test", videos)


def save_scores(efficiency, work, out, **scores):
    """The same scores for the three seeds of N = 100, and the logs of those runs."""
    for seed in SEEDS:
        identity = efficiency.run_identity(100, seed)
        np.savez(efficiency.scores_path(work, 100, seed), run_id=identity, **scores)
        write_log(out, 100, seed, identity)


def test_aggregate_resamples_whole_test_videos_with_all_their_windows(
    tmp_path, monkeypatch
):
    efficiency = load_script("efficiency")
    test = tiny_test_set(efficiency, monkeypatch)
    windows = len(window_table(test)[0])
    work, out = efficiency_folders(tmp_path)
    save_scores(
        efficiency,
        work,
        out,
        base_window=np.arange(windows, dtype=float),
        aug_window=np.arange(windows, dtype=float),
        base_clip=np.zeros(len(test)),
        aug_clip=np.zeros(len(test)),
    )
    units = []
    real = efficiency.bootstrap_difference

    def spy(metric, scores_a, scores_b, counts, rng, reps=1000):
        units.append(np.asarray(counts).tolist())
        return real(metric, scores_a, scores_b, counts, rng, reps)

    monkeypatch.setattr(efficiency, "bootstrap_difference", spy)
    efficiency.aggregate(work, out)
    # clips of 16 to 24 frames hold (frames - 8) // 2 + 1 windows of 8 frames
    assert units[0] == ((test.length - 8) // 2 + 1).tolist()
    assert units[1] == [1] * len(test)


def test_aggregate_gives_the_gain_of_the_second_detector_over_the_first(
    tmp_path, monkeypatch
):
    efficiency = load_script("efficiency")
    test = tiny_test_set(efficiency, monkeypatch)
    labels = window_table(test)[2].astype(float)
    hidden = ~test.observable
    assert (test.observable & test.happened).any()
    assert (hidden & ~test.happened).sum() >= 3
    work, out = efficiency_folders(tmp_path)
    save_scores(
        efficiency,
        work,
        out,
        base_window=-labels,
        aug_window=labels,
        base_clip=np.where(hidden, 5.0, -1.0),
        aug_clip=np.where(test.happened, 1.0, -1.0),
    )
    efficiency.aggregate(work, out)
    summary = json.loads((out / "efficiency_summary.json").read_text())["100"]
    assert summary["auc_difference_per_seed"] == [1.0, 1.0, 1.0]
    assert summary["auc_difference_mean"] == 1.0
    assert summary["run_ids"] == [efficiency.run_identity(100, s) for s in SEEDS]
    assert summary["auc_difference_interval"] == [1.0, 1.0]
    # the first detector certifies every observable video, the second none that holds
    # an event, so the miss rate falls from the observable share of the events to 0
    first_miss = (test.observable & test.happened).sum() / test.happened.sum()
    assert summary["false_absence_difference_per_seed"] == pytest.approx(
        [-first_miss] * 3
    )
    assert summary["false_absence_difference_mean"] == pytest.approx(-first_miss)
    low, high = summary["false_absence_difference_interval"]
    assert -1.0 <= low <= high <= 0.0
    assert low < high


def test_aggregate_skips_the_draws_without_both_classes_and_counts_them(
    tmp_path, monkeypatch
):
    efficiency = load_script("efficiency")
    test = tiny_test_set(efficiency, monkeypatch, videos=2)
    # one absent video and one video with an event: a draw of the absent video
    # twice has no positive window and no event, the other three draws have both
    assert test.happened.tolist() == [False, True]
    windows = len(window_table(test)[0])
    work, out = efficiency_folders(tmp_path)
    save_scores(
        efficiency,
        work,
        out,
        base_window=np.arange(windows, dtype=float),
        aug_window=-np.arange(windows, dtype=float),
        base_clip=np.array([0.0, 1.0]),
        aug_clip=np.array([1.0, 0.0]),
    )
    efficiency.aggregate(work, out)
    summary = json.loads((out / "efficiency_summary.json").read_text())["100"]
    for key in ("auc_difference", "false_absence_difference"):
        assert 0 < summary[f"{key}_skipped_draws"] < efficiency.REPS
        assert all(np.isfinite(summary[f"{key}_interval"]))


@pytest.mark.parametrize(
    "fault",
    ["log of another run", "log without identity", "scores without identity", "no log"],
)
def test_aggregate_refuses_a_run_whose_log_and_scores_do_not_match(
    tmp_path, monkeypatch, fault
):
    efficiency = load_script("efficiency")
    test = tiny_test_set(efficiency, monkeypatch)
    windows = len(window_table(test)[0])
    work, out = efficiency_folders(tmp_path)
    save_scores(
        efficiency,
        work,
        out,
        base_window=np.arange(windows, dtype=float),
        aug_window=np.arange(windows, dtype=float),
        base_clip=np.zeros(len(test)),
        aug_clip=np.zeros(len(test)),
    )
    summary = out / "efficiency_summary.json"
    summary.write_text("old\n")
    if fault == "log of another run":
        write_log(out, 100, 1, "0123456789abcdef")
    elif fault == "log without identity":
        write_log(out, 100, 1, None)
    elif fault == "scores without identity":
        write_scores(efficiency, work, 100, 1, None)
    else:
        (out / "run_n100_s1.json").unlink()
    with pytest.raises(SystemExit) as stop:
        efficiency.aggregate(work, out)
    assert "N = 100, seed 1" in str(stop.value.code)
    assert summary.read_text() == "old\n"


def test_aggregate_stops_when_the_whole_test_set_has_one_class_of_windows(
    tmp_path, monkeypatch
):
    efficiency = load_script("efficiency")
    test = tiny_test_set(efficiency, monkeypatch, videos=1)
    assert not test.happened.any()
    windows = len(window_table(test)[0])
    work, out = efficiency_folders(tmp_path)
    scores = np.arange(windows, dtype=float)
    save_scores(
        efficiency,
        work,
        out,
        base_window=scores,
        aug_window=scores,
        base_clip=np.zeros(1),
        aug_clip=np.zeros(1),
    )
    with pytest.raises(ValueError, match="both classes"):
        efficiency.aggregate(work, out)


def alternating_scores(net, videos):
    """Window scores rise evenly; every other video scores low, the rest high."""
    windows = len(window_table(videos)[0])
    clip = np.where(np.arange(len(videos)) % 2 == 0, -1.0, 1.0)
    return np.linspace(-1.0, 1.0, windows), None, clip


@pytest.mark.parametrize("clean", [False, True])
def test_a_run_logs_its_extras_and_the_events_among_them(tmp_path, monkeypatch, clean):
    efficiency = load_script("efficiency")
    tiny_test_set(efficiency, monkeypatch, 16)
    for name, value in (("CALIBRATION", 20), ("UNLABELLED", 80), ("CHUNK", 40)):
        monkeypatch.setattr(efficiency, name, value)
    trained = []

    def train(videos, steps, seed, n_labelled=None):
        trained.append((len(videos), n_labelled))
        return None, []

    monkeypatch.setattr(efficiency, "STEPS", {8: 1})
    monkeypatch.setattr(efficiency, "load_net", lambda *args: None)
    monkeypatch.setattr(efficiency, "window_logits", alternating_scores)
    monkeypatch.setattr(efficiency, "conformal_threshold", lambda *args: 0.0)
    monkeypatch.setattr(efficiency, "train_window_detector", train)
    # certified: low score and observable, so even places in each chunk
    certified = []
    for start in (0, 40):
        chunk = make_set("unlabelled", 40, start)
        certified.append(chunk.take((np.arange(40) % 2 == 0) & chunk.observable))
    holding = sum(int(c.happened.sum()) for c in certified)
    assert 0 < holding < sum(len(c) for c in certified)
    extras = [c.take(~c.happened) if clean else c for c in certified]
    work, out = efficiency_folders(tmp_path)
    efficiency.run_one(work, out, 8, 0, clean)
    log = json.loads((out / "run_n8_s0.json").read_text())
    scores = np.load(efficiency.scores_path(work, 8, 0, clean))
    assert (
        str(scores["run_id"]) == log["run_id"] == efficiency.run_identity(8, 0, clean)
    )
    assert log["certified"] == sum(len(c) for c in certified)
    assert log["certified_that_hold_an_event"] == holding
    assert log["extras_used"] == sum(len(e) for e in extras)
    assert log["extras_that_hold_an_event"] == (0 if clean else holding)
    assert log["extra_windows"] == sum(((e.length - 8) // 2 + 1).sum() for e in extras)
    assert (log["extra_windows_with_contact"] == 0) == clean
    assert trained == [(8 + log["extras_used"], 8)]


def test_certify_pool_keeps_the_observable_videos_scoring_at_most_lambda(monkeypatch):
    efficiency = load_script("efficiency")
    monkeypatch.setattr(efficiency, "UNLABELLED", 80)
    monkeypatch.setattr(efficiency, "CHUNK", 40)
    monkeypatch.setattr(efficiency, "window_logits", alternating_scores)
    extras, seen, certified, holding = efficiency.certify_pool(None, 0.0)
    chunks = [make_set("unlabelled", 40, start) for start in (0, 40)]
    low = np.arange(40) % 2 == 0
    for chunk in chunks:  # every pair of low or high score and observable or not
        assert (low & chunk.observable).any()
        assert (low & ~chunk.observable).any()
        assert (~low & chunk.observable).any()
        assert (~low & ~chunk.observable).any()
    kept = [chunk.take(low & chunk.observable) for chunk in chunks]
    assert seen == 80
    assert certified == sum(len(k) for k in kept)
    assert holding == sum(int(k.happened.sum()) for k in kept)
    assert np.array_equal(extras.frames, np.concatenate([k.frames for k in kept]))


def test_certify_pool_keeps_at_most_the_cap_but_counts_every_certified_video(
    monkeypatch,
):
    efficiency = load_script("efficiency")
    monkeypatch.setattr(efficiency, "UNLABELLED", 80)
    monkeypatch.setattr(efficiency, "CHUNK", 40)
    monkeypatch.setattr(efficiency, "EXTRA_CAP", 3)
    monkeypatch.setattr(efficiency, "window_logits", alternating_scores)
    extras, _, certified, _ = efficiency.certify_pool(None, 0.0)
    first = make_set("unlabelled", 40, 0)
    first_kept = np.flatnonzero((np.arange(40) % 2 == 0) & first.observable)
    assert len(first_kept) > 3
    assert certified > 3
    assert np.array_equal(extras.frames, first.take(first_kept[:3]).frames)


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def verdict_results(tmp_path, risk_means):
    """Result files with the keys that the verdict table reads, three seeds alike."""
    cell = {"k": 30, "n": 100}
    plain = {
        f"clip_n1000_s{s}": {"false_absence_by_duration": {"1": cell, "2": cell}}
        for s in SEEDS
    }
    row = {
        "risk_resplit_mc_se": 0.001,
        "share_risk_above_alpha": 0.4,
        "risk_by_duration": {"1": {"mean": 0.2, "resplit_mc_se": 0.002}},
        "undecided_occlusion_spearman": 0.9,
    }
    conformal = {
        f"window_n1000_s{s}": {
            alpha: dict(row, alpha=float(alpha), risk_mean=mean)
            for alpha, mean in zip(("0.01", "0.05", "0.1"), risk_means, strict=True)
        }
        for s in SEEDS
    }
    summary = {"100": {"auc_difference_mean": 0.03, "auc_difference_interval": [0, 1]}}
    write_json(tmp_path / "plain_classifier.json", plain)
    write_json(tmp_path / "conformal.json", conformal)
    write_json(tmp_path / "efficiency" / "efficiency_summary.json", summary)
    return tmp_path


def table_row(table, first_cell):
    return next(r for r in table.splitlines() if r.startswith(f"| {first_cell} |"))


def test_verdict_table_reads_h2_with_and_without_tolerance(tmp_path):
    report = load_script("report")
    results = verdict_results(tmp_path, [0.0101, 0.049, 0.099])
    table = report.section_verdicts(results)
    assert "| inconclusive |" in table_row(table, "H2")
    strict = table_row(table, "H2, no tolerance")
    assert "| contradicted |" in strict
    assert "s0 alpha 0.01: 1.01 against 1.00; s1 alpha 0.01" in strict
    assert "alpha 0.05" not in strict
    assert "(re-split se 0.20)" in table_row(table, "H3")


def test_verdict_table_says_when_no_mean_is_above_alpha(tmp_path):
    report = load_script("report")
    results = verdict_results(tmp_path, [0.009, 0.049, 0.099])
    strict = table_row(report.section_verdicts(results), "H2, no tolerance")
    assert "| supported | no mean above alpha |" in strict


def run_log(**fields):
    """An efficiency run log with every key the report reads, some overridden."""
    log = {
        "auc_base": 0.8,
        "auc_with_extras": 0.6,
        "false_absence_base": 0.01,
        "false_absence_with_extras": 0.05,
        "extras_used": 100,
        "extras_that_hold_an_event": 10,
        "extra_windows": 700,
        "extra_windows_with_contact": 5,
        "certified": 1000,
        "certified_that_hold_an_event": 500,
    }
    return {**log, **fields}


def three_logs():
    return [
        run_log(),
        run_log(
            auc_base=0.7,
            auc_with_extras=0.5,
            false_absence_base=0.02,
            false_absence_with_extras=0.06,
            extras_used=200,
            extras_that_hold_an_event=20,
            extra_windows_with_contact=7,
        ),
        run_log(
            auc_base=0.6,
            auc_with_extras=0.4,
            false_absence_base=0.03,
            false_absence_with_extras=0.07,
            extras_used=300,
            extras_that_hold_an_event=0,
            extra_windows_with_contact=9,
        ),
    ]


def write_efficiency(root, logs, folder="efficiency", ids=None):
    """Three run logs of N = 100 and the summary that aggregates their scores."""
    cell = {
        "auc_difference_mean": -0.2,
        "auc_difference_interval": [-0.25, -0.15],
        "false_absence_difference_mean": 0.04,
        "false_absence_difference_interval": [0.03, 0.05],
        "auc_difference_per_seed": [
            log["auc_with_extras"] - log["auc_base"] for log in logs
        ],
        "false_absence_difference_per_seed": [
            log["false_absence_with_extras"] - log["false_absence_base"] for log in logs
        ],
    }
    if ids:
        cell["run_ids"] = ids
        logs = [{**log, "run_id": i} for log, i in zip(logs, ids, strict=True)]
    for seed, log in enumerate(logs):
        write_json(root / folder / f"run_n100_s{seed}.json", log)
    write_json(root / folder / "efficiency_summary.json", {"100": cell})


def patch_log(root, seed, folder="efficiency", **fields):
    """Change keys of a written run log; a value of None removes the key."""
    path = root / folder / f"run_n100_s{seed}.json"
    log = json.loads(path.read_text())
    for key, value in fields.items():
        if value is None:
            log.pop(key, None)
        else:
            log[key] = value
    path.write_text(json.dumps(log))


IDS = ["aaaaaaaaaaaaaaaa", "bbbbbbbbbbbbbbbb", "cccccccccccccccc"]


def write_grey_windows(root, negatives, n=100):
    """A grey_windows.json that holds the negative windows of each seed's videos."""
    labelled = {str(seed): {"negative_windows": k} for seed, k in enumerate(negatives)}
    write_json(root / "grey_windows.json", {"n": n, "labelled": labelled})


def write_extras_runs(root):
    """Main and control logs of N = 100: 70 and 56 extra windows, plus the seed."""
    for folder, videos, windows, contact in (
        ("efficiency", 10, 70, 4),
        ("efficiency_clean", 8, 56, 0),
    ):
        logs = [
            run_log(
                extras_used=videos + seed,
                extra_windows=windows + seed,
                extra_windows_with_contact=contact,
            )
            for seed in SEEDS
        ]
        write_efficiency(root, logs, folder)


def test_extras_table_puts_the_main_and_control_counts_side_by_side(tmp_path):
    report = load_script("report")
    write_extras_runs(tmp_path)
    write_grey_windows(tmp_path, [30, 29, 18])
    rows = report.section_extras(tmp_path).splitlines()
    # labelled negatives over labelled plus extra windows: 30 / 100 and 30 / 86 for
    # seed 0, 29 / 100 and 29 / 86 for seed 1, 18 / 90 and 18 / 76 for seed 2
    assert rows[2] == "| 0 | 10 | 8 | 70 | 56 | 4 | 0 | 30 | 30.0 | 34.9 |"
    assert rows[3] == "| 1 | 11 | 9 | 71 | 57 | 4 | 0 | 29 | 29.0 | 33.7 |"
    assert rows[4] == "| 2 | 12 | 10 | 72 | 58 | 4 | 0 | 18 | 20.0 | 23.7 |"
    assert len(rows) == 5


def test_extras_table_needs_the_negative_windows_of_the_100_labelled_videos(tmp_path):
    report = load_script("report")
    write_extras_runs(tmp_path)
    with pytest.raises(SystemExit) as stop:
        report.section_extras(tmp_path)
    assert "grey_windows.json is missing" in str(stop.value.code)
    write_grey_windows(tmp_path, [30, 29, 18], n=300)
    with pytest.raises(SystemExit) as stop:
        report.section_extras(tmp_path)
    assert "300 labelled videos, not 100" in str(stop.value.code)


def test_efficiency_table_gives_the_share_of_the_extras_that_hold_an_event(tmp_path):
    report = load_script("report")
    write_efficiency(tmp_path, three_logs())
    row = table_row(report.section_efficiency(tmp_path), 100)
    assert row == (
        "| 100 | 0.7000 | 0.5000 | -0.2000 [-0.2500, -0.1500] | 2.0 to 6.0 "
        "| +4.0 [+3.0, +5.0] | 200 | 6.67 | 7 |"
    )


def test_efficiency_table_says_so_when_there_is_no_summary(tmp_path):
    report = load_script("report")
    assert report.section_efficiency(tmp_path) == "no efficiency results"
    assert report.section_extras(tmp_path).count("\n") == 1


@pytest.mark.parametrize(
    ("seed", "field", "value"),
    [
        (0, "auc_with_extras", 0.8),
        (1, "auc_base", 0.55),
        (2, "false_absence_base", 0.0),
        (1, "false_absence_with_extras", 0.0),
    ],
)
def test_report_refuses_a_log_that_does_not_reproduce_the_summary_gain(
    tmp_path, seed, field, value
):
    report = load_script("report")
    write_efficiency(tmp_path, three_logs())
    patch_log(tmp_path, seed, **{field: value})
    with pytest.raises(SystemExit) as stop:
        report.section_efficiency(tmp_path)
    message = str(stop.value.code)
    assert f"seed {seed}" in message
    assert "different runs" in message


def test_report_accepts_a_gain_that_is_off_by_less_than_a_billionth(tmp_path):
    report = load_script("report")
    write_efficiency(tmp_path, three_logs())
    patch_log(tmp_path, 0, auc_with_extras=0.6 + 5e-10)
    assert table_row(report.section_efficiency(tmp_path), 100)
    patch_log(tmp_path, 0, auc_with_extras=0.6 + 2e-9)
    with pytest.raises(SystemExit):
        report.section_efficiency(tmp_path)


def test_report_reads_logs_that_carry_the_identities_of_the_summary(tmp_path):
    report = load_script("report")
    write_efficiency(tmp_path, three_logs(), ids=IDS)
    assert table_row(report.section_efficiency(tmp_path), 100)


@pytest.mark.parametrize("identity", ["dddddddddddddddd", None])
def test_report_refuses_a_log_whose_identity_is_not_the_one_in_the_summary(
    tmp_path, identity
):
    report = load_script("report")
    write_efficiency(tmp_path, three_logs(), ids=IDS)
    patch_log(tmp_path, 1, run_id=identity)
    with pytest.raises(SystemExit) as stop:
        report.section_efficiency(tmp_path)
    assert "run identities" in str(stop.value.code)
    assert str(identity) in str(stop.value.code)


def test_report_refuses_logs_with_an_identity_next_to_a_summary_that_has_none(
    tmp_path,
):
    report = load_script("report")
    write_efficiency(tmp_path, three_logs())
    patch_log(tmp_path, 2, run_id="cccccccccccccccc")
    with pytest.raises(SystemExit) as stop:
        report.section_efficiency(tmp_path)
    assert "aggregate again" in str(stop.value.code)


def test_report_stops_when_a_run_log_is_missing(tmp_path):
    report = load_script("report")
    write_efficiency(tmp_path, three_logs())
    (tmp_path / "efficiency" / "run_n100_s2.json").unlink()
    with pytest.raises(SystemExit) as stop:
        report.section_efficiency(tmp_path)
    assert "run_n100_s2.json" in str(stop.value.code)


def test_extras_table_refuses_the_logs_of_another_run_too(tmp_path):
    report = load_script("report")
    write_efficiency(tmp_path, three_logs())
    write_efficiency(tmp_path, three_logs(), "efficiency_clean")
    patch_log(tmp_path, 1, "efficiency_clean", auc_with_extras=0.9)
    with pytest.raises(SystemExit):
        report.section_extras(tmp_path)


def test_duration_column_tells_none_from_not_established():
    report = load_script("report")

    def cell(shortest, *means):
        bins = dict(zip(("1", "2", "3-4", "5-8"), means, strict=True))
        return {
            "shortest_safe_duration": shortest,
            "risk_by_duration": {b: {"mean": m} for b, m in bins.items()},
        }

    assert report.shortest_duration(cell("3-4", 0.3, 0.1, 0.02, 0.0)) == "3-4"
    assert report.shortest_duration(cell(None, 0.3, 0.1, 0.06, 0.2)) == "none"
    unmeasured = cell(None, 0.3, 0.1, 0.02, None)
    assert report.shortest_duration(unmeasured) == "not established"
    # the longest bin is measured and above alpha, so no duration is safe whatever
    # the first bin holds
    assert report.shortest_duration(cell(None, None, 0.1, 0.06, 0.2)) == "none"


def test_shortcut_table_shows_each_auc_with_its_interval_and_the_motion_by_kind(
    tmp_path,
):
    report = load_script("report")

    def cell(rows, positive, auc, low, high, blue):
        return {
            "rows": rows,
            "positive": positive,
            "auc": auc,
            "interval": [low, high],
            "auc_blue_displacement": blue,
        }

    study = {
        "clip": {
            "clean": cell(1375, 681, 0.66512, 0.63631, 0.69302, 0.67037),
            "all": cell(2000, 995, 0.67427, 0.65015, 0.69776, 0.67677),
        },
        "window": {
            "clean": cell(6839, 1186, 0.63266, 0.6086, 0.65727, 0.62909),
            "all": cell(14013, 4599, 0.62568, 0.60868, 0.64333, 0.61561),
        },
        "blue_displacement_by_kind": {
            "event": {"clips": 681, "mean": 2.508},
            "near_miss": {"clips": 546, "mean": 1.883},
            "far": {"clips": 148, "mean": 1.404},
        },
    }
    write_json(tmp_path / "shortcut.json", study)
    text = report.section_shortcut(tmp_path)
    assert table_row(text, "clips, no contact or grey in the first 3 frames") == (
        "| clips, no contact or grey in the first 3 frames | 1375 | 681 "
        "| 0.665 [0.636, 0.693] | 0.670 |"
    )
    assert table_row(text, "windows, all") == (
        "| windows, all | 14013 | 4599 | 0.626 [0.609, 0.643] | 0.616 |"
    )
    assert table_row(text, "near miss") == "| near miss | 546 | 1.88 |"
    assert table_row(text, "far") == "| far | 148 | 1.40 |"


def test_pooled_cell_shows_the_rate_with_its_clustered_interval():
    report = load_script("report")
    cells = {
        "1": {"k": 3, "n": 6, "rate": 0.5, "lo": 0.2, "hi": 0.8},
        "2": {"k": 0, "n": 0, "rate": None, "lo": None, "hi": None},
    }
    intervals = {"clip": {"false_absence_by_duration": cells}}
    assert report.pooled(intervals, "clip", "false_absence_by_duration", "1") == (
        "50.0 [20.0, 80.0]"
    )
    assert report.pooled(intervals, "clip", "false_absence_by_duration", "2") == "n/a"


def test_pooled_intervals_script_sums_the_seeds_and_resamples_events(
    tmp_path, monkeypatch
):
    script = load_script("pooled_intervals")
    work, out = tmp_path / "work", tmp_path / "out"
    work.mkdir()
    np.savez(
        work / "pool_labels.npz",
        happened=np.array([True] * 4 + [False] * 4),
        duration=np.array([1, 1, 3, 6, 0, 0, 0, 0]),
        occluded_fraction=np.array([0, 0.1, 0.2, 0.6, 0, 0, 0, 0.0]),
    )
    rows = [
        [-1, 2, -0.5, 3, -2, 1, -3, 0.5],
        [-1, -2, 1, 3, -2, 1, -3, 0.5],
        [1, 2, -3, -3, -2, 1, -3, 0.5],
    ]
    for kind, seed in product(("clip", "window"), SEEDS):
        scores = work / f"scores_{run_name(kind, 1000, seed)}.npz"
        np.savez(scores, video=np.array(rows[seed], dtype=float))
    argv = ["pooled_intervals.py", "--work", str(work), "--out", str(out)]
    monkeypatch.setattr(sys, "argv", [*argv, "--reps", "20"])
    script.main()
    study = json.loads((out / "pooled_intervals.json").read_text())
    assert (study["n"], study["reps"]) == (1000, 20)
    for kind in ("clip", "window"):
        by_duration = study[kind]["false_absence_by_duration"]
        assert (by_duration["1"]["k"], by_duration["1"]["n"]) == (3, 6)
        assert by_duration["1"]["rate"] == 0.5
        assert by_duration["2"]["n"] == 0
        assert by_duration["5-8"]["lo"] == by_duration["5-8"]["hi"] == 1 / 3


def test_committed_pooled_counts_equal_the_sum_over_the_seeds():
    plain = json.loads((ROOT / "results" / "plain_classifier.json").read_text())
    pooled = json.loads((ROOT / "results" / "pooled_intervals.json").read_text())
    for kind, key in product(
        ("clip", "window"), ("false_absence_by_duration", "false_absence_by_occlusion")
    ):
        for label, cell in pooled[kind][key].items():
            seeds = [plain[run_name(kind, 1000, s)][key][label] for s in SEEDS]
            assert cell["k"] == sum(c["k"] for c in seeds), (kind, key, label)
            assert cell["n"] == sum(c["n"] for c in seeds), (kind, key, label)
            assert cell["lo"] <= cell["rate"] <= cell["hi"], (kind, key, label)


def test_readme_tables_equal_the_report_output():
    report = load_script("report")
    readme = (ROOT / "README.md").read_text()
    marked = [name for name in report.SECTIONS if f"<!-- table:{name} -->" in readme]
    assert len(marked) == 14
    for name in marked:
        body = report.SECTIONS[name](ROOT / "results")
        assert f"<!-- table:{name} -->\n{body}\n<!-- end:{name} -->" in readme, name


def test_evaluate_stops_without_a_checkpoint_and_writes_nothing(tmp_path, monkeypatch):
    evaluate = load_script("evaluate")
    work, out = tmp_path / "work", tmp_path / "out"
    work.mkdir()
    argv = ["evaluate.py", "--work", str(work), "--out", str(out), "--sizes", "100"]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as stop:
        evaluate.main()
    assert stop.value.code
    assert not out.exists()
    assert list(work.iterdir()) == []


def test_calibrate_stops_without_scores_and_keeps_the_results(tmp_path, monkeypatch):
    calibrate = load_script("calibrate")
    work, out = tmp_path / "work", tmp_path / "out"
    work.mkdir()
    out.mkdir()
    study = out / "conformal.json"
    study.write_text('{"window_n100_s0":{}}\n')
    argv = ["calibrate.py", "--work", str(work), "--out", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as stop:
        calibrate.main()
    assert stop.value.code
    assert study.read_text() == '{"window_n100_s0":{}}\n'


@pytest.mark.parametrize(("observable", "certified"), [(False, 0.0), (True, 1.0)])
def test_calibrate_reads_which_pool_videos_are_observable(
    tmp_path, monkeypatch, observable, certified
):
    calibrate = load_script("calibrate")
    work, out = tmp_path / "work", tmp_path / "out"
    work.mkdir()
    happened = np.arange(200) % 2 == 0
    labels = {
        "happened": happened,
        "duration": np.where(happened, 3, 0),
        "gap_min": np.where(happened, -1, 5),
        "determinable": np.ones(200, dtype=bool),
        "occluded_fraction": np.zeros(200),
        "observable": np.full(200, observable),
    }
    np.savez(work / "pool_labels.npz", **labels)
    video = np.where(happened, 1.0, -1.0)
    np.savez(work / f"scores_{run_name('window', 100, 0)}.npz", video=video)
    argv = ["calibrate.py", "--work", str(work), "--out", str(out)]
    argv += ["--kinds", "window", "--sizes", "100", "--reps", "5"]
    monkeypatch.setattr(sys, "argv", argv)
    calibrate.main()
    study = json.loads((out / "conformal.json").read_text())
    assert list(study) == ["window_n100_s0"]
    row = study["window_n100_s0"]["0.05"]
    # events score above every absent video, so every observable absent video is
    # certified and no event is, and nothing is certified when none is observable
    assert row["absent_certified"] == certified
    assert row["risk_mean"] == 0.0


def grey_by_window(videos):
    """Whether a grey pixel shows in each window, by a plain loop over the frames."""
    video_idx, starts, _ = window_table(videos)
    return np.array(
        [
            bool((videos.frames[i, s : s + 8] == GREY).any())
            for i, s in zip(video_idx, starts, strict=True)
        ]
    )


def test_grey_windows_script_counts_the_labelled_and_the_accepted_windows(
    tmp_path, monkeypatch
):
    script = load_script("grey_windows")
    monkeypatch.setattr(script, "UNLABELLED", 40)
    monkeypatch.setattr(script, "CHUNK", 20)
    argv = ["grey_windows.py", "--n", "20", "--out", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", argv)
    script.main()
    study = json.loads((tmp_path / "grey_windows.json").read_text())
    assert study["n"] == 20
    for seed in SEEDS:
        videos = make_set(f"train{seed}", 20)
        contact, grey = window_table(videos)[2], grey_by_window(videos)
        assert study["labelled"][str(seed)] == {
            "positive_windows": int(contact.sum()),
            "positive_windows_with_grey": int((contact & grey).sum()),
            "negative_windows": int((~contact).sum()),
            "negative_windows_with_grey": int((~contact & grey).sum()),
        }
    chunks = [make_set("unlabelled", 20, start) for start in (0, 20)]
    accepted = [chunk.take(chunk.observable) for chunk in chunks]
    assert sum(len(a) for a in accepted) > 0
    assert study["unlabelled_accepted"] == {
        "videos": sum(len(a) for a in accepted),
        "windows": sum(len(grey_by_window(a)) for a in accepted),
        "windows_with_grey": sum(int(grey_by_window(a).sum()) for a in accepted),
    }


def still(row, col):
    return np.tile(np.array([row, col]), (16, 1))


def moving(rows, cols):
    return np.stack([np.asarray(rows), np.asarray(cols)], axis=1)


def shortcut_set():
    """Seven hand-built clips of 16 frames; the red square stays at (10, 10)."""
    t = np.arange(16)
    red, grey_corner = still(10, 10), (0, 0, 4, 4)
    videos = [
        # an event from frame 10, the circle slides 1 pixel per frame
        build_video(red, moving(np.full(16, 10), 25 - t)),
        # an event from frame 5, 3 pixels per frame
        build_video(red, moving(np.full(16, 10), np.maximum(28 - 3 * t, 3))),
        build_video(red, still(10, 18)),  # a near miss, gap 2
        # a far pair, gap 9, that moves down 1 pixel per frame together
        build_video(moving(3 + t, np.full(16, 5)), moving(3 + t, np.full(16, 20))),
        build_video(red, still(10, 14)),  # contact in every frame
        build_video(red, still(10, 18), occluder=Occluder(*grey_corner, 1, 5)),
        build_video(red, still(10, 18), occluder=Occluder(*grey_corner, 3, 8)),
    ]
    frames = np.zeros((len(videos), 24, 32, 32), dtype=np.uint8)
    contact = np.zeros((len(videos), 24), dtype=bool)
    for i, video in enumerate(videos):
        frames[i, :16] = video.frames
        contact[i, :16] = video.contact
    return VideoSet(
        frames=frames,
        length=np.full(len(videos), 16),
        contact=contact,
        happened=np.array([v.happened for v in videos]),
        duration=np.array([v.duration for v in videos]),
        gap_min=np.array([v.gap_min for v in videos]),
        determinable=np.array([v.determinable for v in videos]),
        occluded_fraction=np.array([v.occluded_fraction for v in videos]),
        observable=np.array([v.windows_observable for v in videos]),
    )


def test_centroid_and_mean_step_on_hand_made_values():
    shortcut = load_script("shortcut")
    frames = np.zeros((1, 2, 32, 32), dtype=np.uint8)
    frames[0, 0, 4:7, 10:13] = 2  # a 3 by 3 block of blue, centre (5, 11)
    centres = shortcut.centroids(frames, 2)
    assert centres[0, 0].tolist() == [5.0, 11.0]
    assert np.isnan(centres[0, 1]).all()
    nan = np.nan
    path = np.array(
        [
            [[0.0, 0.0], [3.0, 4.0], [3.0, 4.0]],  # steps 5 and 0
            [[0.0, 0.0], [0.0, 3.0], [nan, nan]],  # one known step, 3
            [[0.0, 0.0], [nan, nan], [0.0, 2.0]],  # no known step
        ]
    )
    steps = shortcut.mean_step(path)
    assert steps[:2].tolist() == [2.5, 3.0]
    assert np.isnan(steps[2])


def test_the_shortcut_features_and_clean_spans_of_seven_hand_built_clips():
    shortcut = load_script("shortcut")
    videos = shortcut_set()
    index, first = np.arange(len(videos)), np.zeros(len(videos), dtype=int)
    features = shortcut.span_features(videos, index, first)
    # blue displacement and the displacement of the blue-red offset: the first
    # clip slides 1, the second 3, the near miss stands, the far pair moves
    # together so its offset does not change; the last three do not move
    assert features[:4].tolist() == [[1, 1], [3, 3], [0, 0], [1, 0]]
    assert (features[4:] == 0).all()
    # contact in the first frames (clip 4) or grey there (clip 5) is left out;
    # grey from frame 3 on (clip 6) is not in the first three frames 0, 1, 2
    clean = shortcut.clean_span(videos, index, first)
    assert clean.tolist() == [True, True, True, True, False, False, True]


def test_the_shortcut_windows_are_clean_until_contact_enters_their_first_frames():
    shortcut = load_script("shortcut")
    videos = shortcut_set().take([0])
    video, start, label = shortcut.rows_of(videos, "window")
    assert start.tolist() == [0, 2, 4, 6, 8]
    # contact in the frames 10 to 15 enters the first three frames, 8 to 10, of the
    # last window only
    assert shortcut.clean_span(videos, video, start).tolist() == [True] * 4 + [False]
    assert label.tolist() == [False, False, True, True, True]
    assert shortcut.span_features(videos, video, start)[:4, 0].tolist() == [1.0] * 4


def test_blue_displacement_by_kind_counts_only_the_clean_clips():
    shortcut = load_script("shortcut")
    videos = shortcut_set()
    by_kind = shortcut.displacement_by_kind(videos)
    assert by_kind == {
        "event": {"clips": 2, "mean": 2.0},
        "near_miss": {"clips": 2, "mean": 0.0},
        "far": {"clips": 1, "mean": 1.0},
    }
    # a closest gap of 6 pixels is still a near miss and one of 7 is a far clip
    videos.gap_min[[2, 3]] = [6, 7]
    assert shortcut.displacement_by_kind(videos) == by_kind


def test_logistic_score_rises_with_the_feature_and_fills_a_missing_value():
    shortcut = load_script("shortcut")
    x = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]])
    score = shortcut.fit_logistic(x, [0, 0, 1, 1])
    out = score(np.array([[0.0, 0], [1.0, 0], [1.5, 0], [2.0, 0], [3.0, 0]]))
    assert (np.diff(out) > 0).all()
    # the data are symmetric about 1.5, so the fitted logit is 0 there
    assert out[2] == pytest.approx(0.0, abs=1e-4)
    assert score(np.array([[np.nan, 0.0]]))[0] == pytest.approx(out[2], abs=1e-9)


def test_bootstrap_auc_of_a_perfect_score_is_one_to_one():
    shortcut = load_script("shortcut")
    label = np.array([True, False] * 20)
    video = np.arange(40) // 2
    low, high = shortcut.bootstrap_auc(
        label.astype(float), label, video, np.random.default_rng(0), reps=30
    )
    assert (low, high) == (1.0, 1.0)


class ScriptedPicks:
    """Hands out the given resamples in order, as rng.integers would."""

    def __init__(self, *picks):
        self.picks = [np.asarray(pick) for pick in picks]

    def integers(self, low, high, size):
        pick = self.picks.pop(0)
        assert pick.shape == (size,) and low <= pick.min() and pick.max() < high
        return pick


def test_bootstrap_auc_resamples_whole_videos_with_all_their_rows():
    shortcut = load_script("shortcut")
    video = np.array([0, 0, 1, 1, 1, 2])  # the videos own 2, 3 and 1 rows
    score = np.array([0.1, 0.4, 0.3, 0.2, 0.5, 0.35])
    label = np.array([False, True, True, False, True, False])
    # the picks 1, 1, 2 give the rows 2, 3, 4, 2, 3, 4, 5: the four positives, scoring
    # 0.3, 0.5, 0.3, 0.5, beat the two negatives of 0.2 in all eight pairs and the
    # negative of 0.35 in two of four, so 10 of the 12 pairs are won
    rng = ScriptedPicks([1, 1, 2])
    interval = shortcut.bootstrap_auc(score, label, video, rng, reps=1)
    assert interval == pytest.approx([10 / 12, 10 / 12])


def test_bootstrap_auc_leaves_out_the_draws_that_hold_one_class():
    shortcut = load_script("shortcut")
    label, score = np.array([True, False]), np.array([0.9, 0.1])
    # the draws 0, 0 and 1, 1 hold one class only, 0, 1 and 1, 0 hold both
    rng = ScriptedPicks([0, 0], [0, 1], [1, 1], [1, 0])
    interval = shortcut.bootstrap_auc(score, label, np.array([0, 1]), rng, reps=4)
    assert interval == [1.0, 1.0]
    assert rng.picks == []


def test_bootstrap_auc_interval_is_the_2_5th_to_97_5th_percentile():
    shortcut = load_script("shortcut")
    # each video holds a positive and a negative row: the first scores them 1 and 0,
    # the second 0 and 1, so a draw of the first twice has AUC 1, of the second
    # twice 0, and any mixed draw 0.5 (one win, two ties, one loss out of four)
    video = np.array([0, 0, 1, 1])
    label = np.array([True, False, True, False])
    score = np.array([1.0, 0.0, 0.0, 1.0])
    picks = [[1, 1]] + [[0, 1]] * 38 + [[0, 0]]
    low, high = shortcut.bootstrap_auc(score, label, video, ScriptedPicks(*picks), 40)
    # the sorted draws are one 0, thirty-eight 0.5 and one 1, so the 2.5th percentile
    # lies 0.975 of the way from the first to the second and the 97.5th percentile
    # 0.025 of the way from the 39th to the 40th
    assert low == pytest.approx(0.975 * 0.5)
    assert high == pytest.approx(0.5 + 0.025 * 0.5)


def test_shortcut_cell_scores_the_clean_clips_of_the_hand_built_stream():
    shortcut = load_script("shortcut")
    videos = shortcut_set()
    rng = np.random.default_rng(0)
    cell = shortcut.one_cell(videos, videos, "clip", True, 20, rng)
    assert (cell["rows"], cell["positive"], cell["fit_rows"]) == (5, 2, 5)
    # the blue displacement alone ranks the events 1 and 3 against 0, 1 and 0: five
    # wins and a tie out of six pairs
    assert cell["auc_blue_displacement"] == pytest.approx(5.5 / 6)
    # the offset displacement splits that tie (the event moves its offset, the far
    # pair does not), and the two features separate the five clips
    assert cell["auc"] == 1.0
    all_rows = shortcut.one_cell(videos, videos, "clip", False, 20, rng)
    assert (all_rows["rows"], all_rows["positive"]) == (7, 3)


def clean_spans_by_loop(videos):
    """Clips and windows with no contact and no grey in their first three frames."""
    video_idx, starts, _ = window_table(videos)

    def clean(i, s):
        return not any(
            videos.contact[i, t] or (videos.frames[i, t] == GREY).any()
            for t in range(s, s + 3)
        )

    clips = sum(clean(i, 0) for i in range(len(videos)))
    windows = sum(clean(i, s) for i, s in zip(video_idx, starts, strict=True))
    return clips, windows


def test_shortcut_script_counts_the_clean_clips_and_windows_of_its_streams(
    tmp_path, monkeypatch
):
    shortcut = load_script("shortcut")
    argv = ["shortcut.py", "--out", str(tmp_path), "--fit-videos", "60"]
    argv += ["--test-videos", "60", "--reps", "20"]
    monkeypatch.setattr(sys, "argv", argv)
    shortcut.main()
    study = json.loads((tmp_path / "shortcut.json").read_text())
    test, fit = make_set("test", 60), make_set("val", 60)
    clips, windows = clean_spans_by_loop(test)
    fit_clips, fit_windows = clean_spans_by_loop(fit)
    assert study["clip"]["clean"]["rows"] == clips
    assert study["window"]["clean"]["rows"] == windows
    assert study["clip"]["clean"]["fit_rows"] == fit_clips
    assert study["window"]["clean"]["fit_rows"] == fit_windows
    assert study["clip"]["all"]["rows"] == 60
    assert study["window"]["all"]["rows"] == len(window_table(test)[0])
    assert study["clip"]["all"]["positive"] == int(test.happened.sum())
    assert study["fit"] == {"stream": "val", "videos": 60}
    for level, kind in product(("clip", "window"), ("clean", "all")):
        cell = study[level][kind]
        assert 0.0 <= cell["auc"] <= 1.0
        assert cell["interval"][0] <= cell["interval"][1]
    kinds = study["blue_displacement_by_kind"]
    assert sum(kinds[name]["clips"] for name in kinds) == clips


def test_committed_shortcut_results_record_the_settings_of_the_script():
    shortcut = load_script("shortcut")
    study = json.loads((ROOT / "results" / "shortcut.json").read_text())
    assert study["frames"] == shortcut.FRAMES
    assert study["fit"] == {"stream": "val", "videos": shortcut.FIT_VIDEOS}
    assert study["test"] == {"stream": "test", "videos": shortcut.TEST_VIDEOS}
    assert study["reps"] == shortcut.REPS
    assert (study["ridge"], study["seed"]) == (shortcut.RIDGE, shortcut.SEED)


def test_readme_quotes_the_motion_only_aucs_of_the_results():
    study = json.loads((ROOT / "results" / "shortcut.json").read_text())
    readme = (ROOT / "README.md").read_text()
    clip, window = study["clip"], study["window"]
    low, high = clip["clean"]["interval"]
    clean, everything = f"{clip['clean']['auc']:.3f}", f"{clip['all']['auc']:.3f}"
    assert f"a clip AUC of {clean} (95% interval {low:.3f} to {high:.3f})" in readme
    assert f"and {everything} on all clips" in readme
    both = f"a clip AUC of {clean} and a window AUC of {window['clean']['auc']:.3f}"
    assert both in readme


def test_readme_quotes_the_dilution_ranges_of_the_results():
    results = ROOT / "results"
    counts = json.loads((results / "grey_windows.json").read_text())["labelled"]
    own = [counts[str(seed)]["negative_windows"] for seed in SEEDS]

    def extra_windows(folder):
        paths = [results / folder / f"run_n100_s{seed}.json" for seed in SEEDS]
        return [json.loads(path.read_text())["extra_windows"] for path in paths]

    def shares(extra):
        return [100 * k / (k + e) for k, e in zip(own, extra, strict=True)]

    main, control = extra_windows("efficiency"), extra_windows("efficiency_clean")
    readme = (ROOT / "README.md").read_text()
    assert f"{min(own)} to {max(own)} of them" in readme
    assert f"against {min(main):,} to {max(main):,} extra windows" in readme
    for extra in (main, control):
        low, high = min(shares(extra)), max(shares(extra))
        assert f"{low:.1f} to {high:.1f} percent of the time" in readme


def test_readme_states_the_number_of_hand_made_faults():
    mutants = load_script("mutants")
    readme = (ROOT / "README.md").read_text()
    assert f"applies {len(mutants.MUTANTS)} hand-made faults" in readme
