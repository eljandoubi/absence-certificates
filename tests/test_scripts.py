import importlib.util
import json
import os
import subprocess
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pytest

from absentcert.dataset import make_set
from absentcert.models import count_parameters
from absentcert.runs import SEEDS, load_net, run_name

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
        text = (ROOT / "src" / "absentcert" / filename).read_text()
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


def test_grid_fails_when_training_fails_or_leaves_no_checkpoint(tmp_path):
    done, _ = run_grid(tmp_path, tmp_path / "first", PYTHON="false")
    assert done.returncode != 0
    done, calls = run_grid(tmp_path, tmp_path / "second", FAKE_NO_CHECKPOINT="1")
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


def test_a_run_is_done_only_with_its_log_and_its_scores(tmp_path):
    efficiency = load_script("efficiency")
    work, out = efficiency_folders(tmp_path)
    log, scores = out / "run_n100_s0.json", work / "eff_n100_s0.npz"
    assert not efficiency.run_is_done(work, out, 100, 0)
    log.write_text("{}")
    assert not efficiency.run_is_done(work, out, 100, 0)
    log.unlink()
    scores.write_bytes(b"")
    assert not efficiency.run_is_done(work, out, 100, 0)
    log.write_text("{}")
    assert efficiency.run_is_done(work, out, 100, 0)
    assert not efficiency.run_is_done(work, out, 100, 0, clean=True)
    assert not efficiency.run_is_done(work, out, 100, 1)


def test_all_runs_again_every_run_whose_scores_are_missing(tmp_path, monkeypatch):
    efficiency = load_script("efficiency")
    work, out = efficiency_folders(tmp_path)
    pairs = list(product(efficiency.SIZES, SEEDS))
    for n, seed in pairs:
        (out / f"run_n{n}_s{seed}.json").write_text("{}")
    (work / "eff_n100_s0.npz").write_bytes(b"")
    ran = []
    monkeypatch.setattr(
        efficiency, "run_one", lambda w, o, n, seed, clean=False: ran.append((n, seed))
    )
    assert efficiency.run_missing(work, out) == ran
    assert ran == [pair for pair in pairs if pair != (100, 0)]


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


def test_extras_table_puts_the_main_and_control_counts_side_by_side(tmp_path):
    report = load_script("report")
    for folder, videos, windows, contact in (
        ("efficiency", 10, 70, 4),
        ("efficiency_clean", 8, 56, 0),
    ):
        for seed in SEEDS:
            run = {
                "extras_used": videos + seed,
                "extra_windows": windows + seed,
                "extra_windows_with_contact": contact,
            }
            write_json(tmp_path / folder / f"run_n100_s{seed}.json", run)
    rows = report.section_extras(tmp_path).splitlines()
    assert rows[2] == "| 0 | 10 | 8 | 70 | 56 | 4 | 0 |"
    assert rows[4] == "| 2 | 12 | 10 | 72 | 58 | 4 | 0 |"
    assert len(rows) == 5
