import importlib.util
import sys
from pathlib import Path

import numpy as np

from absentcert.dataset import make_set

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
