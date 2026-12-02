import warnings

import numpy as np
import pytest

from absentcert.analysis import (
    ALPHAS,
    called_absent,
    duration_bin,
    evaluate_split,
    gap_bin,
    occlusion_bin,
    occlusion_spearman,
    plain_table,
    pooled_false_absence,
    rate,
    resplit_study,
    shortest_safe_duration,
    summarise,
    to_jsonable,
)
from absentcert.stats import CANNOT_CONCLUDE, CERTIFIED_ABSENT, HAPPENED


def test_bins_on_hand_picked_values():
    assert duration_bin([1, 2, 3, 4, 5, 8]).tolist() == [0, 1, 2, 2, 3, 3]
    fractions = [0.0, 0.1, 0.15, 0.2, 0.3, 0.5, 0.7, 1.0]
    assert occlusion_bin(fractions).tolist() == [0, 1, 1, 2, 2, 3, 4, 4]
    assert gap_bin([0, 1, 2, 3, 4, 6, 7, 12]).tolist() == [0, 0, 1, 1, 2, 2, 3, 3]


def test_rate_reports_counts_and_an_empty_cell():
    cell = rate(0, 10)
    assert cell["rate"] == 0.0
    assert cell["hi"] == pytest.approx(0.3085, abs=1e-4)
    assert rate(0, 0) == {"k": 0, "n": 0, "rate": None, "lo": None, "hi": None}


@pytest.fixture
def eight_videos():
    return {
        "happened": np.array([True] * 4 + [False] * 4),
        "duration": np.array([1, 1, 3, 6, 0, 0, 0, 0]),
        "gap_min": np.array([-1, -1, -1, -1, 0, 5, 8, 2]),
        "occluded_fraction": np.array([0, 0.1, 0.2, 0.6, 0, 0, 0, 0.0]),
        "determinable": np.ones(8, dtype=bool),
    }


def test_plain_table_on_hand_counted_logits(eight_videos):
    logit = np.array([-1, 2, -0.5, 3, -2, 1, -3, 0.5])
    table = plain_table(logit, eight_videos)
    assert table["auc"] == 0.75
    assert (table["false_absence"]["k"], table["false_absence"]["n"]) == (2, 4)
    assert (table["false_presence"]["k"], table["false_presence"]["n"]) == (2, 4)
    by_duration = table["false_absence_by_duration"]
    assert [(c["k"], c["n"]) for c in by_duration.values()] == [
        (1, 2),
        (0, 0),
        (1, 1),
        (0, 1),
    ]
    by_occlusion = table["false_absence_by_occlusion"]
    assert [(c["k"], c["n"]) for c in by_occlusion.values()] == [
        (1, 1),
        (0, 1),
        (1, 1),
        (0, 0),
        (0, 1),
    ]
    by_gap = table["false_presence_by_gap"]
    assert [(c["k"], c["n"]) for c in by_gap.values()] == [
        (0, 1),
        (1, 1),
        (1, 1),
        (0, 1),
    ]


def test_a_logit_of_zero_is_called_absent():
    assert called_absent([-1.0, 0.0, 0.5]).tolist() == [True, True, False]


def test_pooled_false_absence_on_three_hand_counted_rows(eight_videos):
    logits = np.array(
        [
            [-1, 2, -0.5, 3, -2, 1, -3, 0.5],
            [-1, -2, 1, 3, -2, 1, -3, 0.5],
            [1, 2, -3, -3, -2, 1, -3, 0.5],
        ]
    )
    pooled = pooled_false_absence(logits, eight_videos, np.random.default_rng(0), 50)
    by_duration = pooled["false_absence_by_duration"]
    assert [(c["k"], c["n"]) for c in by_duration.values()] == [
        (3, 6),
        (0, 0),
        (2, 3),
        (1, 3),
    ]
    by_occlusion = pooled["false_absence_by_occlusion"]
    assert [(c["k"], c["n"]) for c in by_occlusion.values()] == [
        (2, 3),
        (1, 3),
        (2, 3),
        (0, 0),
        (1, 3),
    ]
    assert by_duration["1"]["rate"] == 0.5
    assert by_duration["2"]["rate"] is None
    only_event = by_duration["5-8"]
    assert only_event["lo"] == only_event["hi"] == only_event["rate"] == 1 / 3


def test_evaluate_split_on_hand_made_decisions():
    labels = {
        "happened": np.array([True, True, True, False, False, False]),
        "duration": np.array([1, 2, 5, 0, 0, 0]),
        "gap_min": np.array([-1, -1, -1, 1, 3, 9]),
        "occluded_fraction": np.array([0, 0, 0.4, 0, 0.2, 0.0]),
        "determinable": np.array([True, True, True, False, True, True]),
    }
    decision = np.array(
        [
            CERTIFIED_ABSENT,
            HAPPENED,
            CANNOT_CONCLUDE,
            CERTIFIED_ABSENT,
            HAPPENED,
            CANNOT_CONCLUDE,
        ]
    )
    out = evaluate_split(decision, labels, np.arange(6))
    assert (out["failures"], out["events"]) == (1, 3)
    assert out["risk"] == pytest.approx(1 / 3)
    assert out["absent_certified"] == pytest.approx(1 / 3)
    assert out["certified_not_determinable"] == 1.0
    assert out["risk_by_duration"][:2] == [1.0, 0.0]
    assert np.isnan(out["risk_by_duration"][2])
    assert out["risk_by_duration"][3] == 0.0
    assert out["videos_by_occlusion"] == [4, 0, 1, 1, 0]
    assert out["flagged_by_occlusion"][0] == 0.25
    assert out["flagged_by_occlusion"][2] == 1.0
    assert out["flagged_by_occlusion"][3] == 0.0
    assert out["certified_by_gap"][0] == 1.0
    assert out["certified_by_gap"][1] == 0.0


def test_evaluate_split_shares_on_ten_hand_counted_videos():
    labels = {
        "happened": np.array([True] * 5 + [False] * 5),
        "duration": np.array([1, 2, 3, 5, 8, 0, 0, 0, 0, 0]),
        "gap_min": np.array([-1, -1, -1, -1, -1, 0, 5, 2, 9, 3]),
        "occluded_fraction": np.array([0, 0, 0.1, 0.2, 0.6, 0, 0, 0.1, 0.4, 0.7]),
        "determinable": np.array([True] * 5 + [False] + [True] * 4),
    }
    decision = np.array(
        [CERTIFIED_ABSENT, HAPPENED, HAPPENED, CANNOT_CONCLUDE, HAPPENED]
        + [CERTIFIED_ABSENT, CERTIFIED_ABSENT, CANNOT_CONCLUDE, HAPPENED]
        + [CANNOT_CONCLUDE]
    )
    out = evaluate_split(decision, labels, np.arange(10))
    assert (out["failures"], out["events"]) == (1, 5)
    assert out["risk"] == pytest.approx(0.2)
    assert out["absent_certified"] == pytest.approx(0.4)
    assert out["absent_flagged"] == pytest.approx(0.2)
    assert out["absent_undecided"] == pytest.approx(0.4)
    assert out["event_detected"] == pytest.approx(0.6)
    assert out["event_undecided"] == pytest.approx(0.2)
    assert out["certified_not_determinable"] == pytest.approx(0.5)
    assert out["risk_by_duration"] == pytest.approx([1.0, 0.0, 0.0, 0.0])
    assert out["videos_by_occlusion"] == [4, 2, 1, 1, 2]
    assert out["undecided_by_occlusion"] == pytest.approx([0.0, 0.5, 1.0, 0.0, 0.5])
    assert out["flagged_by_occlusion"] == pytest.approx([0.25, 0.5, 0.0, 1.0, 0.5])
    certified = out["certified_by_occlusion"]
    assert certified[:2] == pytest.approx([1.0, 0.0])
    assert np.isnan(certified[2])
    assert certified[3:] == pytest.approx([0.0, 0.0])
    assert out["certified_by_gap"] == pytest.approx([1.0, 0.0, 1.0, 0.0])


def test_shortest_safe_duration_needs_every_longer_bin_to_be_safe():
    assert shortest_safe_duration([0.2, 0.06, 0.03, 0.01], 0.05) == "3-4"
    assert shortest_safe_duration([0.2, 0.04, 0.03, 0.01], 0.05) == "2"
    assert shortest_safe_duration([0.01, 0.2, 0.01, 0.01], 0.05) == "3-4"
    assert shortest_safe_duration([0.01, 0.01, 0.01, 0.01], 0.05) == "1"
    assert shortest_safe_duration([0.05, 0.05, 0.05, 0.05], 0.05) == "1"
    assert shortest_safe_duration([0.01, 0.01, 0.01, 0.3], 0.05) is None


def test_an_unmeasured_duration_bin_is_never_safe():
    nan = float("nan")
    assert shortest_safe_duration([0.2, 0.08, 0.03, nan], 0.05) is None
    assert shortest_safe_duration([0.2, 0.08, nan, 0.01], 0.05) == "5-8"
    assert shortest_safe_duration([nan, 0.01, 0.01, 0.01], 0.05) == "2"
    assert shortest_safe_duration([nan] * 4, 0.05) is None


def resplit_rows(risk_by_duration):
    """Re-split rows with every key that summarise reads, and the given bin risks."""
    return [
        {
            "risk": 0.05,
            "upper_bound": 0.1,
            "lambda": 0.5,
            "risk_by_duration": risks,
            "undecided_by_occlusion": [0.1, 0.2, 0.3, 0.4, 0.5],
            "videos_by_occlusion": [100] * 5,
            "flagged_by_occlusion": [0.2] * 5,
            "certified_by_occlusion": [0.3] * 5,
            "certified_by_gap": [0.4] * 4,
            "absent_certified": 0.3,
            "absent_flagged": 0.2,
            "absent_undecided": 0.5,
            "event_detected": 0.6,
            "event_undecided": 0.3,
            "certified_not_determinable": 0.0,
        }
        for risks in risk_by_duration
    ]


def test_duration_standard_error_is_the_sd_over_re_splits_over_their_root():
    rows = resplit_rows([[v, 0.0, 0.0, 0.0] for v in (0.1, 0.2, 0.3, 0.4)])
    cell = summarise(rows, 0.05)["risk_by_duration"]["1"]
    # the four values have mean 0.25 and variance 0.05 / 3
    assert cell["mean"] == pytest.approx(0.25)
    assert cell["resplit_mc_se"] == pytest.approx(np.sqrt(0.05 / 3) / np.sqrt(4))


def test_duration_standard_error_counts_the_re_splits_that_measure_the_bin():
    nan = float("nan")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        rows = resplit_rows([[0.0, 0.0, 0.0, v] for v in (nan, 0.1, nan, 0.3)])
        two = summarise(rows, 0.05)["risk_by_duration"]["5-8"]
        one = summarise(resplit_rows([[0.0] * 3 + [v] for v in (nan, 0.1, nan)]), 0.05)
        none = summarise(resplit_rows([[0.0, 0.0, 0.0, nan]] * 3), 0.05)
    # the values 0.1 and 0.3 have mean 0.2 and variance 0.02, so the error is
    # sqrt(0.02 / 2) = 0.1, not sqrt(0.02 / 4) as with every re-split counted
    assert two["mean"] == pytest.approx(0.2)
    assert two["resplit_mc_se"] == pytest.approx(0.1)
    assert one["risk_by_duration"]["5-8"]["mean"] == pytest.approx(0.1)
    assert np.isnan(one["risk_by_duration"]["5-8"]["resplit_mc_se"])
    assert np.isnan(none["risk_by_duration"]["5-8"]["mean"])
    assert np.isnan(none["risk_by_duration"]["5-8"]["resplit_mc_se"])
    assert none["shortest_safe_duration"] is None


def test_occlusion_spearman_drops_small_bins():
    videos = [100, 100, 100, 100, 100]
    up = occlusion_spearman([0.1, 0.2, 0.3, 0.4, 0.5], videos)
    down = occlusion_spearman([0.5, 0.4, 0.3, 0.2, 0.1], videos)
    assert up == pytest.approx(1.0)
    assert down == pytest.approx(-1.0)
    few = [100, 100, 100, 5, 5]
    assert occlusion_spearman([0.1, 0.2, 0.3, 0.0, 0.0], few) == pytest.approx(1.0)
    assert np.isnan(occlusion_spearman([0.1, 0.2, 0.3], [100, 5, 5]))


def synthetic_pool(n=600, seed=0):
    rng = np.random.default_rng(seed)
    happened = rng.random(n) < 0.5
    scores = np.where(happened, rng.random(n), 0.4 * rng.random(n))
    labels = {
        "happened": happened,
        "duration": np.where(happened, rng.integers(1, 9, n), 0),
        "gap_min": np.where(happened, -1, rng.integers(0, 10, n)),
        "occluded_fraction": np.zeros(n),
        "determinable": np.ones(n, dtype=bool),
    }
    return scores, np.ones(n, dtype=bool), labels


def test_mean_test_risk_over_random_splits_is_close_to_alpha_and_not_above():
    scores, observable, labels = synthetic_pool()
    summary = resplit_study(scores, observable, labels, reps=200)
    for alpha in ALPHAS:
        mean = summary[str(alpha)]["risk_mean"]
        assert mean <= alpha + 0.004
        if alpha >= 0.05:
            assert mean >= alpha - 0.012


def test_resplit_summary_is_reproducible_and_complete():
    scores, observable, labels = synthetic_pool()
    a = resplit_study(scores, observable, labels, reps=20, seed=3)
    b = resplit_study(scores, observable, labels, reps=20, seed=3)
    assert to_jsonable(a) == to_jsonable(b)
    row = a["0.05"]
    assert row["splits"] == 20
    assert set(row["risk_by_duration"]) == {"1", "2", "3-4", "5-8"}
    assert 0.0 <= row["share_risk_above_alpha"] <= 1.0


def test_resplit_standard_errors_are_the_sd_over_re_splits_over_root_reps():
    scores, observable, labels = synthetic_pool()
    row = resplit_study(scores, observable, labels, reps=20, seed=3)["0.05"]
    assert row["risk_resplit_mc_se"] == pytest.approx(row["risk_sd"] / np.sqrt(20))
    assert "risk_se" not in row
    assert set(row["risk_by_duration"]["1"]) == {"mean", "resplit_mc_se"}


def test_json_conversion_turns_nan_into_none_and_numpy_into_python():
    out = to_jsonable(
        {"a": np.float64(0.5), "b": [np.int64(2), np.nan], "c": np.bool_(1)}
    )
    assert out == {"a": 0.5, "b": [2, None], "c": True}
    assert type(out["a"]) is float
    assert type(out["b"][0]) is int
