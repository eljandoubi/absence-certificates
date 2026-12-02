import warnings

import numpy as np
import pytest

from absentcert.stats import (
    CANNOT_CONCLUDE,
    CERTIFIED_ABSENT,
    HAPPENED,
    auc,
    bootstrap_difference,
    clopper_pearson,
    clustered_rate,
    conformal_threshold,
    decide,
    false_absence_at_undecided,
    upper_bound,
)


@pytest.mark.parametrize(
    ("k", "n", "low", "high"),
    [
        (0, 10, 0.0, 0.3085),
        (1, 10, 0.0025, 0.4450),
        (5, 10, 0.1871, 0.8129),
        (10, 10, 0.6915, 1.0),
        (0, 100, 0.0, 0.0362),
    ],
)
def test_clopper_pearson_matches_published_values(k, n, low, high):
    lower, upper = clopper_pearson(k, n)
    assert lower == pytest.approx(low, abs=1e-4)
    assert upper == pytest.approx(high, abs=1e-4)


def test_one_sided_bound_for_no_failure():
    assert upper_bound(0, 10) == pytest.approx(0.2589, abs=1e-4)
    assert upper_bound(0, 59) == pytest.approx(0.0495, abs=1e-4)
    assert upper_bound(7, 7) == 1.0


def test_threshold_keeps_one_of_nineteen_events_at_alpha_ten_percent():
    scores = 0.05 * np.arange(1, 20)
    lam = conformal_threshold(scores, np.ones(19, dtype=bool), 0.1)
    assert 0.05 <= lam < 0.10
    assert (scores <= lam).sum() == 1


def test_threshold_ignores_unobservable_events_but_counts_them_in_n():
    scores = np.concatenate([[0.01], 0.05 * np.arange(1, 20)])
    observable = np.ones(20, dtype=bool)
    observable[0] = False
    lam = conformal_threshold(scores, observable, 0.1)
    assert 0.05 <= lam < 0.10


def test_threshold_certifies_nothing_when_the_sample_is_too_small():
    assert (
        conformal_threshold(np.linspace(0.1, 0.9, 8), np.ones(8, bool), 0.1) == -np.inf
    )
    lam = conformal_threshold(np.linspace(0.1, 0.9, 9), np.ones(9, bool), 0.1)
    assert lam < 0.1


def test_threshold_at_one_percent_needs_99_events():
    assert (
        conformal_threshold(np.linspace(0.1, 0.9, 98), np.ones(98, bool), 0.01)
        == -np.inf
    )
    lam = conformal_threshold(np.linspace(0.1, 0.9, 99), np.ones(99, bool), 0.01)
    assert lam < 0.1


def test_threshold_is_infinite_when_every_event_may_be_certified():
    scores = np.array([0.2, 0.4, 0.9])
    observable = np.array([True, True, False])
    assert conformal_threshold(scores, observable, 0.9) == np.inf
    lam = conformal_threshold(scores, np.ones(3, bool), 0.5)
    assert (scores <= lam).sum() == 1


def test_three_way_decision_on_hand_made_scores():
    scores = np.array([0.1, 0.5, 0.2, 0.9, 0.3])
    observable = np.array([True, True, False, False, True])
    out = decide(scores, observable, 0.3)
    assert out.tolist() == [
        CERTIFIED_ABSENT,
        HAPPENED,
        CANNOT_CONCLUDE,
        HAPPENED,
        CERTIFIED_ABSENT,
    ]


def test_decision_at_the_two_infinite_thresholds():
    scores = np.array([0.1, 0.5, 0.2])
    observable = np.array([True, False, True])
    assert decide(scores, observable, np.inf).tolist() == [
        CERTIFIED_ABSENT,
        CANNOT_CONCLUDE,
        CERTIFIED_ABSENT,
    ]
    # no threshold could be set: nothing is certified and nothing is flagged
    assert decide(scores, observable, -np.inf).tolist() == [CANNOT_CONCLUDE] * 3


def test_auc_on_hand_computed_cases():
    assert auc([0.1, 0.4, 0.35, 0.8], [0, 0, 1, 1]) == 0.75
    assert auc([1, 1, 1, 1], [0, 1, 0, 1]) == 0.5
    assert auc([0.1, 0.2, 0.3, 0.4], [0, 0, 1, 1]) == 1.0
    with pytest.raises(ValueError):
        auc([0.1, 0.2], [1, 1])


def test_false_absence_at_a_fixed_undecided_share_on_ten_videos():
    scores = np.linspace(0.1, 1.0, 10)
    observable = np.array([1, 0, 1, 0, 1, 1, 0, 1, 1, 1], dtype=bool)
    happened = np.array([1, 1, 0, 1, 1, 0, 1, 0, 1, 1], dtype=bool)
    assert false_absence_at_undecided(scores, observable, happened, 0.2) == 2 / 7
    assert false_absence_at_undecided(scores, observable, happened, 0.0) == 1 / 7
    assert false_absence_at_undecided(scores, observable, happened, 0.5) == 4 / 7


def test_false_absence_is_nan_without_a_warning_when_no_video_holds_an_event():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        miss = false_absence_at_undecided(
            np.array([0.1, 0.2]), np.ones(2, dtype=bool), np.zeros(2, dtype=bool), 0.0
        )
    assert np.isnan(miss)


class ScriptedRng:
    """Hands out the given integer draws in order and checks their shapes."""

    def __init__(self, *draws):
        self.draws = [np.asarray(draw) for draw in draws]

    def integers(self, low, high, size):
        draw = self.draws.pop(0)
        assert draw.shape == np.broadcast_to(0, size).shape
        assert low <= draw.min() and draw.max() < high
        return draw


def test_bootstrap_difference_replays_scripted_draws_of_units_and_seeds():
    counts = np.array([1, 2, 1])  # the units own the rows {0}, {1, 2} and {3}
    scores_b = np.array([[1.0, 2, 3, 4], [10, 20, 30, 40], [100, 200, 300, 400]])
    # draw 1: units 1, 1, 2 give the rows 1, 2, 1, 2, 3, which average 2.8, 28 and 280
    # in the three seeds, and the seeds 0, 2, 2 average to (2.8 + 280 + 280) / 3.
    # draw 2: unit 0 three times gives row 0, 1 in seed 0, 10 in 1 and 100 in 2,
    # and the seeds 2, 0, 1 average to (100 + 1 + 10) / 3.
    rng = ScriptedRng([1, 1, 2], [0, 2, 2], [0, 0, 0], [2, 0, 1])
    out = bootstrap_difference(
        mean_over_picked, np.zeros((3, 4)), scores_b, counts, rng, reps=2
    )
    assert out == pytest.approx([(2.8 + 280 + 280) / 3, (100 + 1 + 10) / 3])
    assert rng.draws == []


def test_bootstrap_difference_skips_the_draws_where_the_metric_is_undefined():
    labels = np.array([True, False])

    def auc_of_picked(scores, picked):
        both = labels[picked].any() and not labels[picked].all()
        return auc(scores[picked], labels[picked]) if both else np.nan

    worse, better = np.array([[0.1, 0.9]]), np.array([[0.9, 0.1]])
    # the units 0, 0 and 1, 1 hold one class only; 0, 1 and 1, 0 hold both
    rng = ScriptedRng([0, 0], [0], [0, 1], [0], [1, 1], [0], [1, 0], [0])
    out = bootstrap_difference(
        auc_of_picked, worse, better, np.ones(2, dtype=int), rng, reps=4
    )
    assert out.tolist() == [1.0, 1.0]
    assert rng.draws == []


def test_bootstrap_difference_is_zero_for_equal_scores_and_large_for_a_perfect_one():
    rng = np.random.default_rng(0)
    counts = np.full(60, 3)
    labels = rng.random(180) < 0.5
    noise = rng.random((3, 180))

    def metric(scores, picked):
        return auc(scores[picked], labels[picked])

    same = bootstrap_difference(metric, noise, noise, counts, rng, reps=50)
    assert np.allclose(same, 0.0)
    perfect = labels[None, :] + 0.01 * noise
    better = bootstrap_difference(metric, noise, perfect, counts, rng, reps=50)
    assert 0.3 < better.mean() < 0.7


def mean_over_picked(scores, picked):
    return scores[picked].mean()


def test_bootstrap_difference_draws_units_with_replacement():
    values = np.arange(50, dtype=float)
    out = bootstrap_difference(
        mean_over_picked,
        np.zeros((1, 50)),
        values[None, :],
        np.ones(50, dtype=int),
        np.random.default_rng(0),
        reps=400,
    )
    # the mean of 50 draws from 0..49 has variance (50**2 - 1) / 12 / 50
    assert out.mean() == pytest.approx(24.5, abs=0.5)
    assert out.std() == pytest.approx(np.sqrt((50**2 - 1) / 12 / 50), rel=0.15)


def test_bootstrap_difference_draws_seeds_with_replacement():
    by_seed = np.repeat([0.0, 10.0, 20.0], 5).reshape(3, 5)
    out = bootstrap_difference(
        mean_over_picked,
        np.zeros((3, 5)),
        by_seed,
        np.ones(5, dtype=int),
        np.random.default_rng(0),
        reps=300,
    )
    # the mean of three draws from {0, 10, 20} has variance (200 / 3) / 3
    assert out.mean() == pytest.approx(10.0, abs=1.0)
    assert out.std() == pytest.approx(np.sqrt(200 / 3 / 3), rel=0.2)


def test_bootstrap_difference_keeps_the_rows_of_a_unit_together():
    counts = np.array([1, 3, 2])
    scores = np.array([[10.0, 20.0, 20.0, 20.0, 30.0, 30.0]])

    def total(scores, picked):
        return scores[picked].sum()

    out = bootstrap_difference(
        total, np.zeros((1, 6)), scores, counts, np.random.default_rng(0), reps=100
    )
    # the units weigh 10, 60 and 60, so three draws weigh 180 - 50 * (units of 10)
    weights = set(out.tolist())
    assert weights <= {30.0, 80.0, 130.0, 180.0}
    assert len(weights) >= 3


def test_clustered_rate_counts_every_outcome_of_every_row():
    outcomes = [[1, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 1]]
    cell = clustered_rate(outcomes, np.random.default_rng(0), reps=50)
    assert (cell["k"], cell["n"]) == (4, 12)
    assert cell["rate"] == pytest.approx(1 / 3)


def test_clustered_rate_of_two_events_is_zero_to_one_when_one_is_always_missed():
    outcomes = [[1, 0], [1, 0], [1, 0]]
    cell = clustered_rate(outcomes, np.random.default_rng(0), reps=2000)
    assert (cell["rate"], cell["lo"], cell["hi"]) == (0.5, 0.0, 1.0)


def test_clustered_rate_has_no_spread_when_every_event_is_alike():
    rng = np.random.default_rng(0)
    missed = clustered_rate(np.ones((3, 20)), rng, reps=100)
    kept = clustered_rate(np.zeros((3, 20)), rng, reps=100)
    assert (missed["rate"], missed["lo"], missed["hi"]) == (1.0, 1.0, 1.0)
    assert (kept["rate"], kept["lo"], kept["hi"]) == (0.0, 0.0, 0.0)
    empty = clustered_rate(np.zeros((3, 0)), rng)
    assert empty == {"k": 0, "n": 0, "rate": None, "lo": None, "hi": None}


def test_clustered_rate_resamples_the_rows_of_an_event_together():
    alike = np.random.default_rng(5).random(60) < 0.3
    three = clustered_rate(np.stack([alike] * 3), np.random.default_rng(1))
    one = clustered_rate(alike[None, :], np.random.default_rng(1))
    assert (three["lo"], three["hi"], three["rate"]) == pytest.approx(
        (one["lo"], one["hi"], one["rate"])
    )
    assert (three["n"], one["n"]) == (180, 60)
    low, high = clopper_pearson(three["k"], three["n"])
    assert three["hi"] - three["lo"] > 1.5 * (high - low)


def test_clustered_rate_interval_is_the_2_5th_to_97_5th_percentile():
    # two events, one missed: a draw of two events averages 0, 0.5 or 1; the
    # 40 draws are one 0, thirty-eight 0.5 and one 1
    picks = [[1, 1]] + [[0, 1]] * 38 + [[0, 0]]
    rng = ScriptedRng(picks)
    cell = clustered_rate([[1, 0]], rng, reps=40)
    assert (cell["k"], cell["n"], cell["rate"]) == (1, 2, 0.5)
    # the sorted draws put the 2.5th percentile 0.975 of the way from the first
    # to the second and the 97.5th percentile 0.025 from the 39th to the 40th
    assert cell["lo"] == pytest.approx(0.975 * 0.5)
    assert cell["hi"] == pytest.approx(0.5 + 0.025 * 0.5)
    assert rng.draws == []
