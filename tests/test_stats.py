import numpy as np
import pytest

from absentcert.stats import (
    CANNOT_CONCLUDE,
    CERTIFIED_ABSENT,
    HAPPENED,
    auc,
    bootstrap_difference,
    clopper_pearson,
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
