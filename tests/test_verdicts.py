import pytest

from absentcert import verdicts


def plain_cell(k1, n1, k2, n2):
    return {
        "false_absence_by_duration": {
            "1": {"k": k1, "n": n1},
            "2": {"k": k2, "n": n2},
        }
    }


def test_h1_follows_the_interval_against_the_threshold():
    high = {f"clip_n1000_s{s}": plain_cell(60, 100, 50, 100) for s in range(3)}
    low = {f"clip_n1000_s{s}": plain_cell(5, 100, 4, 100) for s in range(3)}
    mixed = dict(high)
    mixed["clip_n1000_s2"] = plain_cell(5, 100, 4, 100)
    near = {f"clip_n1000_s{s}": plain_cell(20, 100, 20, 100) for s in range(3)}
    assert verdicts.h1(high, range(3))["verdict"] == verdicts.SUPPORTED
    assert verdicts.h1(low, range(3))["verdict"] == verdicts.CONTRADICTED
    assert verdicts.h1(mixed, range(3))["verdict"] == verdicts.INCONCLUSIVE
    assert verdicts.h1(near, range(3))["verdict"] == verdicts.INCONCLUSIVE


def conformal_row(alpha, mean, se=0.001, share=0.4):
    return {
        "alpha": alpha,
        "risk_mean": mean,
        "risk_resplit_mc_se": se,
        "share_risk_above_alpha": share,
        "risk_by_duration": {"1": {"mean": mean, "resplit_mc_se": se}},
        "undecided_occlusion_spearman": mean,
    }


def conformal(means):
    return {
        f"window_n1000_s{s}": {
            str(a): conformal_row(a, m)
            for a, m in zip((0.01, 0.05, 0.1), means, strict=True)
        }
        for s in range(3)
    }


def test_h2_needs_every_cell_at_or_below_alpha():
    assert verdicts.h2(conformal([0.009, 0.049, 0.099]), range(3))["verdict"] == (
        verdicts.SUPPORTED
    )
    assert verdicts.h2(conformal([0.0101, 0.049, 0.099]), range(3))["verdict"] == (
        verdicts.INCONCLUSIVE
    )
    assert verdicts.h2(conformal([0.009, 0.049, 0.103]), range(3))["verdict"] == (
        verdicts.CONTRADICTED
    )


def test_h2_tolerance_is_counted_in_resplit_standard_errors():
    close = conformal([0.0101, 0.049, 0.099])
    assert verdicts.h2(close, range(3))["verdict"] == verdicts.INCONCLUSIVE
    assert verdicts.h2(close, range(3), tolerance=0)["verdict"] == (
        verdicts.CONTRADICTED
    )
    assert verdicts.h2(close, range(3), tolerance=0.05)["verdict"] == (
        verdicts.CONTRADICTED
    )
    at_alpha = conformal([0.01, 0.05, 0.1])
    assert verdicts.h2(at_alpha, range(3), tolerance=0)["verdict"] == (
        verdicts.SUPPORTED
    )
    assert verdicts.h2(close, range(3))["cells"][0]["mc_se"] == 0.001


def test_h2_with_no_seed_gives_no_verdict():
    assert verdicts.h2(conformal([0.009, 0.049, 0.099]), [])["verdict"] == (
        verdicts.INCONCLUSIVE
    )


def test_h3_compares_the_one_frame_bin_with_alpha():
    assert (
        verdicts.h3(conformal([0, 0.2, 0]), range(3))["verdict"] == verdicts.SUPPORTED
    )
    assert verdicts.h3(conformal([0, 0.05, 0]), range(3))["verdict"] == (
        verdicts.CONTRADICTED
    )
    assert verdicts.h3(conformal([0, 0.051, 0]), range(3))["verdict"] == (
        verdicts.INCONCLUSIVE
    )


def test_h3_needs_a_mean_above_alpha_by_more_than_two_standard_errors():
    # the standard error of conformal_row is 0.001
    assert verdicts.h3(conformal([0, 0.0518, 0]), range(3))["verdict"] == (
        verdicts.INCONCLUSIVE
    )
    assert verdicts.h3(conformal([0, 0.0521, 0]), range(3))["verdict"] == (
        verdicts.SUPPORTED
    )


def test_h4_uses_the_correlation_threshold():
    assert (
        verdicts.h4(conformal([0, 0.9, 0]), range(3))["verdict"] == verdicts.SUPPORTED
    )
    assert verdicts.h4(conformal([0, 0.5, 0]), range(3))["verdict"] == (
        verdicts.CONTRADICTED
    )
    bad = conformal([0, 0.9, 0])
    bad["window_n1000_s0"]["0.05"]["undecided_occlusion_spearman"] = 0.5
    assert verdicts.h4(bad, range(3))["verdict"] == verdicts.INCONCLUSIVE


def test_h4_does_not_count_a_missing_correlation_against_the_claim():
    def with_correlations(*rhos):
        study = conformal([0, 0.9, 0])
        for seed, rho in enumerate(rhos):
            study[f"window_n1000_s{seed}"]["0.05"]["undecided_occlusion_spearman"] = rho
        return study

    missing = with_correlations(None, None, None)
    assert verdicts.h4(missing, range(3))["verdict"] == verdicts.INCONCLUSIVE
    partly = with_correlations(None, 0.5, 0.5)
    assert verdicts.h4(partly, range(3))["verdict"] == verdicts.INCONCLUSIVE
    low = with_correlations(0.5, 0.5, 0.5)
    assert verdicts.h4(low, range(3))["verdict"] == verdicts.CONTRADICTED


@pytest.mark.parametrize(
    ("mean", "interval", "expected"),
    [
        (0.03, [0.01, 0.05], verdicts.SUPPORTED),
        (0.02, [0.01, 0.03], verdicts.SUPPORTED),
        (0.03, [-0.01, 0.07], verdicts.INCONCLUSIVE),
        (0.03, [0.0, 0.06], verdicts.INCONCLUSIVE),
        (0.01, [0.002, 0.018], verdicts.CONTRADICTED),
        (0.025, [-0.005, 0.055], verdicts.INCONCLUSIVE),
        (0.015, [0.002, 0.03], verdicts.INCONCLUSIVE),
    ],
)
def test_h5_needs_a_gain_of_two_points_with_an_interval_above_zero(
    mean, interval, expected
):
    summary = {
        "100": {"auc_difference_mean": mean, "auc_difference_interval": interval}
    }
    assert verdicts.h5(summary)["verdict"] == expected
