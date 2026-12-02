"""Verdicts of the pre-registered hypotheses, from the result tables."""

from .stats import clopper_pearson

SUPPORTED = "supported"
CONTRADICTED = "contradicted"
INCONCLUSIVE = "inconclusive"


def _all(flags) -> bool:
    flags = list(flags)
    return len(flags) > 0 and all(flags)


def h1(plain: dict, seeds, n: int = 1000, threshold: float = 0.20) -> dict:
    """False absence of the plain classifier for events of 1 or 2 frames."""
    cells = []
    for seed in seeds:
        by_duration = plain[f"clip_n{n}_s{seed}"]["false_absence_by_duration"]
        k = by_duration["1"]["k"] + by_duration["2"]["k"]
        total = by_duration["1"]["n"] + by_duration["2"]["n"]
        lo, hi = clopper_pearson(k, total)
        cells.append({"seed": seed, "rate": k / total, "lo": lo, "hi": hi})
    if _all(c["lo"] > threshold for c in cells):
        verdict = SUPPORTED
    elif _all(c["hi"] < threshold for c in cells):
        verdict = CONTRADICTED
    else:
        verdict = INCONCLUSIVE
    return {"verdict": verdict, "cells": cells}


def h2(conformal: dict, seeds, n: int = 1000, tolerance: float = 2.0) -> dict:
    """Mean test risk over re-splits against alpha; tolerance is in re-split SEs."""
    cells = []
    for seed in seeds:
        for row in conformal[f"window_n{n}_s{seed}"].values():
            cells.append(
                {
                    "seed": seed,
                    "alpha": row["alpha"],
                    "mean": row["risk_mean"],
                    "mc_se": row["risk_resplit_mc_se"],
                    "share_above": row["share_risk_above_alpha"],
                }
            )
    if any(c["mean"] > c["alpha"] + tolerance * c["mc_se"] for c in cells):
        verdict = CONTRADICTED
    elif _all(c["mean"] <= c["alpha"] for c in cells):
        verdict = SUPPORTED
    else:
        verdict = INCONCLUSIVE
    return {"verdict": verdict, "cells": cells}


def h3(conformal: dict, seeds, n: int = 1000, alpha: str = "0.05") -> dict:
    """Mean risk of the one-frame bin against alpha."""
    cells = []
    for seed in seeds:
        row = conformal[f"window_n{n}_s{seed}"][alpha]["risk_by_duration"]["1"]
        cells.append({"seed": seed, "mean": row["mean"], "mc_se": row["resplit_mc_se"]})
    level = float(alpha)
    if _all(c["mean"] - 2 * c["mc_se"] > level for c in cells):
        verdict = SUPPORTED
    elif _all(c["mean"] <= level for c in cells):
        verdict = CONTRADICTED
    else:
        verdict = INCONCLUSIVE
    return {"verdict": verdict, "cells": cells}


def h4(conformal: dict, seeds, n: int = 1000, alpha: str = "0.05") -> dict:
    """Spearman correlation of occluded fraction and undecided share."""
    cells = [
        {
            "seed": seed,
            "rho": conformal[f"window_n{n}_s{seed}"][alpha][
                "undecided_occlusion_spearman"
            ],
        }
        for seed in seeds
    ]
    if _all(c["rho"] is not None and c["rho"] >= 0.8 for c in cells):
        verdict = SUPPORTED
    elif _all(c["rho"] is not None and c["rho"] < 0.8 for c in cells):
        verdict = CONTRADICTED
    else:
        verdict = INCONCLUSIVE
    return {"verdict": verdict, "cells": cells}


def h5(efficiency: dict, n: int = 100, margin: float = 0.02) -> dict:
    """Paired window AUC gain from certified negatives at the smallest N."""
    row = efficiency[str(n)]
    mean = row["auc_difference_mean"]
    low, high = row["auc_difference_interval"]
    if mean >= margin and low > 0:
        verdict = SUPPORTED
    elif high < margin:
        verdict = CONTRADICTED
    else:
        verdict = INCONCLUSIVE
    return {"verdict": verdict, "mean": mean, "interval": [low, high]}
