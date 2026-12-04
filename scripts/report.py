"""Print the markdown tables of the README and the verdicts from results/*.json."""

import argparse
import json
import re
import sys
from itertools import product
from pathlib import Path

import numpy as np

from absentcert import verdicts
from absentcert.analysis import DURATION_LABELS, GAP_LABELS, OCCLUSION_LABELS
from absentcert.runs import SEEDS, TRAIN_SIZES

KINDS = ("window", "clip")
ALPHA_KEYS = ("0.01", "0.05", "0.1")
GAINS = (
    ("auc_difference_per_seed", "auc_base", "auc_with_extras"),
    (
        "false_absence_difference_per_seed",
        "false_absence_base",
        "false_absence_with_extras",
    ),
)
TOLERANCE = 1e-9


def pct(x, digits: int = 1) -> str:
    return "n/a" if x is None else f"{100 * x:.{digits}f}"


def interval(rate, lo, hi, digits: int = 1) -> str:
    return f"{pct(rate, digits)} [{pct(lo, digits)}, {pct(hi, digits)}]"


def table(headers, rows) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def load(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def names_present(results: dict, kind: str, n: int) -> list:
    return [f"{kind}_n{n}_s{s}" for s in SEEDS if f"{kind}_n{n}_s{s}" in results]


def short_event_rate(cell: dict) -> float:
    """False-absence rate of one model for events of 1 or 2 frames."""
    one, two = (cell["false_absence_by_duration"][b] for b in ("1", "2"))
    return (one["k"] + two["k"]) / (one["n"] + two["n"])


def pooled(intervals: dict, kind: str, key: str, label: str) -> str:
    """Rate over all seeds with the interval that resamples events with every seed."""
    cell = intervals[kind][key][label]
    if cell["rate"] is None:
        return "n/a"
    return interval(cell["rate"], cell["lo"], cell["hi"])


def section_pool(results: Path) -> str:
    pool = load(results / "pool.json")

    def counts(values: dict) -> str:
        return " / ".join(str(v) for v in values.values())

    rows = [
        ("videos", pool["videos"]),
        ("events", pool["events"]),
        ("absent videos", pool["videos"] - pool["events"]),
        ("events by duration, 1 / 2 / 3-4 / 5-8", counts(pool["events_by_duration"])),
        ("absent by closest gap, 0-1 / 2-3 / 4-6 / 7+", counts(pool["absent_by_gap"])),
        ("videos by occluded fraction, 5 bins", counts(pool["videos_by_occlusion"])),
        ("every window observable (%)", pct(pool["share_observable"])),
        ("every window observable, events (%)", pct(pool["share_observable_events"])),
        ("every window observable, absent (%)", pct(pool["share_observable_absent"])),
        ("determinable, absent (%)", pct(pool["share_determinable_absent"])),
        (
            "absent, observable by pixels but not determinable",
            pool["absent_observable_not_determinable"],
        ),
        (
            "absent, determinable but not observable by pixels",
            pool["absent_determinable_not_observable"],
        ),
        (
            "of those, with an occluded frame",
            pool["absent_determinable_not_observable_with_occluded_frame"],
        ),
        (
            "of those, without an occluded frame",
            pool["absent_determinable_not_observable_without_occluded_frame"],
        ),
    ]
    return table(["pool", "value"], rows)


def section_training(results: Path) -> str:
    headers = ["model", "N", "steps", "seeds", "seconds per run", "load", "final loss"]
    rows = []
    for kind, n in product(KINDS, TRAIN_SIZES):
        logs = [load(results / "train" / f"{kind}_n{n}_s{s}.json") for s in SEEDS]
        logs = [x for x in logs if x]
        if not logs:
            continue
        loads = [x["load_average"] for x in logs]
        rows.append(
            (
                kind,
                n,
                logs[0]["steps"],
                len(logs),
                f"{np.mean([x['seconds'] for x in logs]):.0f}",
                f"{min(loads):.0f} to {max(loads):.0f}",
                f"{np.mean([x['loss_last_50'] for x in logs]):.3f}",
            )
        )
    return table(headers, rows)


def mean_rate(cells: list, key: str, label: str) -> float:
    return float(np.mean([c[key][label]["rate"] for c in cells]))


def plain_blocks(results: Path) -> dict:
    plain = load(results / "plain_classifier.json")
    headers = [
        "model",
        "N",
        "seeds",
        "video AUC",
        "miss 1-2 frames (%)",
        "miss 3-4 (%)",
        "miss 5-8 (%)",
        "miss all (%)",
        "false presence (%)",
    ]
    rows = []
    for kind, n in product(("clip", "window"), TRAIN_SIZES):
        cells = [plain[m] for m in names_present(plain, kind, n)]
        if not cells:
            continue
        rows.append(
            (
                kind,
                n,
                len(cells),
                f"{np.mean([c['auc'] for c in cells]):.3f}",
                pct(np.mean([short_event_rate(c) for c in cells])),
                pct(mean_rate(cells, "false_absence_by_duration", "3-4")),
                pct(mean_rate(cells, "false_absence_by_duration", "5-8")),
                pct(np.mean([c["false_absence"]["rate"] for c in cells])),
                pct(np.mean([c["false_presence"]["rate"] for c in cells])),
            )
        )
    blocks = {"models": table(headers, rows), "duration": "", "occlusion": ""}
    intervals = load(results / "pooled_intervals.json")
    for kind in ("clip", "window"):
        if not names_present(plain, kind, 1000):
            continue
        by_duration = [
            (b, pooled(intervals, kind, "false_absence_by_duration", b))
            for b in DURATION_LABELS
        ]
        by_occlusion = [
            (b, pooled(intervals, kind, "false_absence_by_occlusion", b))
            for b in OCCLUSION_LABELS
        ]
        blocks["duration"] += (
            f"{kind}, N = 1,000: miss rate (%) by duration, seeds pooled\n\n"
            + table(["frames", "rate [95% interval]"], by_duration)
            + "\n\n"
        )
        blocks["occlusion"] += (
            f"{kind}, N = 1,000: miss rate (%) by occluded fraction, seeds pooled\n\n"
            + table(["occluded fraction", "rate [95% interval]"], by_occlusion)
            + "\n\n"
        )
    return {name: text.strip() for name, text in blocks.items()}


def shortest_duration(cell: dict) -> str:
    """The shortest duration at or below alpha, none, or not established."""
    if cell["shortest_safe_duration"]:
        return cell["shortest_safe_duration"]
    longest = cell["risk_by_duration"][DURATION_LABELS[-1]]
    return "not established" if longest["mean"] is None else "none"


def seed_rows(conformal: dict, key: str, cells) -> list:
    """One row per seed and alpha of the primary detector (window, N = 1,000)."""
    rows = []
    for seed, alpha_key in product(SEEDS, key):
        study = conformal.get(f"window_n1000_s{seed}")
        if study:
            rows.append(cells(seed, study[alpha_key]))
    return rows


def conformal_blocks(results: Path) -> dict:
    conformal = load(results / "conformal.json")
    risk = seed_rows(
        conformal,
        ALPHA_KEYS,
        lambda seed, c: (
            seed,
            c["alpha"],
            f"{pct(c['risk_mean'], 2)} "
            f"({pct(c['risk_q05'], 2)} to {pct(c['risk_q95'], 2)})",
            pct(c["share_risk_above_alpha"], 0),
            pct(c["share_bound_above_alpha"], 0),
            pct(c["absent_certified"]),
            pct(c["absent_flagged"]),
            pct(c["absent_undecided"]),
            pct(c["event_detected"]),
            pct(c["event_undecided"]),
            pct(c["certified_not_determinable"], 2),
        ),
    )
    risk_headers = [
        "seed",
        "alpha",
        "test risk (%), mean and 5th to 95th",
        "splits above alpha (%)",
        "upper bound above alpha (%)",
        "absent certified (%)",
        "absent flagged (%)",
        "absent undecided (%)",
        "events detected (%)",
        "events undecided (%)",
        "certified, not determinable (%)",
    ]
    duration = seed_rows(
        conformal,
        ALPHA_KEYS,
        lambda seed, c: (
            (seed, c["alpha"])
            + tuple(pct(c["risk_by_duration"][b]["mean"]) for b in DURATION_LABELS)
            + (shortest_duration(c),)
        ),
    )
    occlusion = seed_rows(
        conformal,
        ("0.05",),
        lambda seed, c: (
            (seed,)
            + tuple(pct(c["undecided_by_occlusion"][b]) for b in OCCLUSION_LABELS)
            + (f"{c['undecided_occlusion_spearman']:.2f}",)
        ),
    )
    certified = seed_rows(
        conformal,
        ("0.05",),
        lambda seed, c: (
            (seed,)
            + tuple(pct(c["certified_by_occlusion"][b]) for b in OCCLUSION_LABELS)
        ),
    )
    flagged = seed_rows(
        conformal,
        ("0.05",),
        lambda seed, c: (
            (seed,) + tuple(pct(c["flagged_by_occlusion"][b]) for b in OCCLUSION_LABELS)
        ),
    )
    by_gap = seed_rows(
        conformal,
        ("0.05",),
        lambda seed, c: (
            (seed,) + tuple(pct(c["certified_by_gap"][b]) for b in GAP_LABELS)
        ),
    )
    by_model = []
    for kind, n in product(KINDS, TRAIN_SIZES):
        cells = [conformal[m]["0.05"] for m in names_present(conformal, kind, n)]
        if cells:
            by_model.append(
                (kind, n, len(cells))
                + tuple(
                    pct(
                        np.mean([c[key] for c in cells]), 2 if key == "risk_mean" else 1
                    )
                    for key in (
                        "absent_certified",
                        "absent_flagged",
                        "absent_undecided",
                        "event_detected",
                        "risk_mean",
                    )
                )
            )
    return {
        "risk": table(risk_headers, risk),
        "duration": table(
            ["seed", "alpha"]
            + [f"{b} frames" for b in DURATION_LABELS]
            + ["shortest duration at or below alpha (observed means)"],
            duration,
        ),
        "occlusion": "undecided share (%) at alpha = 0.05, by occluded fraction\n\n"
        + table(["seed"] + list(OCCLUSION_LABELS) + ["Spearman"], occlusion)
        + "\n\nflagged as happened (%), by occluded fraction\n\n"
        + table(["seed"] + list(OCCLUSION_LABELS), flagged)
        + "\n\nabsent videos certified (%), by occluded fraction\n\n"
        + table(["seed"] + list(OCCLUSION_LABELS), certified),
        "gap": table(["seed"] + list(GAP_LABELS), by_gap),
        "models": table(
            [
                "model",
                "N",
                "seeds",
                "absent certified (%)",
                "absent flagged (%)",
                "absent undecided (%)",
                "events detected (%)",
                "test risk (%)",
            ],
            by_model,
        ),
    }


def read_run(path: Path) -> dict:
    if not path.exists():
        sys.exit(f"{path}: the run log is missing")
    return json.loads(path.read_text())


def check_runs(where: str, runs: list, cell: dict) -> None:
    """Stop unless the run logs belong to the scores that the summary aggregated."""
    logged = [run.get("run_id") for run in runs]
    listed = cell.get("run_ids", [None] * len(runs))
    if logged != listed:
        sys.exit(
            f"{where}: the logs carry the run identities {logged} but the summary "
            f"was aggregated from {listed}; aggregate again"
        )
    for seed, run in zip(SEEDS, runs, strict=True):
        for key, base, extra in GAINS:
            gain, aggregated = run[extra] - run[base], cell[key][seed]
            if abs(gain - aggregated) > TOLERANCE:
                sys.exit(
                    f"{where}, seed {seed}: the log gives {gain:+.9f} for {key} and "
                    f"the summary {aggregated:+.9f}, so they come from different runs"
                )


def efficiency_runs(results: Path, folder: str):
    """The summary of a folder and its run logs by N, once they agree."""
    summary = load(results / folder / "efficiency_summary.json")
    logs = {}
    for n, cell in (summary or {}).items():
        logs[n] = [
            read_run(results / folder / f"run_n{n}_s{seed}.json") for seed in SEEDS
        ]
        check_runs(f"{folder}, N = {n}", logs[n], cell)
    return summary, logs


def section_efficiency(results: Path, folder: str = "efficiency") -> str:
    summary, logs = efficiency_runs(results, folder)
    if summary is None:
        return "no efficiency results"
    headers = [
        "N",
        "window AUC without",
        "with extras",
        "difference [95% interval]",
        "miss at 10% undecided (%), without to with",
        "difference in points [95% interval]",
        "extra videos",
        "extras holding an event (%)",
        "extra windows with contact",
    ]
    rows = []
    for n in summary:
        runs = logs[n]
        s = summary[n]
        lo, hi = s["auc_difference_interval"]
        fa_lo, fa_hi = s["false_absence_difference_interval"]
        inside = [
            r["extras_that_hold_an_event"] / max(1, r["extras_used"]) for r in runs
        ]
        rows.append(
            (
                n,
                f"{np.mean([r['auc_base'] for r in runs]):.4f}",
                f"{np.mean([r['auc_with_extras'] for r in runs]):.4f}",
                f"{s['auc_difference_mean']:+.4f} [{lo:+.4f}, {hi:+.4f}]",
                f"{pct(np.mean([r['false_absence_base'] for r in runs]))} to "
                f"{pct(np.mean([r['false_absence_with_extras'] for r in runs]))}",
                f"{100 * s['false_absence_difference_mean']:+.1f} "
                f"[{100 * fa_lo:+.1f}, {100 * fa_hi:+.1f}]",
                f"{np.mean([r['extras_used'] for r in runs]):.0f}",
                pct(np.mean(inside), 2),
                f"{np.mean([r['extra_windows_with_contact'] for r in runs]):.0f}",
            )
        )
    return table(headers, rows)


def labelled_negative_windows(results: Path) -> list:
    """Windows without contact in the N = 100 labelled videos of each seed."""
    path = results / "grey_windows.json"
    if not path.exists():
        sys.exit(f"{path} is missing")
    counts = json.loads(path.read_text())
    if counts["n"] != 100:
        sys.exit(f"{path} counts the windows of {counts['n']} labelled videos, not 100")
    return [counts["labelled"][str(seed)]["negative_windows"] for seed in SEEDS]


def section_extras(results: Path) -> str:
    """Videos and windows added as negatives at N = 100, main runs and control."""
    headers = [
        "seed",
        "extra videos, main",
        "extra videos, control",
        "extra windows, main",
        "extra windows, control",
        "windows with contact, main",
        "windows with contact, control",
        "labelled negative windows",
        "labelled share of the drawn negatives, main (%)",
        "labelled share of the drawn negatives, control (%)",
    ]
    keys = ("extras_used", "extra_windows", "extra_windows_with_contact")
    main_runs = efficiency_runs(results, "efficiency")[1].get("100")
    control_runs = efficiency_runs(results, "efficiency_clean")[1].get("100")
    rows = []
    if main_runs and control_runs:
        labelled = labelled_negative_windows(results)
        for seed in SEEDS:
            main, control = main_runs[seed], control_runs[seed]
            own = labelled[seed]
            rows.append(
                (seed,)
                + tuple(run[k] for k in keys for run in (main, control))
                + (own,)
                + tuple(
                    pct(own / (own + run["extra_windows"])) for run in (main, control)
                )
            )
    return table(headers, rows)


def section_shortcut(results: Path) -> str:
    """AUC of the motion-only predictor, and the blue displacement by kind."""
    study = load(results / "shortcut.json")
    names = {"clip": "clips", "window": "windows"}
    rows = []
    for level, kind in product(("clip", "window"), ("clean", "all")):
        cell = study[level][kind]
        low, high = cell["interval"]
        which = "no contact or grey in the first 3 frames" if kind == "clean" else "all"
        rows.append(
            (
                f"{names[level]}, {which}",
                cell["rows"],
                cell["positive"],
                f"{cell['auc']:.3f} [{low:.3f}, {high:.3f}]",
                f"{cell['auc_blue_displacement']:.3f}",
            )
        )
    by_kind = [
        (name.replace("_", " "), cell["clips"], f"{cell['mean']:.2f}")
        for name, cell in study["blue_displacement_by_kind"].items()
    ]
    headers = [
        "scored",
        "rows",
        "positive",
        "AUC of the model [95% interval]",
        "AUC of the blue displacement alone",
    ]
    return (
        "AUC of a model that sees only the motion of the first three frames\n\n"
        + table(headers, rows)
        + "\n\nmean displacement of the blue centroid per frame in the first three "
        "frames, clips with no contact or grey there\n\n"
        + table(["kind", "clips", "mean pixels per frame"], by_kind)
    )


CLAIMS = {
    "H1": "plain classifier misses above 20% of events of 1 or 2 frames (N = 1,000)",
    "H2": "mean test risk is at most alpha over 200 re-splits, each alpha",
    "H2, no tolerance": "H2 with no tolerance: a mean above alpha contradicts it",
    "H3": "risk of the 1-frame bin exceeds alpha = 0.05",
    "H4": "undecided share grows with occluded fraction (Spearman at least 0.8)",
    "H5": "extra certified negatives raise window AUC at N = 100 by at least 0.02",
}


def evidence(key: str, res: dict) -> str:
    if key == "H1":
        return "; ".join(
            f"seed {c['seed']}: {interval(c['rate'], c['lo'], c['hi'])}"
            for c in res["cells"]
        )
    if key == "H2":
        return "; ".join(
            f"s{c['seed']} alpha {c['alpha']}: {pct(c['mean'], 2)}"
            for c in res["cells"]
        )
    if key == "H2, no tolerance":
        above = [c for c in res["cells"] if c["mean"] > c["alpha"]]
        return (
            "; ".join(
                f"s{c['seed']} alpha {c['alpha']}: {pct(c['mean'], 2)} against "
                f"{pct(c['alpha'], 2)}"
                for c in above
            )
            or "no mean above alpha"
        )
    if key == "H3":
        return "; ".join(
            f"seed {c['seed']}: {pct(c['mean'])} (re-split se {pct(c['mc_se'], 2)})"
            for c in res["cells"]
        )
    if key == "H4":
        return "; ".join(f"seed {c['seed']}: {c['rho']:.2f}" for c in res["cells"])
    low, high = res["interval"]
    return f"{res['mean']:+.4f} [{low:+.4f}, {high:+.4f}]"


def section_verdicts(results: Path) -> str:
    plain = load(results / "plain_classifier.json")
    conformal = load(results / "conformal.json")
    efficiency = load(results / "efficiency" / "efficiency_summary.json")
    outcome = {
        "H1": verdicts.h1(plain, SEEDS),
        "H2": verdicts.h2(conformal, SEEDS),
        "H2, no tolerance": verdicts.h2(conformal, SEEDS, tolerance=0),
        "H3": verdicts.h3(conformal, SEEDS),
        "H4": verdicts.h4(conformal, SEEDS),
    }
    if efficiency is not None:
        outcome["H5"] = verdicts.h5(efficiency)
    rows = [
        (key, CLAIMS[key], res["verdict"], evidence(key, res))
        for key, res in outcome.items()
    ]
    return table(["id", "claim", "verdict", "evidence"], rows)


SECTIONS = {
    "pool": section_pool,
    "training": section_training,
    "plain": lambda r: plain_blocks(r)["models"],
    "plain_duration": lambda r: plain_blocks(r)["duration"],
    "plain_occlusion": lambda r: plain_blocks(r)["occlusion"],
    "conformal_risk": lambda r: conformal_blocks(r)["risk"],
    "conformal_duration": lambda r: conformal_blocks(r)["duration"],
    "conformal_occlusion": lambda r: conformal_blocks(r)["occlusion"],
    "conformal_gap": lambda r: conformal_blocks(r)["gap"],
    "conformal_models": lambda r: conformal_blocks(r)["models"],
    "efficiency": section_efficiency,
    "efficiency_clean": lambda r: section_efficiency(r, "efficiency_clean"),
    "efficiency_extras": section_extras,
    "shortcut": section_shortcut,
    "verdicts": section_verdicts,
}


def fill_readme(readme: Path, sections: dict) -> None:
    """Replace the text between <!-- table:NAME --> and <!-- end:NAME --> markers."""
    text = readme.read_text()
    for name, body in sections.items():
        pattern = re.compile(
            rf"(<!-- table:{name} -->\n).*?(<!-- end:{name} -->)", re.S
        )
        text = pattern.sub(lambda m, body=body: f"{m[1]}{body}\n{m[2]}", text)
    readme.write_text(text)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--section", choices=list(SECTIONS))
    parser.add_argument(
        "--readme", type=Path, help="fill the marked tables of this file"
    )
    args = parser.parse_args()
    built = {
        name: build(args.results)
        for name, build in SECTIONS.items()
        if args.section in (None, name)
    }
    if args.readme:
        fill_readme(args.readme, built)
        return
    for name, body in built.items():
        print(f"## {name}\n\n{body}\n")


if __name__ == "__main__":
    main()
