"""Draw the two figures of the README from results/conformal.json."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from absentcert.analysis import OCCLUSION_LABELS  # noqa: E402
from absentcert.runs import SEEDS  # noqa: E402

ALPHA_KEYS = ("0.01", "0.05", "0.1")


def risk_figure(conformal: dict, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(4.6, 3.6), dpi=100)
    for seed in SEEDS:
        study = conformal[f"window_n1000_s{seed}"]
        x = np.arange(len(ALPHA_KEYS)) + (seed - 1) * 0.18
        mean = np.array([100 * study[k]["risk_mean"] for k in ALPHA_KEYS])
        low = np.array([100 * study[k]["risk_q05"] for k in ALPHA_KEYS])
        high = np.array([100 * study[k]["risk_q95"] for k in ALPHA_KEYS])
        ax.errorbar(
            x,
            mean,
            yerr=[mean - low, high - mean],
            fmt="o",
            capsize=3,
            label=f"seed {seed}",
        )
    for i, key in enumerate(ALPHA_KEYS):
        ax.hlines(100 * float(key), i - 0.35, i + 0.35, colors="black", linestyles="--")
    ax.set_xticks(range(len(ALPHA_KEYS)), [f"alpha {k}" for k in ALPHA_KEYS])
    ax.set_ylabel("test risk (%)")
    ax.set_title(
        "Mean and 5th to 95th percentile over 200 re-splits\n(dashed: alpha)",
        fontsize=9,
    )
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def occlusion_figure(conformal: dict, path: Path) -> None:
    studies = [conformal[f"window_n1000_s{s}"]["0.05"] for s in SEEDS]

    def mean_by_bin(key: str) -> np.ndarray:
        return np.mean([[s[key][b] for b in OCCLUSION_LABELS] for s in studies], axis=0)

    undecided = mean_by_bin("undecided_by_occlusion")
    flagged = mean_by_bin("flagged_by_occlusion")
    shares = [
        ("certified absent", 1 - undecided - flagged),
        ("flagged as happened", flagged),
        ("cannot conclude", undecided),
    ]
    fig, ax = plt.subplots(figsize=(5.2, 3.6), dpi=100)
    bottom = np.zeros(len(OCCLUSION_LABELS))
    for name, values in shares:
        ax.bar(range(len(OCCLUSION_LABELS)), 100 * values, bottom=bottom, label=name)
        bottom += 100 * values
    ax.set_xticks(
        range(len(OCCLUSION_LABELS)), OCCLUSION_LABELS, rotation=20, fontsize=8
    )
    ax.set_xlabel("occluded fraction of the video")
    ax.set_ylabel("share of test videos (%)")
    ax.set_title("Decisions at alpha 0.05, mean over 3 seeds", fontsize=9)
    ax.legend(fontsize=8, loc="lower center", bbox_to_anchor=(0.5, -0.5), ncol=3)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    conformal = json.loads((args.results / "conformal.json").read_text())
    risk_figure(conformal, args.results / "risk_by_alpha.png")
    occlusion_figure(conformal, args.results / "decisions_by_occlusion.png")
    print(
        args.results / "risk_by_alpha.png", args.results / "decisions_by_occlusion.png"
    )


if __name__ == "__main__":
    main()
