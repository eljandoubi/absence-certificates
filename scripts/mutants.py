"""Apply hand-made faults one at a time to a copy of the package and run the tests."""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# reads the mutated copy of src, so it fails on every fault
GUARD = "tests/test_scripts.py::test_every_mutant_targets_exactly_one_place"

# (name, file under src/absentcert, text that occurs once, replacement)
MUTANTS = [
    ("disk radius is strict", "canvas.py", "<= radius**2", "< radius**2"),
    ("gap off by one", "geometry.py", "(distance - 1)", "(distance)"),
    (
        "cover limit 25 percent",
        "observe.py",
        "COVER_LIMIT = 0.20",
        "COVER_LIMIT = 0.25",
    ),
    ("margin of one pixel", "observe.py", "MARGIN = 2", "MARGIN = 1"),
    (
        "union counts the overlap twice",
        "observe.py",
        "return grey_union / (area_a + area_b - area_i)",
        "return grey_union / (area_a + area_b)",
    ),
    (
        "pixel rule ignores touching grey",
        "observe.py",
        "clear = ~_touches_sprite(frames)",
        "clear = np.ones(len(frames), dtype=bool)",
    ),
    (
        "truth rule accepts exactly 20 percent",
        "observe.py",
        "cover_fraction(box_red, box_blue, grey) < COVER_LIMIT",
        "cover_fraction(box_red, box_blue, grey) <= COVER_LIMIT",
    ),
    (
        "contact needs a gap of 0",
        "sim.py",
        "return self.gap < 0",
        "return self.gap <= 0",
    ),
    (
        "near frames stop at 3 pixels",
        "sim.py",
        "self.gap <= NEAR_GAP",
        "self.gap < NEAR_GAP",
    ),
    (
        "event duration only bounded",
        "sim.py",
        "return (count == target) & (last - first + 1 == count)",
        "return (count <= target) & (last - first + 1 == count)",
    ),
    (
        "near miss gap only bounded",
        "sim.py",
        "return (count == 0) & (closest == target)",
        "return (count == 0) & (closest <= target)",
    ),
    (
        "circle drawn over the square",
        "sim.py",
        "        stamp(frame, blue[t], BLUE_MASK, BLUE)\n"
        "        stamp(frame, red[t], RED_MASK, RED)\n",
        "        stamp(frame, red[t], RED_MASK, RED)\n"
        "        stamp(frame, blue[t], BLUE_MASK, BLUE)\n",
    ),
    ("stride of three", "windows.py", "STRIDE = 2", "STRIDE = 3"),
    (
        "window label needs every frame",
        "windows.py",
        "flags[s : s + WINDOW].any()",
        "flags[s : s + WINDOW].all()",
    ),
    (
        "threshold without the plus one",
        "stats.py",
        "(n + 1))) - 1",
        "(n + 1)))",
    ),
    (
        "threshold on the score itself",
        "stats.py",
        "return float(np.nextafter(seen[allowed], -np.inf))",
        "return float(seen[allowed])",
    ),
    (
        "decision keeps lambda itself as happened",
        "stats.py",
        "np.asarray(scores) <= lam",
        "np.asarray(scores) < lam",
    ),
    (
        "ties ranked in order",
        "stats.py",
        "ranks = rankdata(scores)",
        'ranks = rankdata(scores, method="ordinal")',
    ),
    (
        "undecided share ignores observability",
        "stats.py",
        "wrong = (scores <= lam) & observable & happened",
        "wrong = (scores <= lam) & happened",
    ),
    (
        "extras keep their simulator label",
        "training.py",
        "labels & (video_idx < n_labelled)",
        "labels & (video_idx <= n_labelled)",
    ),
    (
        "positives drawn by window",
        "training.py",
        "pos = self.pos[self.first[video] + within]",
        "pos = self.pos[rng.integers(0, len(self.pos), size=half)]",
    ),
    (
        "duration bin edges moved",
        "analysis.py",
        "np.digitize(duration, [2, 3, 5])",
        "np.digitize(duration, [2, 3, 6])",
    ),
    (
        "occlusion bin edge on the right",
        "analysis.py",
        'np.searchsorted(OCCLUSION_EDGES, fraction, side="left")',
        'np.searchsorted(OCCLUSION_EDGES, fraction, side="right")',
    ),
    (
        "every certified video counts as wrong",
        "analysis.py",
        "wrong = certified & happened",
        "wrong = certified",
    ),
    (
        "equal risk is not safe",
        "analysis.py",
        "if mean_risk[i] > alpha:",
        "if mean_risk[i] >= alpha:",
    ),
]


def run_tests(work: Path) -> tuple[bool, str]:
    env = dict(os.environ, PYTHONPATH=str(work / "src"), PYTHONDONTWRITEBYTECODE="1")
    done = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-x",
            "-p",
            "no:cacheprovider",
            "--deselect",
            GUARD,
            "tests",
        ],
        cwd=work,
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
    )
    failing = [line for line in done.stdout.splitlines() if line.startswith("FAILED")]
    return done.returncode != 0, failing[0] if failing else done.stdout.splitlines()[-1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "mutants.txt")
    args = parser.parse_args()
    lines = []
    with tempfile.TemporaryDirectory(prefix="mutants_") as tmp:
        work = Path(tmp)
        shutil.copytree(ROOT / "src", work / "src")
        shutil.copytree(ROOT / "tests", work / "tests")
        shutil.copytree(ROOT / "scripts", work / "scripts")
        env = dict(os.environ, PYTHONPATH=str(work / "src"))
        where = subprocess.run(
            [sys.executable, "-c", "import absentcert; print(absentcert.__file__)"],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        if not where.startswith(str(work)):
            sys.exit(f"tests would import the original package: {where}")
        failed, detail = run_tests(work)
        if failed:
            sys.exit(f"the tests fail on the unchanged copy: {detail}")
        caught = 0
        for name, filename, old, new in MUTANTS:
            path = work / "src" / "absentcert" / filename
            original = path.read_text()
            if original.count(old) != 1:
                sys.exit(f"{name}: the text occurs {original.count(old)} times")
            path.write_text(original.replace(old, new))
            try:
                failed, detail = run_tests(work)
            finally:
                path.write_text(original)
            caught += failed
            lines.append(f"{'caught  ' if failed else 'SURVIVED'} {name}: {detail}")
            print(lines[-1], flush=True)
    lines.append(f"{caught} of {len(MUTANTS)} caught")
    print(lines[-1])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
