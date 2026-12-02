"""Grey pixels in the windows of the labelled videos and of the unlabelled pool."""

import argparse
import json
from pathlib import Path

from absentcert.analysis import to_jsonable
from absentcert.dataset import make_set, window_grey, window_table
from absentcert.runs import SEEDS

UNLABELLED = 5000
CHUNK = 1000


def labelled_counts(n: int, seed: int) -> dict:
    """Windows of the n labelled videos of a seed, with or without contact, and grey."""
    videos = make_set(f"train{seed}", n)
    contact = window_table(videos)[2]
    grey = window_grey(videos)
    return {
        "positive_windows": int(contact.sum()),
        "positive_windows_with_grey": int((contact & grey).sum()),
        "negative_windows": int((~contact).sum()),
        "negative_windows_with_grey": int((~contact & grey).sum()),
    }


def accepted_counts() -> dict:
    """Windows of the unlabelled videos that the pixel rule accepts, with grey."""
    videos = windows = with_grey = 0
    for start in range(0, UNLABELLED, CHUNK):
        chunk = make_set("unlabelled", CHUNK, start)
        accepted = chunk.take(chunk.observable)
        grey = window_grey(accepted)
        videos += len(accepted)
        windows += len(grey)
        with_grey += int(grey.sum())
    return {"videos": videos, "windows": windows, "windows_with_grey": with_grey}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=100, help="labelled videos")
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    study = {
        "n": args.n,
        "labelled": {str(seed): labelled_counts(args.n, seed) for seed in SEEDS},
        "unlabelled_accepted": accepted_counts(),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "grey_windows.json"
    path.write_text(json.dumps(to_jsonable(study), indent=1) + "\n")
    print(path)


if __name__ == "__main__":
    main()
