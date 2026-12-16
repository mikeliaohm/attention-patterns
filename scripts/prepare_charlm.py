"""Download enwik8 and text8 and write the standard 90M/5M/5M train/valid/test splits."""
from __future__ import annotations

import argparse

from lcs.data.charlm import SPLITS, URLS, load_split, prepare


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*", default=["enwik8"], choices=list(URLS))
    ap.add_argument("--out", default="data/charlm")
    a = ap.parse_args()
    for name in a.names:
        d = prepare(name, a.out)
        for split in SPLITS:
            x = load_split(d, split)
            print(f"{name}/{split}: {len(x):,} bytes, {len(x.unique())} distinct")


if __name__ == "__main__":
    main()
