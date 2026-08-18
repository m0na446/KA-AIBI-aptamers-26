#!/usr/bin/env python3
"""
Re-split the AptaTrans reference dataset by protein.

Why: the existing comparison changes two things at once - dataset AND split.
This holds the dataset fixed (Li et al., exactly as distributed) and changes
only the split, from the shipped random partition to a protein-grouped one.

    their data, random split (as shipped)  -> 0.753 +/- 0.022   [already have]
    their data, protein-grouped split      -> ?                 [this run]

If the second collapses to chance the way ours did, that demonstrates the
effect on the reference dataset itself, with no possible objection about
differences in curation, size, or negative generation.

The data is used exactly as distributed - no filtering, no dedup - so the
result stays comparable to the 0.753 baseline.

Usage:
    python resplit_li_by_protein.py
    -> writes data/dataset_li_grouped.pickle
"""

import pickle
import random
import sys

import pandas as pd

IN_PATH  = "data/dataset_li.pickle"
OUT_PATH = "data/dataset_li_grouped.pickle"
SEED     = 42

# same proportions as our grouped split, so the two are comparable
TRAIN_FRAC, VAL_FRAC, TEST_FRAC = 0.70, 0.10, 0.20


def greedy_group_split(counts, targets, seed=SEED):
    """Assign whole proteins largest-first to whichever split is furthest
    below its target share."""
    rng = random.Random(seed)
    assignment = {}
    current = {"train": 0, "val": 0, "test": 0}

    proteins = list(counts)
    rng.shuffle(proteins)                                 # break ties randomly
    proteins.sort(key=lambda p: counts[p], reverse=True)  # then largest first

    total = sum(counts.values())
    for p in proteins:
        deficits = {s: targets[s] * total - current[s] for s in current}
        best = max(deficits, key=deficits.get)
        assignment[p] = best
        current[best] += counts[p]
    return assignment


def main():
    with open(IN_PATH, "rb") as fr:
        df = pickle.load(fr)

    print(f"loaded {IN_PATH}: {len(df)} rows")
    print(f"  unique proteins: {df['protein'].nunique()}")
    print(f"  unique aptamers: {df['aptamer'].nunique()}")

    # the shipped partition, for reference
    tr = set(df[df["dataset"] == "training dataset"]["protein"])
    te = set(df[df["dataset"] == "test dataset"]["protein"])
    print(f"\nas shipped: {len(tr & te)} of {len(te)} test proteins also in "
          f"training ({len(tr & te)/len(te)*100:.0f}%)")

    # how concentrated is the protein side? a few huge groups make a clean
    # split arithmetically impossible
    counts = df.groupby("protein").size()
    print(f"\nrows per protein: min {counts.min()}, median {int(counts.median())}, "
          f"max {counts.max()}")
    print(f"  largest protein is {counts.max()/len(df)*100:.1f}% of all rows")
    if counts.max() > TEST_FRAC * len(df):
        print("  WARNING: the largest protein alone exceeds the test target share")

    assignment = greedy_group_split(
        counts.to_dict(), {"train": TRAIN_FRAC, "val": VAL_FRAC, "test": TEST_FRAC})

    names = {"train": "training dataset",
             "val":   "validation dataset",
             "test":  "test dataset"}
    df = df.copy()
    df["dataset"] = df["protein"].map(lambda p: names[assignment[p]])

    print("\nprotein-grouped split:")
    for key, name in names.items():
        sub = df[df["dataset"] == name]
        pos = int((sub["label"] == "positive").sum())
        neg = int((sub["label"] == "negative").sum())
        print(f"  {name:22s} {len(sub):5d} rows ({len(sub)/len(df)*100:4.1f}%)  "
              f"pos {pos:4d}  neg {neg:4d}  ratio 1:{neg/max(pos,1):.2f}  "
              f"proteins {sub['protein'].nunique():4d}")

    print("\nleakage check (all must be 0):")
    sets = {k: set(df[df["dataset"] == v]["protein"]) for k, v in names.items()}
    ok = True
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        n = len(sets[a] & sets[b])
        if n:
            ok = False
        print(f"  {a:5s} / {b:5s}: {n:4d}  {'OK' if n == 0 else '*** LEAK ***'}")

    if not ok:
        sys.exit("split failed verification")

    df = df[["label", "aptamer", "protein", "dataset"]]
    with open(OUT_PATH, "wb") as fw:
        pickle.dump(df, fw)
    print(f"\nwrote {OUT_PATH}")


if __name__ == "__main__":
    main()
