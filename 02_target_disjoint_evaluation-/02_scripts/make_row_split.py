#!/usr/bin/env python3
"""
Build a ROW-LEVEL random split as a control for the protein-grouped split.

This is a diagnostic, not a replacement. The protein-grouped split remains the
real evaluation. This exists to answer one question:

    Is chance-level performance on the grouped split caused by the difficulty
    of generalising to unseen proteins, or by something broken in the setup?

The two runs differ in exactly one respect - how rows are assigned to
partitions. Same rows, same filtering, same proportions, same seed, same
hyperparameters. So any difference in outcome is attributable to the split
method and nothing else.

    grouped ~0.50, row ~0.75  -> the pipeline works; unseen-protein
                                 generalisation is the hard part. This is a
                                 finding: it shows the reference benchmark's
                                 numbers depend on protein overlap.

    grouped ~0.50, row ~0.50  -> the split is not the cause. Something in the
                                 configuration is wrong and must be fixed
                                 before any number is interpretable.

Usage:
    python make_row_split.py
    -> writes data/dataset_rowsplit.pickle
"""

import pickle
import sys

import numpy as np
import pandas as pd

IN_PATH  = "data/dataset_split.pickle"
OUT_PATH = "data/dataset_rowsplit.pickle"
SEED     = 42

# identical proportions to the grouped split, so size is not a confound
TRAIN_FRAC, VAL_FRAC, TEST_FRAC = 0.70, 0.10, 0.20


def main():
    with open(IN_PATH, "rb") as fr:
        df = pickle.load(fr)

    print(f"loaded {IN_PATH}: {len(df)} rows")
    print("\ngrouped split (for reference):")
    print(df["dataset"].value_counts())

    # Reassign at row level, stratified on label so class balance is preserved
    # in every partition - otherwise a difference in positive rate would be a
    # second variable and the comparison would no longer be clean.
    rng = np.random.default_rng(SEED)
    df = df.reset_index(drop=True)
    assignment = pd.Series(index=df.index, dtype=object)

    for label in df["label"].unique():
        idx = df.index[df["label"] == label].to_numpy()
        rng.shuffle(idx)

        n = len(idx)
        n_train = int(round(n * TRAIN_FRAC))
        n_val   = int(round(n * VAL_FRAC))

        assignment[idx[:n_train]]                  = "training dataset"
        assignment[idx[n_train:n_train + n_val]]   = "validation dataset"
        assignment[idx[n_train + n_val:]]          = "test dataset"

    df["dataset"] = assignment

    print("\nrow split:")
    print(df["dataset"].value_counts())

    print("\nverification:")
    for name in ["training dataset", "validation dataset", "test dataset"]:
        sub = df[df["dataset"] == name]
        pos = int((sub["label"] == "positive").sum())
        neg = int((sub["label"] == "negative").sum())
        print(f"  {name:22s} {len(sub):5d} rows ({len(sub)/len(df)*100:4.1f}%)  "
              f"pos {pos:4d}  neg {neg:4d}  ratio 1:{neg/max(pos,1):.2f}  "
              f"proteins {sub['protein'].nunique():4d}")

    # This overlap is the WHOLE POINT of the control - it is expected and
    # intended, not a bug. Reported so the contrast is explicit.
    tr = set(df[df["dataset"] == "training dataset"]["protein"])
    va = set(df[df["dataset"] == "validation dataset"]["protein"])
    te = set(df[df["dataset"] == "test dataset"]["protein"])

    print("\nprotein overlap (EXPECTED here - this is the control condition):")
    print(f"  train / test : {len(tr & te):4d} of {len(te)} test proteins "
          f"({len(tr & te)/len(te)*100:.0f}%)")
    print(f"  train / val  : {len(tr & va):4d}")
    print("\nFor comparison, the grouped split has 0 in every pairing.")

    if len(tr & te) == 0:
        sys.exit("ERROR: no protein overlap - this is meant to be the "
                 "overlapping control. Something went wrong.")

    df = df[["label", "aptamer", "protein", "dataset"]]
    with open(OUT_PATH, "wb") as fw:
        pickle.dump(df, fw)
    print(f"\nwrote {OUT_PATH}")


if __name__ == "__main__":
    main()
