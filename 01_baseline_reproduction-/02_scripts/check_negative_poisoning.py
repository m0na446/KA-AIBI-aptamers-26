#!/usr/bin/env python3
"""
check_negative_poisoning.py

Measures the "negative poisoning" of a target-disjoint aptamer split:

    POISONED = number of TEST POSITIVES whose aptamer appears in the TRAINING
               set ONLY as a negative (i.e. the aptamer occurs in >=1 training
               row and never as a training positive).

Rationale: such a test positive is actively mis-signposted. During training the
model sees its aptamer exclusively labelled negative, then at test time must call
the very same aptamer positive. Cross-split negative generation creates these;
per-partition negative generation cannot (a pure-test aptamer is never eligible
to be a training negative), so this figure should fall to ~0 after the fix.

Usage:  python3 check_negative_poisoning.py <dataset.pickle>
Read-only. Prints the figure and supporting breakdown.
"""
import sys
import pickle
import pandas as pd

TRAIN = "training dataset"
TEST  = "test dataset"


def poisoning(path):
    with open(path, "rb") as f:
        df = pickle.load(f)

    train = df[df["dataset"] == TRAIN]
    train_pos_apt = set(train[train["label"] == "positive"]["aptamer"])
    train_neg_apt = set(train[train["label"] == "negative"]["aptamer"])
    train_all_apt = train_pos_apt | train_neg_apt

    test_pos = df[(df["dataset"] == TEST) & (df["label"] == "positive")]
    n_test_pos = len(test_pos)

    # aptamer appears in training ONLY as a negative
    poisoned_mask = test_pos["aptamer"].apply(
        lambda a: (a in train_neg_apt) and (a not in train_pos_apt)
    )
    poisoned = int(poisoned_mask.sum())

    # breakdown
    seen_as_pos = int(test_pos["aptamer"].apply(lambda a: a in train_pos_apt).sum())
    not_in_train = int(test_pos["aptamer"].apply(lambda a: a not in train_all_apt).sum())

    return {
        "path": path,
        "test_positives": n_test_pos,
        "poisoned": poisoned,
        "poisoned_pct": 100.0 * poisoned / max(n_test_pos, 1),
        "seen_in_train_as_positive": seen_as_pos,
        "aptamer_absent_from_train": not_in_train,
    }


def main():
    if len(sys.argv) < 2:
        print("usage: python3 check_negative_poisoning.py <dataset.pickle> [<dataset2.pickle> ...]")
        sys.exit(1)
    for path in sys.argv[1:]:
        r = poisoning(path)
        print("=" * 60)
        print(r["path"])
        print("-" * 60)
        print(f"  test positives                          : {r['test_positives']}")
        print(f"  POISONED (aptamer in train only as neg) : {r['poisoned']}"
              f"  ({r['poisoned_pct']:.1f}%)")
        print(f"    - also seen in train as a positive    : {r['seen_in_train_as_positive']}")
        print(f"    - aptamer absent from train entirely  : {r['aptamer_absent_from_train']}")
    print("=" * 60)


if __name__ == "__main__":
    main()
