#!/usr/bin/env python3
"""
Check whether negative-generation ordering has poisoned the protein-grouped split.

The concern (raised by the supervisor):

    Aptamer A1 binds protein P0            -> (A1, P0) positive
    Negatives are generated for A1         -> (A1, P1), (A1, P2), (A1, P3) negative

    Splitting by protein afterwards can send P0 to test and P1-P3 to train:

        train:  (A1, P1) negative
                (A1, P2) negative
                (A1, P3) negative
        test:   (A1, P0) positive

    The model sees A1 labelled negative three times during training and never
    positive, so it learns "A1 -> negative" and gets the test pair wrong. This
    is not a failure to generalise; it is being taught the wrong answer.

Because negatives here were generated before the split was assigned, this is a
live possibility. If the poisoned fraction is high it would explain the
consistently BELOW-chance test ROC-AUC (0.413-0.476 across six runs), which a
model with no signal should not produce - no signal gives 0.5, and below 0.5
means learning something anti-correlated with truth.

Usage:
    python check_negative_poisoning.py [path/to/dataset.pickle]
"""

import pickle
import sys
from collections import Counter

import pandas as pd


def analyse(path):
    with open(path, "rb") as fr:
        d = pickle.load(fr)

    print("=" * 70)
    print(path)
    print("=" * 70)
    print(d["dataset"].value_counts().to_string())
    print()

    tr = d[d["dataset"] == "training dataset"]
    te = d[d["dataset"] == "test dataset"]

    tr_pos_apt = set(tr[tr["label"] == "positive"]["aptamer"])
    tr_neg_apt = set(tr[tr["label"] == "negative"]["aptamer"])
    te_pos = te[te["label"] == "positive"]
    te_neg = te[te["label"] == "negative"]

    # --- the core measurement ---
    # a test positive is "poisoned" if its aptamer appeared in training ONLY
    # as a negative: the model was taught to say no to exactly this sequence
    only_neg = tr_neg_apt - tr_pos_apt
    poisoned = te_pos["aptamer"].isin(only_neg)

    print("--- TEST POSITIVES ---")
    print(f"  total                                      {len(te_pos):5d}")
    print(f"  aptamer seen in training only as NEGATIVE  {poisoned.sum():5d}  "
          f"({poisoned.mean()*100:5.1f}%)   <-- poisoned")
    seen_pos = te_pos["aptamer"].isin(tr_pos_apt)
    print(f"  aptamer seen in training as positive       {seen_pos.sum():5d}  "
          f"({seen_pos.mean()*100:5.1f}%)")
    unseen = ~te_pos["aptamer"].isin(tr_pos_apt | tr_neg_apt)
    print(f"  aptamer not in training at all             {unseen.sum():5d}  "
          f"({unseen.mean()*100:5.1f}%)")

    # --- the mirror case ---
    # a test negative whose aptamer was seen only as positive in training is
    # biased the other way, though this matters less: the aptamer genuinely
    # does bind something, so a positive prior is not simply wrong
    only_pos = tr_pos_apt - tr_neg_apt
    mirror = te_neg["aptamer"].isin(only_pos)
    print()
    print("--- TEST NEGATIVES ---")
    print(f"  total                                      {len(te_neg):5d}")
    print(f"  aptamer seen in training only as POSITIVE  {mirror.sum():5d}  "
          f"({mirror.mean()*100:5.1f}%)")

    # --- per-aptamer label skew in training ---
    # how lopsided is each aptamer's training history?
    print()
    print("--- TRAINING LABEL BALANCE PER APTAMER ---")
    skew = (tr.groupby("aptamer")["label"]
              .apply(lambda s: (s == "positive").sum() / len(s)))
    print(f"  aptamers appearing in training             {len(skew):5d}")
    print(f"  ...labelled 100% negative                  {(skew == 0).sum():5d}  "
          f"({(skew == 0).mean()*100:5.1f}%)")
    print(f"  ...labelled 100% positive                  {(skew == 1).sum():5d}  "
          f"({(skew == 1).mean()*100:5.1f}%)")
    print(f"  ...mixed                                   "
          f"{((skew > 0) & (skew < 1)).sum():5d}")

    # --- what a label-memorising baseline would score ---
    # if the model simply memorised each aptamer's majority training label and
    # applied it at test time, how would that do? a strong showing here means
    # aptamer identity alone carries (misleading) signal
    print()
    print("--- AN APTAMER-ONLY MEMORISATION BASELINE ---")
    maj = skew.apply(lambda x: "positive" if x > 0.5 else "negative")
    pred = te["aptamer"].map(maj)
    covered = pred.notna()
    if covered.sum():
        correct = (pred[covered] == te.loc[covered, "label"]).sum()
        print(f"  test rows whose aptamer is in training     {covered.sum():5d} / {len(te)}")
        print(f"  correct by majority-label alone            {correct:5d}  "
              f"({correct/covered.sum()*100:5.1f}%)")
        base = (te.loc[covered, "label"] == "negative").mean()
        print(f"  always-negative would give                 "
              f"{base*100:5.1f}%")
        print("  If the first clearly beats the second, aptamer identity alone")
        print("  carries label signal that does not transfer to the test task.")

    return {
        "poisoned_frac": float(poisoned.mean()),
        "poisoned_n": int(poisoned.sum()),
        "test_pos": int(len(te_pos)),
    }


if __name__ == "__main__":
    paths = sys.argv[1:] or [
        "data/dataset_split.pickle",       # ours, protein-grouped
        "data/dataset_li_grouped.pickle",  # theirs, protein-grouped
        "data/dataset_rowsplit.pickle",    # control, for comparison
        "data/dataset_li.pickle",          # theirs, as shipped
    ]

    results = {}
    for p in paths:
        try:
            results[p] = analyse(p)
            print()
        except FileNotFoundError:
            print(f"(skipped, not found: {p})\n")

    if len(results) > 1:
        print("=" * 70)
        print("SUMMARY - test positives whose aptamer was trained as negative only")
        print("=" * 70)
        for p, r in results.items():
            print(f"  {p:38s} {r['poisoned_n']:4d} / {r['test_pos']:4d}  "
                  f"({r['poisoned_frac']*100:5.1f}%)")
        print()
        print("  A high figure on the grouped splits and a low one on the")
        print("  row-level split would indicate the ordering of negative")
        print("  generation, not the protein grouping, is driving the collapse.")
