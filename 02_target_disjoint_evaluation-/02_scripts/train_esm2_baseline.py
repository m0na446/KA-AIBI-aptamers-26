#!/usr/bin/env python3
"""
Step 2 of 2: does a simple model on pretrained protein embeddings generalise
to unseen targets better than AptaTrans does?

The comparison is deliberately unequal in AptaTrans's favour on architecture:
logistic regression and a small MLP against a 6-layer transformer, on the same
split, same test set, same metric. If the simple model wins, the bottleneck is
representation rather than capacity.

Aptamers are represented by k-mer counts, which is weak on purpose - the point
is to vary the protein side while holding the aptamer side crude. If the
protein change alone moves the number, that locates the problem.

    python train_esm2_baseline.py --data data/dataset_split.pickle
"""

import argparse
import pickle
from collections import Counter
from itertools import product

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score,
                             f1_score, matthews_corrcoef, roc_auc_score)
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler


def kmer_features(seqs, k=3):
    """Normalised k-mer counts. T and U are folded together so DNA and RNA
    aptamers share a feature space."""
    alphabet = "ACGT"
    kmers = ["".join(p) for p in product(alphabet, repeat=k)]
    index = {km: i for i, km in enumerate(kmers)}

    X = np.zeros((len(seqs), len(kmers) + 1), dtype=np.float32)
    for i, s in enumerate(seqs):
        s = s.upper().replace("U", "T")
        c = Counter(s[j:j + k] for j in range(len(s) - k + 1))
        total = max(sum(c.values()), 1)
        for km, n in c.items():
            if km in index:
                X[i, index[km]] = n / total
        X[i, -1] = len(s) / 100.0        # length, roughly scaled
    return X


def evaluate(y_true, y_prob, name):
    """Threshold chosen on the evaluated set, matching how the reference
    pipeline reports accuracy/F1/MCC. ROC-AUC is threshold-free and is the
    metric we compare on."""
    best_t, best_f1 = 0.5, -1
    for t in np.linspace(0.05, 0.95, 91):
        f1 = f1_score(y_true, (y_prob > t).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = f1, t
    pred = (y_prob > best_t).astype(int)

    m = {
        "roc_auc": roc_auc_score(y_true, y_prob),
        "pr_auc":  average_precision_score(y_true, y_prob),
        "acc":     accuracy_score(y_true, pred),
        "f1":      f1_score(y_true, pred, zero_division=0),
        "mcc":     matthews_corrcoef(y_true, pred),
    }
    print(f"  {name:24s} " + "  ".join(f"{k} {v:.4f}" for k, v in m.items()))
    if m["mcc"] == 0.0:
        print(f"  {'':24s} (MCC 0 - constant prediction at the chosen threshold)")
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/dataset_split.pickle")
    ap.add_argument("--embeddings", default="protein_embeddings_esm2.npz")
    ap.add_argument("--k", type=int, default=3, help="aptamer k-mer size")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1004, 2024, 3407])
    args = ap.parse_args()

    with open(args.data, "rb") as fr:
        df = pickle.load(fr)
    print(f"{args.data}: {len(df)} rows")
    print(df["dataset"].value_counts().to_string())

    z = np.load(args.embeddings, allow_pickle=True)
    lookup = {s: e for s, e in zip(z["sequences"], z["embeddings"])}
    print(f"\n{args.embeddings}: {len(lookup)} proteins, "
          f"{z['embeddings'].shape[1]}-dim ({z['model']})")

    missing = set(df["protein"]) - set(lookup)
    if missing:
        print(f"\nERROR: {len(missing)} proteins have no embedding.")
        print("Re-run embed_proteins_esm2.py including this dataset file.")
        return

    parts = {}
    for key, name in [("train", "training dataset"),
                      ("val",   "validation dataset"),
                      ("test",  "test dataset")]:
        sub = df[df["dataset"] == name]
        if not len(sub):
            continue
        P = np.vstack([lookup[p] for p in sub["protein"]])
        A = kmer_features(sub["aptamer"].tolist(), k=args.k)
        parts[key] = (np.hstack([A, P]),
                      (sub["label"] == "positive").astype(int).values)
        print(f"  {key:5s} X {parts[key][0].shape}  "
              f"positives {parts[key][1].sum()}")

    # fold validation into training - these models have no checkpoint to select
    if "val" in parts:
        Xtr = np.vstack([parts["train"][0], parts["val"][0]])
        ytr = np.concatenate([parts["train"][1], parts["val"][1]])
    else:
        Xtr, ytr = parts["train"]
    Xte, yte = parts["test"]

    scaler = StandardScaler().fit(Xtr)
    Xtr, Xte = scaler.transform(Xtr), scaler.transform(Xte)

    print(f"\ntrain {Xtr.shape}   test {Xte.shape}")
    print("=" * 78)

    results = {}

    print("\nlogistic regression")
    aucs = []
    for seed in args.seeds:
        clf = LogisticRegression(max_iter=2000, C=1.0, random_state=seed,
                                 class_weight="balanced")
        clf.fit(Xtr, ytr)
        m = evaluate(yte, clf.predict_proba(Xte)[:, 1], f"seed {seed}")
        aucs.append(m["roc_auc"])
    results["logreg"] = aucs

    print("\nMLP, one hidden layer of 256")
    aucs = []
    for seed in args.seeds:
        clf = MLPClassifier(hidden_layer_sizes=(256,), max_iter=300,
                            early_stopping=True, n_iter_no_change=20,
                            random_state=seed)
        clf.fit(Xtr, ytr)
        m = evaluate(yte, clf.predict_proba(Xte)[:, 1], f"seed {seed}")
        aucs.append(m["roc_auc"])
    results["mlp"] = aucs

    # --- ablation: how much of any gain comes from the protein side? ---
    n_apt = 4 ** args.k + 1
    print("\nablation, aptamer k-mers only (protein features zeroed)")
    Xtr_a, Xte_a = Xtr[:, :n_apt], Xte[:, :n_apt]
    clf = LogisticRegression(max_iter=2000, random_state=1004,
                             class_weight="balanced").fit(Xtr_a, ytr)
    results["apt_only"] = [evaluate(yte, clf.predict_proba(Xte_a)[:, 1],
                                    "logreg")["roc_auc"]]

    print("\nablation, ESM-2 protein embedding only (aptamer features zeroed)")
    Xtr_p, Xte_p = Xtr[:, n_apt:], Xte[:, n_apt:]
    clf = LogisticRegression(max_iter=2000, random_state=1004,
                             class_weight="balanced").fit(Xtr_p, ytr)
    results["prot_only"] = [evaluate(yte, clf.predict_proba(Xte_p)[:, 1],
                                     "logreg")["roc_auc"]]

    print("\n" + "=" * 78)
    print("SUMMARY - test ROC-AUC")
    print("=" * 78)
    for name, v in results.items():
        s = f" +/- {np.std(v, ddof=1):.4f}" if len(v) > 1 else ""
        print(f"  {name:28s} {np.mean(v):.4f}{s}")
    print(f"  {'AptaTrans, same split':28s} 0.4650 +/- 0.0100")
    print()
    print("  Note on the ablations: the protein-only row is the important one.")
    print("  A protein-only model cannot represent an interaction at all, so if")
    print("  it scores well the split still leaks protein-level label signal.")
    print("  It should sit near 0.5.")


if __name__ == "__main__":
    main()
