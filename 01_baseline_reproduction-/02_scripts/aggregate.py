#!/usr/bin/env python
"""
OURS. Aggregate the per-seed baseline runs into a mean +/- std summary.

Reads models/aptamize_seed*/results.json (as written by train_clean.py) and
prints, for every seed, the held-out TEST metrics from the best-on-validation
checkpoint plus the best validation AUC and epoch, then the mean and (sample)
standard deviation of each across seeds.

This mean +/- std IS the deliverable: it turns the single-run baseline
(test ROC-AUC 0.739, no error bar) into a variance-estimated one, so every
future arm can be judged against a spread rather than one lucky/unlucky number.

CPU only, standard library only -- safe to run on an IBEX login node:

    python aggregate.py
    python aggregate.py --glob "models/aptamize_seed*/results.json"
"""

import argparse
import glob
import json
import os
import statistics

# TEST metrics we summarise. roc_auc and pr_auc are threshold-free and are the
# PRIMARY numbers; acc/mcc/f1 use get_scores' test-tuned threshold, so they are
# slightly optimistic but reported for completeness.
TEST_KEYS = ["roc_auc", "acc", "mcc", "f1", "pr_auc"]


def load_runs(pattern):
    runs = []
    for path in sorted(glob.glob(pattern)):
        with open(path) as f:
            r = json.load(f)
        cfg = r.get("config", {})
        seed = r.get("seed", cfg.get("seed"))
        if seed is None:  # fall back to the directory name aptamize_seed<N>
            seed = os.path.basename(os.path.dirname(path)).replace(
                "aptamize_seed", "")
        runs.append({
            "seed": seed,
            "path": path,
            "best_val_auc": r.get("best_val_auc"),
            "best_epoch": r.get("best_epoch"),
            # test_best is the deliverable; fall back to the older "test" key
            "test_best": r.get("test_best", r.get("test", {})),
            "test_final": r.get("test_final", {}),   # optional diagnostic
        })
    return runs


def mean_std(vals):
    """(mean, sample-std) over the non-None values; std is None if n < 2."""
    xs = [v for v in vals if v is not None]
    if not xs:
        return None, None
    m = statistics.mean(xs)
    s = statistics.stdev(xs) if len(xs) > 1 else None
    return m, s


def fnum(x, dec=4):
    if x is None:
        return "-"
    if isinstance(x, bool):
        return str(x)
    if isinstance(x, float):
        return f"{x:.{dec}f}"
    return str(x)


def pm(s, dec=4):
    return "-" if s is None else f"+/-{s:.{dec}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", default="models/aptamize_seed*/results.json",
                    help="glob for the per-seed results.json files")
    args = ap.parse_args()

    runs = load_runs(args.glob)
    if not runs:
        print(f"No results.json matched {args.glob!r}.")
        print("Run the seeds first:  sbatch run_ibex.sh")
        return
    runs.sort(key=lambda x: str(x["seed"]))
    n = len(runs)

    print("=" * 82)
    print(f"AptaTrans clean baseline -- variance across {n} seed(s)")
    print(f"source: {args.glob}")
    print("=" * 82)

    # ---- per-seed table (best-val checkpoint = the deliverable) -------------
    cols = ["seed", "best_ep", "val_auc"] + ["t_" + k for k in TEST_KEYS]
    widths = [6, 8, 9] + [9] * len(TEST_KEYS)

    def row(cells):
        return "  ".join(str(c).ljust(w) for c, w in zip(cells, widths))

    print("\nTEST metrics @ BEST-ON-VALIDATION checkpoint (the deliverable):")
    print(row(cols))
    print(row(["-" * w for w in widths]))
    for r in runs:
        tb = r["test_best"]
        print(row([r["seed"], fnum(r["best_epoch"]), fnum(r["best_val_auc"])]
                  + [fnum(tb.get(k)) for k in TEST_KEYS]))

    # ---- mean / std rows ----------------------------------------------------
    ep_m, ep_s = mean_std([r["best_epoch"] for r in runs])
    val_m, val_s = mean_std([r["best_val_auc"] for r in runs])
    mean_cells = ["mean", fnum(ep_m, 1), fnum(val_m)]
    std_cells = ["std", pm(ep_s, 1), pm(val_s)]
    for k in TEST_KEYS:
        m, s = mean_std([r["test_best"].get(k) for r in runs])
        mean_cells.append(fnum(m))
        std_cells.append(pm(s))
    print(row(["-" * w for w in widths]))
    print(row(mean_cells))
    print(row(std_cells))

    # ---- headline -----------------------------------------------------------
    rm, rs = mean_std([r["test_best"].get("roc_auc") for r in runs])
    print("\n" + "-" * 82)
    if rm is None:
        print("HEADLINE  no test roc_auc found in results.json")
    elif rs is not None:
        print(f"HEADLINE  test ROC-AUC = {rm:.3f} +/- {rs:.3f}  "
              f"(mean +/- sample std, n={n})")
    else:
        print(f"HEADLINE  test ROC-AUC = {rm:.3f}  (n=1, no spread yet)")

    # ---- final-epoch diagnostic (only if train_clean.py wrote test_final) ---
    if any(r["test_final"] for r in runs):
        print("\nDiagnostic -- TEST ROC-AUC @ FINAL epoch vs best-val ckpt")
        print("(final-epoch weights are the same ones VAL ~0.92 is measured on;")
        print(" if test stays ~0.74 here too, the val/test gap is genuine):")
        for r in runs:
            print(f"  seed {r['seed']}: "
                  f"final {fnum(r['test_final'].get('roc_auc'))}   "
                  f"best-val {fnum(r['test_best'].get('roc_auc'))}")
        fm, fs = mean_std([r["test_final"].get("roc_auc") for r in runs])
        if fm is not None:
            tail = f" +/- {fs:.3f}" if fs is not None else ""
            print(f"  mean final-epoch test ROC-AUC = {fm:.3f}{tail}")

    print(f"\nNOTE: n is small ({n}). This spread is INDICATIVE, not a precise "
          f"confidence\ninterval -- it gives the rough run-to-run noise floor so "
          f"a future '+0.02'\nimprovement can be judged against it. TEST is the "
          f"same 580 pairs for every seed.")


if __name__ == "__main__":
    main()
