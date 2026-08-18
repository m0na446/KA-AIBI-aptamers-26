import glob, json, statistics as st

CONDITIONS = {
    "protein-grouped":   "models/aptamize*/results.json",
    "row-level control": "models/rowsplit*/results.json",
}
METRICS = ["test_roc_auc", "test_pr_auc", "test_acc", "test_f1",
           "test_mcc", "best_val_auc", "best_epoch"]

for cond, pattern in CONDITIONS.items():
    files = sorted(glob.glob(pattern))
    runs = [json.load(open(f))["results"] for f in files]
    if not runs:
        continue

    print(f"\n=== {cond}  (n={len(runs)}) ===")
    print(f"{'metric':14s} {'mean +/- std':>20s}   {'per-run':>28s}  flag")

    for m in METRICS:
        vals = [r[m] for r in runs]
        mean = st.mean(vals)
        sd   = st.stdev(vals) if len(vals) > 1 else 0.0

        # flag when the spread is large relative to the mean: the average
        # then describes no actual run and should be reported per-seed
        flag = ""
        if sd > 0 and mean != 0 and (sd / abs(mean)) > 0.25:
            flag = "<-- REPORT PER-RUN"

        per_run = ", ".join(f"{v:.3f}" for v in vals)
        print(f"{m:14s} {mean:8.3f} +/- {sd:6.3f}   {per_run:>28s}  {flag}")
