#!/usr/bin/env python3
"""
Regenerate negatives PER-PARTITION to fix cross-split negative leakage.

Bug being fixed
---------------
The original negatives were generated over the WHOLE dataset and only THEN
split by protein. Consequence: an aptamer's negatives could land in training
while its positive landed in test, so the model met that aptamer only as a
negative during training and then had to call it positive at test. This pushes
target-disjoint ROC-AUC below 0.5.

The fix: keep every positive and its partition assignment exactly as-is, DISCARD
the old negatives, and regenerate negatives INDEPENDENTLY WITHIN each partition,
so no aptamer or protein is ever paired across a partition boundary.

Original design parameters (reverse-engineered from the surviving generation
output `negatives_generated.csv`, since the original Colab generation script is
not on disk; confirmed by the user 2026-08-17):
  * Frequency match : each protein gets EXACTLY 3x its positive count in negatives
                      (negatives_generated.csv == 3 * 1052 recurated positives,
                       257/257 proteins hit exactly 3x).
  * Multi-binder    : aptamers that bind >1 distinct protein are EXCLUDED from the
                      negative pool (0 of 30 such aptamers were ever used as a
                      negative; all 959 negative aptamers were single-protein
                      binders). Judged over the WHOLE dataset's positives.
  * Reuse cap       : no aptamer may be used as a negative partner more than 8
                      times (hard ceiling of 8 in the original output).
  * No mutation     : negatives are real aptamer/protein pairings, never mutated.
  * No collision    : a negative pair is never a known positive pair.

Only the per-partition scoping differs from the original design.

Writes ONLY new files under 08_negfix/. Never touches the input or 01_data/.
"""
import pickle
import random
from collections import Counter
import pandas as pd

# ----------------------------------------------------------------- config
SEED  = 42          # our reproducibility seed (recorded in output); prints below
CAP   = 8           # per-aptamer reuse cap  (recovered from original output)
RATIO = 3           # negatives per positive, per protein (1:3, original design)

BASE   = "/Users/abeer/KAUST BI Specialization/KASP_AI_KKU/project/02_target_disjoint_evaluation-"
INPUT  = f"{BASE}/01_data/dataset_split.pickle"          # READ-ONLY input
OUTPKL = f"{BASE}/08_negfix/dataset_split_negfix.pickle" # deliverable
OUTCSV = f"{BASE}/08_negfix/dataset_split_negfix.csv"    # companion

SPLITS = ["training dataset", "validation dataset", "test dataset"]


def main():
    print("=" * 72)
    print("REGENERATE NEGATIVES PER-PARTITION")
    print(f"seed={SEED}  reuse_cap={CAP}  ratio=1:{RATIO}")
    print("=" * 72)

    with open(INPUT, "rb") as f:
        df = pickle.load(f)

    col_order = df.columns.tolist()
    assert col_order == ["label", "aptamer", "protein", "dataset"], col_order

    positives = df[df["label"] == "positive"].copy()
    assert len(positives) == 1185, f"expected 1185 positives, got {len(positives)}"

    # ---- global structures (judged over ALL positives) -------------------
    # known positive pairs -> collision guard (whole dataset, not just partition)
    known_pos_pairs = set(zip(positives["aptamer"], positives["protein"]))
    # each aptamer -> set of proteins it binds (its cognate targets), global
    apta_binds = positives.groupby("aptamer")["protein"].apply(set).to_dict()
    # multi-binder = binds >1 distinct protein  -> excluded from every neg pool
    multi_binders = {a for a, ps in apta_binds.items() if len(ps) > 1}
    print(f"\nglobal known-positive pairs : {len(known_pos_pairs)}")
    print(f"global multi-binders (>1 prot, excluded from pools): {len(multi_binders)}")

    rng = random.Random(SEED)
    neg_rows = []                      # collected new negatives
    per_part_stats = {}

    # ---- generate within each partition, independently ------------------
    for part in SPLITS:
        P = positives[positives["dataset"] == part]
        part_aptamers = set(P["aptamer"])
        part_proteins = set(P["protein"])
        # eligible negative pool: this partition's single-binder aptamers
        pool = sorted(part_aptamers - multi_binders)
        pos_count = P.groupby("protein").size().to_dict()

        reuse = Counter()              # per-aptamer reuse WITHIN this partition
        made = 0
        shortfalls = []
        # process proteins largest-first (deterministic) so big targets pick
        # their distinct partners before the cap tightens the pool
        for prot in sorted(pos_count, key=lambda p: (-pos_count[p], p)):
            need = RATIO * pos_count[prot]
            # candidates: pool aptamers that (a) do NOT bind prot anywhere
            # [collision guard] and (b) are under the reuse cap. Each distinct
            # aptamer yields one (aptamer, prot) negative -> pairs are distinct.
            cand = [a for a in pool
                    if prot not in apta_binds[a] and reuse[a] < CAP]
            rng.shuffle(cand)
            chosen = cand[:need]
            if len(chosen) < need:
                shortfalls.append((prot, need, len(chosen)))
            for a in chosen:
                neg_rows.append(("negative", a, prot, part))
                reuse[a] += 1
                made += 1

        per_part_stats[part] = {
            "pos": len(P), "neg": made,
            "want": RATIO * len(P),
            "proteins": P["protein"].nunique(),
            "pool": len(pool),
            "max_reuse": max(reuse.values()) if reuse else 0,
            "shortfalls": shortfalls,
        }
        s = per_part_stats[part]
        print(f"\n[{part}]  pos={s['pos']}  proteins={s['proteins']}  pool={s['pool']}")
        print(f"   negatives made={s['neg']} / want={s['want']}   max_reuse={s['max_reuse']}")
        if shortfalls:
            print(f"   !! {len(shortfalls)} protein(s) below 3x:")
            for prot, need, got in shortfalls[:10]:
                print(f"      {prot[:24]:24s} need={need} got={got}")
        else:
            print("   every protein reached EXACTLY 3x")

    # ---- assemble output: original positives UNCHANGED + new negatives ---
    neg_df = pd.DataFrame(neg_rows, columns=["label", "aptamer", "protein", "dataset"])
    out = pd.concat([positives[col_order], neg_df[col_order]], ignore_index=True)
    out = out[col_order]

    # ================= internal verification (fail loudly) ================
    print("\n" + "=" * 72)
    print("VERIFICATION")
    print("=" * 72)
    ok = True

    out_pos = out[out["label"] == "positive"]
    out_neg = out[out["label"] == "negative"]

    # positives unchanged
    same = (out_pos.reset_index(drop=True)[col_order]
            .equals(positives.reset_index(drop=True)[col_order]))
    print(f"[1] all 1185 positives preserved unchanged        : {same}  (n={len(out_pos)})")
    ok &= same and len(out_pos) == 1185

    # (V1) protein overlap between partitions still zero
    print("[2] protein overlap between partitions (must be 0):")
    psets = {s: set(out[out["dataset"] == s]["protein"]) for s in SPLITS}
    for a, b in [("training dataset", "validation dataset"),
                 ("training dataset", "test dataset"),
                 ("validation dataset", "test dataset")]:
        n = len(psets[a] & psets[b])
        print(f"      {a:20s} n {b:20s}: {n}")
        ok &= (n == 0)

    # (V2) no negative pair bridges partitions: its aptamer AND protein must
    # both belong to that partition's positives
    print("[3] every negative pair is within its own partition:")
    bridged = 0
    for _, r in out_neg.iterrows():
        Pp = positives[positives["dataset"] == r["dataset"]]
        if r["aptamer"] not in set(Pp["aptamer"]) or r["protein"] not in set(Pp["protein"]):
            bridged += 1
    print(f"      negatives whose aptamer or protein is not in-partition: {bridged}")
    ok &= (bridged == 0)

    # (V3) realized ratio per partition
    print("[4] realized positive:negative ratio per partition:")
    for s in SPLITS:
        sp = int((out[(out.dataset == s) & (out.label == "positive")]).shape[0])
        sn = int((out[(out.dataset == s) & (out.label == "negative")]).shape[0])
        print(f"      {s:20s} pos={sp:4d} neg={sn:4d}  1:{sn/max(sp,1):.3f}")

    # (V4) no negative equals a known positive pair (whole dataset)
    neg_pairs = list(zip(out_neg["aptamer"], out_neg["protein"]))
    coll = sum(1 for p in neg_pairs if p in known_pos_pairs)
    print(f"[5] negatives colliding with a known positive pair: {coll}  (must be 0)")
    ok &= (coll == 0)

    # (extra) no aptamer paired as negative with a protein it binds anywhere
    viol = sum(1 for a, p in neg_pairs if p in apta_binds.get(a, set()))
    print(f"    negatives where aptamer binds that protein (any): {viol}  (must be 0)")
    ok &= (viol == 0)

    # (extra) multi-binders never used as negatives
    mb_used = len(set(out_neg["aptamer"]) & multi_binders)
    print(f"    multi-binders used as negative partner: {mb_used}  (must be 0)")
    ok &= (mb_used == 0)

    # (extra) reuse cap respected within each partition
    cap_ok = True
    for s in SPLITS:
        rc = out_neg[out_neg["dataset"] == s]["aptamer"].value_counts()
        if len(rc) and rc.max() > CAP:
            cap_ok = False
            print(f"    CAP VIOLATION in {s}: max reuse {rc.max()} > {CAP}")
    print(f"    per-aptamer reuse cap <= {CAP} in every partition: {cap_ok}")
    ok &= cap_ok

    # (extra) negatives are real, unmutated aptamers from the partition positives
    all_pos_aptamers = set(positives["aptamer"])
    real = set(out_neg["aptamer"]).issubset(all_pos_aptamers)
    print(f"    all negative aptamers are real (unmutated) positives' aptamers: {real}")
    ok &= real

    print("\n" + ("ALL CHECKS PASSED" if ok else "*** VERIFICATION FAILED ***"))
    assert ok, "verification failed - not writing output"

    # ---- write deliverables ---------------------------------------------
    with open(OUTPKL, "wb") as f:
        pickle.dump(out, f)
    out.to_csv(OUTCSV, index=False)
    print(f"\nwrote {OUTPKL}  ({len(out)} rows)")
    print(f"wrote {OUTCSV}")
    print(f"seed used (recorded): {SEED}")


if __name__ == "__main__":
    main()
