#!/usr/bin/env python
"""
inspect_dataset.py  --  read-only forensic dump of AptaTrans data/dataset_li.pickle.

WHY THIS EXISTS
    We need the EXACT format of data/dataset_li.pickle so a NEW theranostic-aptamer
    dataset can be built to load through the same pipeline unchanged. The pickle and
    the loader code (utils.py / aptatrans_pipeline.py) live only inside a full clone
    of https://github.com/pnumlb/AptaTrans -- on IBEX that is /ibex/user/dovletgo/
    AptaTrans -- so this must be RUN THERE, not on a laptop that only has the deploy
    scripts.

HOW TO RUN (on the IBEX login node -- light CPU work, no GPU, like setup_ibex.sh)
    source /ibex/user/dovletgo/miniforge3/etc/profile.d/conda.sh
    conda activate aptatrans
    cd /ibex/user/dovletgo/AptaTrans
    python inspect_dataset.py

WHAT IT PRODUCES
    - a full schema report on stdout
    - DATA_FORMAT.md in the repo root  (the reference to build the new dataset against)
    - one "template row": the exact schema a single new aptamer-protein pair must match

GUARANTEE
    It only READS data/dataset_li.pickle. It never writes, moves, or deletes it.

DESIGN
    Section 1 (raw pickle) needs only pandas + numpy and answers almost everything:
    columns, dtypes, split, labels, DNA-vs-RNA, lengths, example rows.
    Section 2 (loader contract) additionally imports utils.py / aptatrans_pipeline.py
    to show HOW a raw sequence becomes model input (T->U? k-mer? padding?). If those
    heavy imports fail, Section 2 is skipped and Section 1 still stands.
"""

import os
import sys
import pickle
import inspect
import collections

PICKLE = "./data/dataset_li.pickle"
OUT_MD = "./DATA_FORMAT.md"

NUCS = set("ACGTUNacgtun")                      # nucleotide alphabet (+ N, + lowercase)
AA20 = set("ACDEFGHIKLMNPQRSTVWY")              # standard 20 amino acids
# expected counts from the prompt/notes -- REPORT match/mismatch, never assume
EXPECT = {"train": None, "test": 580, "test_pos": 145, "test_neg": 435}
# NOTE: the pasted prompt said "2,320 train" but our IBEX notes say the train pool is
# 4,640 (-> 3,944/696 at a 15% val split). Left as None on purpose: this script
# prints the TRUE count so you can settle it -- do not trust 2,320 blindly.

md = []  # lines accumulated into DATA_FORMAT.md


def out(line=""):
    print(line, flush=True)
    md.append(line)


def h(title):
    out()
    out(f"## {title}")
    out()


# --------------------------------------------------------------------------- #
# 0. confirm the pickle is a REAL file, not a Git-LFS pointer (the phase-f trap)
# --------------------------------------------------------------------------- #
def confirm_real_file():
    if not os.path.exists(PICKLE):
        sys.exit(f"[STOP] {PICKLE} not found. Run this from the AptaTrans repo root "
                 f"(the clone that has data/, utils.py, aptatrans_pipeline.py).")
    size = os.path.getsize(PICKLE)
    kb = size / 1024
    # a real .pickle here is multiple MB; a Git-LFS pointer is ~130 bytes of text
    if size < 100 * 1024:
        with open(PICKLE, "rb") as f:
            head = f.read(200)
        looks_lfs = b"git-lfs" in head or b"version https://" in head
        sys.exit(f"[STOP] {PICKLE} is only {size} bytes"
                 + (" and looks like a Git-LFS POINTER, not real data.\n"
                    "       Fix on IBEX:  cd /ibex/user/dovletgo/AptaTrans && git lfs pull\n"
                    if looks_lfs else " -- far too small to be the real dataset.\n")
                 + "       (This is exactly the phase-f trap in setup_ibex.sh.)")
    out(f"[ok] {PICKLE} is {kb:,.0f} KB -- a real data file, not an LFS pointer.")


# --------------------------------------------------------------------------- #
# helpers for column classification
# --------------------------------------------------------------------------- #
def charset_of(series, sample=500):
    """Union of characters across up to `sample` string values."""
    chars = set()
    n = 0
    for v in series:
        if isinstance(v, str):
            chars |= set(v)
            n += 1
            if n >= sample:
                break
    return chars


def length_stats(series):
    lens = [len(v) for v in series if hasattr(v, "__len__")]
    if not lens:
        return None
    return min(lens), max(lens), sum(lens) / len(lens)


def classify_column(name, series):
    """Guess role: nucleotide (aptamer), protein, label, split, or other."""
    non_null = series.dropna() if hasattr(series, "dropna") else series
    # tokenized already? (elements are lists/arrays/ints, not str)
    sample_val = next((v for v in non_null), None)
    if isinstance(sample_val, (list, tuple)) or hasattr(sample_val, "shape"):
        return "tokenized/array"
    if isinstance(sample_val, str):
        cs = charset_of(non_null)
        letters = {c for c in cs if c.isalpha()}
        up = {c.upper() for c in letters}
        if up and up <= (NUCS | {c.upper() for c in NUCS}):
            return "nucleotide"          # aptamer (DNA/RNA)
        if up and up <= AA20 | set("XBZUO*"):
            return "protein"
        return "string/other"
    # small discrete set -> label or split
    try:
        uniq = set(non_null.unique())
    except Exception:
        uniq = set(non_null)
    if uniq <= {0, 1, True, False}:
        return "label(binary)"
    if any(isinstance(u, str) and ("train" in u.lower() or "test" in u.lower())
           for u in uniq):
        return "split"
    return f"discrete({len(uniq)} vals)" if len(uniq) <= 10 else "other"


# --------------------------------------------------------------------------- #
# 1. raw pickle inspection  (pandas/numpy only)
# --------------------------------------------------------------------------- #
def inspect_raw():
    import pandas as pd

    try:
        obj = pd.read_pickle(PICKLE)
    except Exception as e:
        out(f"[warn] pd.read_pickle failed ({e}); falling back to pickle.load")
        with open(PICKLE, "rb") as f:
            obj = pickle.load(f)

    h("Top-level structure")
    out(f"- Python type: `{type(obj).__module__}.{type(obj).__name__}`")

    if not hasattr(obj, "columns"):
        out(f"- NOT a DataFrame. repr (truncated):")
        out("```")
        out(repr(obj)[:1500])
        out("```")
        out("\n[note] Non-DataFrame container -- inspect keys/shape above and adapt.")
        return obj, None

    df = obj
    out(f"- pandas DataFrame, shape = **{df.shape[0]} rows x {df.shape[1]} cols**")
    out()
    out("| column | dtype | role (guessed) | example |")
    out("|---|---|---|---|")
    roles = {}
    for c in df.columns:
        role = classify_column(c, df[c])
        roles[c] = role
        ex = repr(next((v for v in df[c].dropna()), None))
        if len(ex) > 40:
            ex = ex[:37] + "..."
        out(f"| `{c}` | {df[c].dtype} | {role} | {ex} |")

    # identify key columns by role
    split_col = next((c for c, r in roles.items() if r == "split"), None)
    label_col = next((c for c, r in roles.items() if r == "label(binary)"), None)
    apta_col = next((c for c, r in roles.items() if r == "nucleotide"), None)
    prot_col = next((c for c, r in roles.items() if r == "protein"), None)

    # ---- split ----
    h("Train / test split")
    if split_col:
        vc = df[split_col].value_counts()
        out(f"- split column: `{split_col}`")
        for k, v in vc.items():
            out(f"  - `{k}` : {v}")
        # map to train/test regardless of exact label text
        train_mask = df[split_col].astype(str).str.contains("train", case=False)
        test_mask = df[split_col].astype(str).str.contains("test", case=False)
    else:
        out("- [!] no split column auto-detected; treating all rows as one set.")
        train_mask = df.index == df.index  # all True
        test_mask = df.index != df.index   # all False

    n_train, n_test = int(train_mask.sum()), int(test_mask.sum())
    out(f"- train rows: **{n_train}**"
        + (f"   (prompt claimed 2,320 -- notes say ~4,640; TRUE = {n_train})"))
    out(f"- test rows:  **{n_test}**"
        + (f"   {'MATCH' if n_test == EXPECT['test'] else 'MISMATCH vs expected 580'}"))

    # ---- labels ----
    h("Label column")
    if label_col:
        out(f"- label column: `{label_col}`  (dtype {df[label_col].dtype})")
        out(f"- global value counts: {dict(df[label_col].value_counts())}")
        for tag, mask in [("train", train_mask), ("test", test_mask)]:
            if mask.sum():
                sub = df.loc[mask, label_col]
                pos = int((sub == sub.max()).sum())
                neg = int(len(sub) - pos)
                extra = ""
                if tag == "test":
                    ok = (pos == EXPECT["test_pos"] and neg == EXPECT["test_neg"])
                    extra = "  MATCH (145/435)" if ok else "  CHECK vs expected 145/435"
                out(f"  - {tag}: pos={pos}  neg={neg}{extra}")
    else:
        out("- [!] no binary label column auto-detected -- inspect the table above.")

    # ---- aptamer ----
    h("Aptamer (nucleotide) column")
    if apta_col:
        cs = charset_of(df[apta_col])
        up = {c.upper() for c in cs if c.isalpha()}
        has_t, has_u = "T" in up, "U" in up
        kind = ("DNA (has T, no U)" if has_t and not has_u else
                "RNA (has U, no T)" if has_u and not has_t else
                "MIXED T and U (!)" if has_t and has_u else "no T/U (?)")
        ls = length_stats(df[apta_col])
        out(f"- column: `{apta_col}`")
        out(f"- character set: {sorted(cs)}")
        out(f"- **{kind}**  -- this decides whether new data needs T<->U conversion")
        out(f"- uppercase only: {cs == {c.upper() for c in cs}}")
        non_std = up - set('ACGTU')
        out(f"- chars outside A/C/G/T/U: {sorted(non_std) if non_std else 'none'}")
        if ls:
            out(f"- length min/max/mean: {ls[0]} / {ls[1]} / {ls[2]:.1f}")
    else:
        out("- [!] no nucleotide column auto-detected.")

    # ---- protein ----
    h("Protein column")
    if prot_col:
        cs = charset_of(df[prot_col])
        up = {c.upper() for c in cs if c.isalpha()}
        ls = length_stats(df[prot_col])
        out(f"- column: `{prot_col}`")
        out(f"- character set: {sorted(cs)}")
        out(f"- standard 20-aa only: {up <= AA20}   extra: {sorted(up - AA20) or 'none'}")
        if ls:
            out(f"- length min/max/mean: {ls[0]} / {ls[1]} / {ls[2]:.1f}")
    else:
        out("- [!] no protein column auto-detected.")

    # ---- example rows ----
    h("Example rows (verbatim)")
    for i in range(min(3, len(df))):
        out(f"### row {i}")
        out("```")
        for c in df.columns:
            v = df.iloc[i][c]
            s = repr(v)
            out(f"{c} = {s[:200] + ('...' if len(s) > 200 else '')}")
        out("```")

    # ---- template row ----
    h("Template row -- schema a NEW aptamer-protein pair must match")
    out("| column | dtype | what to put |")
    out("|---|---|---|")
    for c in df.columns:
        r = roles[c]
        guide = {
            "nucleotide": "aptamer sequence, string, same alphabet/case as above",
            "protein": "protein sequence, string, standard 20-aa",
            "label(binary)": "0 or 1 (non-binder / binder)",
            "split": "'training dataset' or 'test dataset' (exact text as above)",
        }.get(r, "match the example value / dtype shown")
        out(f"| `{c}` | {df[c].dtype} | {guide} |")

    return df, dict(split_col=split_col, label_col=label_col,
                    apta_col=apta_col, prot_col=prot_col)


# --------------------------------------------------------------------------- #
# 2. loader contract  (imports the repo code; best-effort)
# --------------------------------------------------------------------------- #
def inspect_loader():
    h("Loader contract (how the pickle becomes model input)")
    try:
        import utils
        for fn in ("get_dataset", "API_Dataset"):
            obj = getattr(utils, fn, None)
            if obj is None:
                out(f"- utils.{fn}: NOT FOUND")
                continue
            out(f"### utils.{fn}")
            out("```python")
            out(inspect.getsource(obj).rstrip())
            out("```")
    except Exception as e:
        out(f"- [skip] could not import/inspect utils.py ({e})")

    # scan aptatrans_pipeline.py text for the transforms that bite new data
    h("Transform scan in aptatrans_pipeline.py / utils.py")
    keys = ("replace", "upper", "kmer", "k_mer", "token", "pad", "max_len",
            "'U'", '"U"', "'T'", '"T"', "encode", "vocab")
    for path in ("aptatrans_pipeline.py", "utils.py"):
        if not os.path.exists(path):
            out(f"- {path}: not present")
            continue
        out(f"### {path}")
        out("```")
        with open(path, encoding="utf-8", errors="replace") as f:
            for n, line in enumerate(f, 1):
                low = line.lower()
                if any(k.lower() in low for k in keys):
                    out(f"{n:4d}: {line.rstrip()}")
        out("```")


# --------------------------------------------------------------------------- #
def main():
    out("# DATA_FORMAT.md -- dataset_li.pickle schema (auto-generated)")
    out()
    out("Generated by inspect_dataset.py. READ-ONLY inspection of "
        "`data/dataset_li.pickle`.")
    confirm_real_file()
    inspect_raw()
    inspect_loader()

    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print(f"\n[written] {OUT_MD}", flush=True)


if __name__ == "__main__":
    main()
