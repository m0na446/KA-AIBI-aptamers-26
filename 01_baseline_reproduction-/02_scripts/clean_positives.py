#!/usr/bin/env python3
"""Clean the merged AptaTrans POSITIVES (positives_raw.csv) via three ORDERED
row-removal stages, tracking attrition at every stage. Emits positives_clean.csv
(same 9-col schema, native sequences intact) and appends a Cleaning section to
REPORT.md.

Does NOT: generate negatives, build the training pickle, convert stored T->U, or
touch/modify dataset_li.pickle (read-only, test split only, for the leak check).

Canonicalisation is for MATCHING only — stored sequences are never mutated.
"""
import csv, os, pickle, collections
import numpy as np

BASE   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # .../Stage 4🌟
DB     = os.path.join(BASE, "Databases")
RAW    = os.path.join(DB, "positives_raw.csv")
OUT    = os.path.join(DB, "positives_clean.csv")
REPORT = os.path.join(DB, "REPORT.md")
LI     = os.path.join(BASE, "dataset_li.pickle")
PROT_FREQ = os.path.join(BASE, "protein_word_freq_3.pickle")

COLS = ["aptamer_seq", "aptamer_raw", "aptamer_type", "target_name",
        "protein_seq", "uniprot_acc", "match_conf", "source", "flags"]

# ================== toggles ==================
DROP_LOW = True          # STAGE 0: drop match_conf=="low" rows (fuzzy UniProt matches)
APTA_MAX_NT   = 200      # STAGE 3: drop aptamers longer than this many nt
PROT_MAX_TOK  = 867      # STAGE 3: drop proteins tokenising to more than this (== prot_max_len)

# ============ VERBATIM from utils.py ============
def word2idx(word, words):
    if word in words.keys():
        return int(words[word])
    return 0

def dna2rna(seq):
    mapping = {'A':'A','C':'C','G':'G', 'U':'U', 'T':'U'}
    result = ""
    for s in seq:
        if s in mapping.keys():
            result += mapping[s]
        else:
            result += 'N'
    return result
# (tokenize_sequences' greedy 3->2->1 loop is mirrored verbatim in count_prot_tokens below)

# ============ replicate _load_protein_words (aptatrans_pipeline.py) ============
def load_prot_words():
    with open(PROT_FREQ, 'rb') as fr:
        words = pickle.load(fr)
        words = words[words["freq"] > words.freq.mean()].seq.values
        return {word: i + 1 for i, word in enumerate(words)}

def count_prot_tokens(seq, words, word_max_len=3):
    """Number of tokens utils.tokenize_sequences would emit for `seq` (greedy 3->2->1,
    skip 1 on no match). Same loop as tokenize_sequences, minus the max_len split."""
    count, i = 0, 0
    while i < len(seq):
        flag = False
        for j in range(word_max_len, 0, -1):
            if i + j <= len(seq):
                if word2idx(seq[i:i+j], words) != 0:
                    flag = True
                    count += 1
                    i += j
                    break
        if flag == False:
            i += 1
    return count

# ============ canonicalisation (MATCHING ONLY) ============
def canon_apta(seq):
    return dna2rna(seq.upper())                       # T->U, non-ACGU -> N (what the model sees)
def canon_prot(seq):
    return seq.upper().replace(" ", "").replace("\t", "").replace("\n", "").replace("*", "")

def main():
    rows = list(csv.DictReader(open(RAW, encoding="utf-8")))
    def src_counts(rs): return dict(collections.Counter(r["source"] for r in rs))
    ladder = []
    n_raw = len(rows)
    ladder.append(("raw", n_raw, src_counts(rows)))
    print(f"raw positives: {n_raw}  {src_counts(rows)}")

    # ---------------- STAGE 0: low-confidence drop ----------------
    if DROP_LOW:
        low = [r for r in rows if r["match_conf"] == "low"]
        rows = [r for r in rows if r["match_conf"] != "low"]
        n_low = len(low)
    else:
        n_low = 0
    ladder.append(("after low-drop", len(rows), src_counts(rows)))
    print(f"\nSTAGE 0 (low-confidence, DROP={DROP_LOW}): in {n_raw}, low dropped {n_low}, remaining {len(rows)}")

    # ---------------- STAGE 1: dedup within + across sources ----------------
    src_rank  = {"aptadb": 0, "utexas": 1}
    conf_rank = {"high": 0, "low": 1}
    groups = collections.OrderedDict()
    for idx, r in enumerate(rows):
        k = (canon_apta(r["aptamer_seq"]), canon_prot(r["protein_seq"]))
        groups.setdefault(k, []).append((idx, r))
    dupes_removed = 0
    cross_source = 0
    keep_idx = []
    for k, members in groups.items():
        if len(members) > 1:
            dupes_removed += len(members) - 1
            srcs = {m[1]["source"] for m in members}
            if "aptadb" in srcs and "utexas" in srcs:
                cross_source += 1
        winner = min(members, key=lambda im: (src_rank.get(im[1]["source"], 9),
                                              conf_rank.get(im[1]["match_conf"], 9),
                                              im[0]))
        keep_idx.append(winner[0])
    keep_idx.sort()                                   # preserve original order
    rows = [rows[i] for i in keep_idx]
    ladder.append(("after dedup", len(rows), src_counts(rows)))
    print(f"STAGE 1 (dedup): in {ladder[-2][1]}, dupes removed {dupes_removed} "
          f"(cross-source aptadb∩utexas collisions {cross_source}), remaining {len(rows)}")

    # ---------------- STAGE 2: leakage removal vs Li TEST set ----------------
    d = pickle.load(open(LI, "rb"))
    test = d[d["dataset"] == "test dataset"]
    assert len(test) == 580, f"expected 580 test rows, got {len(test)}"
    T = {canon_apta(a) for a in test["aptamer"].tolist()}    # BOTH labels
    leaks = [r for r in rows if canon_apta(r["aptamer_seq"]) in T]
    rows  = [r for r in rows if canon_apta(r["aptamer_seq"]) not in T]
    n_leaks = len(leaks)
    ladder.append(("after leak-removal", len(rows), src_counts(rows)))
    print(f"STAGE 2 (Li-test leakage): test aptamers loaded {len(test)} "
          f"({len(T)} distinct canon), positives dropped as LEAKS {n_leaks}, remaining {len(rows)}")

    # ---------------- STAGE 3: length filter ----------------
    prot_words = load_prot_words()
    prot_dropped, apta_dropped, survivors = [], [], []
    for r in rows:
        ntok = count_prot_tokens(r["protein_seq"], prot_words)
        if ntok > PROT_MAX_TOK:
            prot_dropped.append((r, ntok, len(r["protein_seq"])))
            continue
        if len(r["aptamer_seq"]) > APTA_MAX_NT:
            apta_dropped.append((r, len(r["aptamer_seq"])))
            continue
        survivors.append(r)
    rows = survivors
    ladder.append(("after length", len(rows), src_counts(rows)))
    print(f"STAGE 3 (length): proteins dropped >{PROT_MAX_TOK} tokens: {len(prot_dropped)}, "
          f"aptamers dropped >{APTA_MAX_NT} nt: {len(apta_dropped)}, remaining {len(rows)}")
    for r, ntok, aa in prot_dropped:
        print(f"    protein DROP: {ntok} tokens, {aa} aa  acc={r['uniprot_acc']} src={r['source']}")
    for r, ln in apta_dropped:
        print(f"    aptamer DROP: {ln} nt  acc={r['uniprot_acc']} src={r['source']}")

    # ---------------- OUTPUT ----------------
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)

    final_src = src_counts(rows)
    print(f"\nFINAL: {len(rows)} rows  {final_src}")
    print(f"wrote: {OUT}")

    # ---- append Cleaning section to REPORT.md ----
    def fmt_src(s): return f"aptadb {s.get('aptadb',0)} / utexas {s.get('utexas',0)}"
    L = []
    L.append("## Cleaning  ·  positives_raw.csv → positives_clean.csv\n")
    L.append("Three ordered row-removal stages on the merged positives. Canonicalisation "
             "(`dna2rna`: T→U, non-ACGU→N for aptamers; uppercase+strip whitespace/`*` for "
             "proteins) is for MATCHING only — stored sequences stay native. The Li benchmark "
             "test split is read-only (leak check); it is never filtered or modified.\n")
    L.append("### Attrition ladder\n")
    L.append("| stage | rows | aptadb | utexas |\n|---|---:|---:|---:|")
    for name, n, s in ladder:
        L.append(f"| {name} | {n} | {s.get('aptadb',0)} | {s.get('utexas',0)} |")
    L.append("")
    L.append(f"- **STAGE 0 — low-confidence** (DROP={DROP_LOW}): dropped **{n_low}** `match_conf==low` rows.")
    L.append(f"- **STAGE 1 — dedup** (key = canon(aptamer)×canon(protein), keep aptadb>utexas then high>low then first): "
             f"removed **{dupes_removed}** duplicates; **{cross_source}** collisions were cross-source (aptadb∩utexas).")
    L.append(f"- **STAGE 2 — Li-test leakage** (aptamer-level, both labels, {len(T)} distinct canon test aptamers): "
             f"dropped **{n_leaks}** positives whose aptamer appears in the frozen test set — "
             f"**that is how contaminated a naive run would have been.**")
    L.append(f"- **STAGE 3 — length**: dropped **{len(prot_dropped)}** proteins >{PROT_MAX_TOK} tokens "
             f"(token cap, not residue cap) and **{len(apta_dropped)}** aptamers >{APTA_MAX_NT} nt.")
    L.append(f"\n**Final: {len(rows)} clean positives** ({fmt_src(final_src)}).  "
             f"Ladder: {n_raw} → {ladder[1][1]} → {ladder[2][1]} → {ladder[3][1]} → {ladder[4][1]}.\n")
    section = "\n".join(L) + "\n"

    marker = "## Cleaning  ·"
    old = open(REPORT, encoding="utf-8").read() if os.path.exists(REPORT) else "# positives_raw.csv — collection report\n\n"
    if marker in old:
        pre = old.split(marker)[0].rstrip()
        old = pre + "\n\n" + section
    else:
        old = old.rstrip() + "\n\n---\n\n" + section
    open(REPORT, "w", encoding="utf-8").write(old)
    print(f"wrote: {REPORT} (Cleaning section)")

if __name__ == "__main__":
    main()
