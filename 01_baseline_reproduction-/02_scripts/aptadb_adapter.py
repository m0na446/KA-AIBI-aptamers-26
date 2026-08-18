#!/usr/bin/env python3
"""AptaDB -> positives_raw.csv adapter (aptamer-protein POSITIVES only).

AptaDB is a clean relational dump (three CSVs, GBK/CP936-encoded). This adapter:
  1. keeps interaction rows where Target chemistry == "Protein",
  2. takes the aptamer sequence from interaction.csv "Sequence",
  3. gets DNA/RNA from aptamer.csv "Aptamer Chemistry" (join on Apta_index),
  4. attaches the canonical protein sequence fetched from the UniProt REST API by
     accession (TargetID); obsolete/deleted accessions are flagged and dropped,
  5. normalizes the aptamer to its native alphabet (UPPERCASE, A/C/G/T/U/N only;
     T for DNA, U for RNA are NOT interconverted),
  6. emits rows into the shared positives_raw.csv and writes REPORT.md.

No cross-source dedup, no negatives, no length filtering, no T->U — all later.

Run fetch_uniprot.py first (produces uniprot_results.json).
"""
import csv, json, os, sys, collections, datetime

HERE     = os.path.dirname(os.path.abspath(__file__))
APTADB   = os.path.join(HERE, "AptaDB")
UNIPROT  = os.path.join(HERE, "aptadb_uniprot_seqs.json")  # produced by fetch_uniprot.py
OUT_CSV  = os.path.join(HERE, "positives_raw.csv")
REPORT   = os.path.join(HERE, "REPORT.md")

SOURCE   = "aptadb"
ALLOWED  = set("ACGTUN")
COLS = ["aptamer_seq", "aptamer_raw", "aptamer_type", "target_name",
        "protein_seq", "uniprot_acc", "match_conf", "source", "flags"]

def load_csv(name):
    with open(os.path.join(APTADB, name), newline="", encoding="gb18030") as f:
        return list(csv.DictReader(f))

def normalize(raw):
    """Return (aptamer_seq, removed_chars_sorted)."""
    up = raw.strip().upper()
    seq = "".join(c for c in up if c in ALLOWED)
    removed = sorted(set(c for c in up if c not in ALLOWED))
    return seq, removed

def main():
    inter = load_csv("interaction.csv")
    apta  = load_csv("aptamer.csv")
    prot  = load_csv("protein.csv")
    uni   = json.load(open(UNIPROT))

    chem_map = {r["Apta_index"]: (r.get("Aptamer Chemistry") or "").strip() for r in apta}
    name_map = {(r["Uni-port ID"] or "").strip(): (r.get("Protein names") or "").strip() for r in prot}

    protein_rows = [r for r in inter if (r.get("Target chemistry") or "").strip() == "Protein"]

    rows_out = []
    dropped_obsolete = []          # (Index, Apta_index, acc)
    flagged = []                   # (Index, Apta_index, flagstr)
    lowercase_fixed = 0
    dna = rna = other_type = 0
    kept_dna = kept_rna = 0

    for r in protein_rows:
        acc  = (r.get("TargetID") or "").strip()
        idx  = r.get("Index")
        api  = r.get("Apta_index")
        raw  = (r.get("Sequence") or "")
        seq, removed = normalize(raw)
        atype = chem_map.get(api, "")

        if raw.strip() != raw.strip().upper():
            lowercase_fixed += 1
        if atype == "DNA": dna += 1
        elif atype == "RNA": rna += 1
        else: other_type += 1

        # --- flags ---
        flags = []
        if removed:
            shown = ",".join("space" if c == " " else c for c in removed)
            flags.append(f"stripped_nonACGTUN[{shown}]")
        if "T" in seq and "U" in seq:
            flags.append("mixed_T_and_U")
        if atype == "DNA" and "U" in seq and "T" not in seq:
            flags.append("type_DNA_but_seq_RNA")
        if atype == "RNA" and "T" in seq and "U" not in seq:
            flags.append("type_RNA_but_seq_DNA")
        if not atype:
            flags.append("no_declared_chemistry")
        if not seq:
            flags.append("empty_after_normalization")

        # --- protein sequence via UniProt ---
        u = uni.get(acc, {"status": "error"})
        if u.get("status") != "ok":
            dropped_obsolete.append((idx, api, acc, u.get("status"),
                                     (u.get("reason") or {}).get("inactiveReasonType")))
            continue
        protein_seq = u["seq"]

        if atype == "DNA": kept_dna += 1
        elif atype == "RNA": kept_rna += 1

        flagstr = ";".join(flags)
        if flags:
            flagged.append((idx, api, acc, flagstr, raw.strip()))

        rows_out.append({
            "aptamer_seq": seq,
            "aptamer_raw": raw.strip(),
            "aptamer_type": atype,
            "target_name": name_map.get(acc, ""),
            "protein_seq": protein_seq,
            "uniprot_acc": acc,
            "match_conf": "high",
            "source": SOURCE,
            "flags": flagstr,
        })

    # ---- write positives_raw.csv (append to shared file, idempotent on source) ----
    existing = []
    if os.path.exists(OUT_CSV):
        with open(OUT_CSV, newline="", encoding="utf-8") as f:
            rd = csv.DictReader(f)
            if rd.fieldnames != COLS:
                sys.exit(f"ERROR: existing {OUT_CSV} header {rd.fieldnames} != expected {COLS}. "
                         "Refusing to overwrite a differently-schema'd file.")
            existing = [row for row in rd if row.get("source") != SOURCE]
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(existing)
        w.writerows(rows_out)

    # ---- REPORT.md (AptaDB section) ----
    obsolete_accs = sorted({acc for (_, _, acc, _, _) in dropped_obsolete})
    obs_detail = []
    for acc in obsolete_accs:
        u = uni.get(acc, {})
        reason = (u.get("reason") or {})
        n = sum(1 for d in dropped_obsolete if d[2] == acc)
        obs_detail.append((acc, reason.get("inactiveReasonType"),
                           reason.get("deletedReason"), n))

    tc = collections.Counter((r.get("Target chemistry") or "").strip() for r in inter)
    dup_pairs = collections.Counter((ro["aptamer_seq"], ro["uniprot_acc"]) for ro in rows_out)
    n_dup_pairs = sum(1 for k, v in dup_pairs.items() if v > 1)
    n_dup_extra = sum(v - 1 for v in dup_pairs.values() if v > 1)

    ts = datetime.date.today().isoformat()
    L = []
    L.append(f"## AptaDB  ·  source=`aptadb`  ·  {ts}\n")
    L.append("Relational dump (three GBK/CP936-encoded CSVs joined by ID). "
             "Join + UniProt REST sequence fetch — no scraping. Positives only, native alphabet.\n")
    L.append("### Interaction filtering (Target chemistry)\n")
    L.append("| Target chemistry | rows |\n|---|---:|")
    for k, v in tc.most_common():
        mark = "  ← **kept**" if k == "Protein" else ""
        L.append(f"| {k or '(blank)'} | {v}{mark} |")
    L.append(f"\n- Protein interactions kept: **{len(protein_rows)}**")
    L.append(f"- Rows emitted to positives_raw.csv: **{len(rows_out)}**")
    L.append(f"- Rows dropped (obsolete UniProt target): **{len(dropped_obsolete)}**\n")

    L.append("### UniProt protein sequences\n")
    ok = sum(1 for a in uni if uni[a]["status"] == "ok")
    obs = sum(1 for a in uni if uni[a]["status"] == "obsolete")
    err = sum(1 for a in uni if uni[a]["status"] == "error")
    L.append(f"- Unique accessions (TargetID) fetched: **{len(uni)}**  "
             f"(`GET https://rest.uniprot.org/uniprotkb/{{acc}}.fasta`)")
    L.append(f"- Resolved OK: **{ok}**  ·  obsolete/deleted: **{obs}**  ·  hard errors: **{err}**")
    L.append(f"- `match_conf` = **high** for all (deterministic accession lookup).\n")
    if obs_detail:
        L.append("Obsolete accessions (flagged & dropped):\n")
        L.append("| accession | reason | detail | rows dropped |\n|---|---|---|---:|")
        for acc, rt, dr, n in obs_detail:
            L.append(f"| {acc} | {rt} | {dr or ''} | {n} |")
        L.append("")

    L.append("### Aptamer type (DNA/RNA, declared via aptamer.csv)\n")
    L.append(f"- Among {len(protein_rows)} protein interactions: DNA **{dna}**, RNA **{rna}**"
             + (f", other/unknown **{other_type}**" if other_type else ""))
    L.append(f"- Among {len(rows_out)} emitted rows: DNA **{kept_dna}**, RNA **{kept_rna}**")
    L.append(f"- Declared-vs-sequence DNA/RNA conflicts: "
             f"**{sum(1 for x in flagged if 'type_' in x[3])}**\n")

    L.append("### Flagged aptamers (normalization)\n")
    L.append(f"- Sequences with characters stripped (outside A/C/G/T/U/N): "
             f"**{sum(1 for x in flagged if 'stripped' in x[3])}**")
    L.append(f"- Sequences containing both T and U: "
             f"**{sum(1 for x in flagged if 'mixed_T_and_U' in x[3])}**")
    L.append(f"- Rows with lowercase input uppercased: **{lowercase_fixed}**")
    if flagged:
        L.append("\n| Index | Apta_index | acc | flags | raw sequence |\n|---|---|---|---|---|")
        for idx, api, acc, fl, raw in flagged:
            rshow = raw if len(raw) <= 80 else raw[:77] + "..."
            L.append(f"| {idx} | {api} | {acc} | {fl} | `{rshow}` |")
    L.append("")
    L.append("### Within-source duplicate (aptamer_seq, uniprot_acc) pairs\n")
    L.append(f"- Distinct pairs appearing >1×: **{n_dup_pairs}**  "
             f"(**{n_dup_extra}** redundant rows). NOT removed — cross-source/within-source "
             f"dedup is a later step; reported here for visibility.\n")

    section = "\n".join(L) + "\n"
    marker = "## AptaDB  ·  source=`aptadb`"
    header = "# positives_raw.csv — collection report\n\n"
    if os.path.exists(REPORT):
        old = open(REPORT, encoding="utf-8").read()
        if marker in old:
            pre = old.split(marker)[0].rstrip() + "\n\n"
            # keep anything after this section that belongs to other sources
            rest = old.split(marker, 1)[1]
            tail = ""
            if "\n## " in rest:
                tail = "\n## " + rest.split("\n## ", 1)[1]
            open(REPORT, "w", encoding="utf-8").write(pre + section + tail)
        else:
            open(REPORT, "w", encoding="utf-8").write(old.rstrip() + "\n\n---\n\n" + section)
    else:
        open(REPORT, "w", encoding="utf-8").write(header + section)

    print(f"protein interactions kept : {len(protein_rows)}")
    print(f"rows emitted (aptadb)     : {len(rows_out)}")
    print(f"rows dropped (obsolete)   : {len(dropped_obsolete)}  accs={obsolete_accs}")
    print(f"emitted DNA/RNA           : {kept_dna}/{kept_rna}")
    print(f"flagged aptamers          : {len(flagged)}")
    print(f"dup (seq,acc) pairs        : {n_dup_pairs} distinct ({n_dup_extra} redundant rows)")
    print(f"total rows now in CSV     : {len(existing) + len(rows_out)}  (existing non-aptadb: {len(existing)})")
    print(f"wrote: {OUT_CSV}")
    print(f"wrote: {REPORT}")

if __name__ == "__main__":
    main()
