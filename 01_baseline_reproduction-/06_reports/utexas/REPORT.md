# positives_raw.csv — collection report

## AptaDB  ·  source=`aptadb`  ·  2026-07-28

Relational dump (three GBK/CP936-encoded CSVs joined by ID). Join + UniProt REST sequence fetch — no scraping. Positives only, native alphabet.

### Interaction filtering (Target chemistry)

| Target chemistry | rows |
|---|---:|
| Protein | 639  ← **kept** |
| Molecule | 393 |
| Cell | 189 |
| Other | 129 |

- Protein interactions kept: **639**
- Rows emitted to positives_raw.csv: **636**
- Rows dropped (obsolete UniProt target): **3**

### UniProt protein sequences

- Unique accessions (TargetID) fetched: **194**  (`GET https://rest.uniprot.org/uniprotkb/{acc}.fasta`)
- Resolved OK: **192**  ·  obsolete/deleted: **2**  ·  hard errors: **0**
- `match_conf` = **high** for all (deterministic accession lookup).

Obsolete accessions (flagged & dropped):

| accession | reason | detail | rows dropped |
|---|---|---|---:|
| C7EXM1 | DELETED | Not part of a reference proteome | 1 |
| E0Z2R8 | DELETED | Not part of a reference proteome | 2 |

### Aptamer type (DNA/RNA, declared via aptamer.csv)

- Among 639 protein interactions: DNA **475**, RNA **164**
- Among 636 emitted rows: DNA **473**, RNA **163**
- Declared-vs-sequence DNA/RNA conflicts: **0**

### Flagged aptamers (normalization)

- Sequences with characters stripped (outside A/C/G/T/U/N): **3**
- Sequences containing both T and U: **1**
- Rows with lowercase input uppercased: **2**

| Index | Apta_index | acc | flags | raw sequence |
|---|---|---|---|---|
| 230 | Apta_226 | P05412 | stripped_nonACGTUN[-] | `GGGAGATCACTTACGGCACCGTATAGTCGTACATGAA-CGAGTGTGAGTGTTAAGCCTTTG-GCGACAGGGCTCGGAACC` |
| 305 | Apta_296 | P10696 | mixed_T_and_U | `AUACCAGCUUAUUCAAUUGCCUGAAAACCUGGUCUCUCUGUCAGCAAAGACUAUGTUGAGAUAGUAAGUGCAAUCU` |
| 491 | Apta_486 | Q7AP54 | stripped_nonACGTUN[.] | `GGGAGGGATTGGGTGGGCACAGCTCGCTGATAGGTCCTGGTCTCAC.` |
| 1170 | Apta_1114 | P03129 | stripped_nonACGTUN[3] | `TAATACGACTCACTATAGGGAGACCCAAGCCGATTTATTTTGTGCAGCTTTTGTTCCCTTTAGTGAGGGTTAATT3` |

### Within-source duplicate (aptamer_seq, uniprot_acc) pairs

- Distinct pairs appearing >1×: **2**  (**2** redundant rows). NOT removed — cross-source/within-source dedup is a later step; reported here for visibility.

---

## UTexas  ·  source=`utexas`  ·  2026-07-30

UTexas Aptamer Dataset (Zenodo 10.5281/zenodo.8387047, `..._Sept2023.xlsx`, one `Dataset` sheet). Clean bulk download. **The file has no target-type column**, so protein targets are found by precise exclusion of non-proteins + strict UniProt name resolution (reviewed-first, organism-aware, unambiguous=high else low).

- Aptamer records downloaded: **1495**
- Rows emitted (source=utexas): **838**  ·  unique protein targets kept: **302**

### Target classification (no native category field)

| category | unique targets | rows | disposition |
|---|--:|--:|---|
| protein_candidate | 361 | 957 | → UniProt |
| small_molecule | 93 | 248 | dropped |
| cell_organism | 100 | 267 | dropped |
| nucleic_acid | 5 | 21 | dropped |
| material | 1 | 1 | dropped |
| other_drop | 1 | 1 | dropped |

### UniProt resolution of protein-candidate targets

- Unique protein-candidate targets: **361** → high **187**, low **118**, failed **56**
- Rows: high-confidence **544**, low-confidence **294**, dropped (target unresolved) **119** rows
- `high` = reviewed + organism-consistent + unambiguous exact identity; `low` = best reviewed hit but fuzzy/ambiguous/organism-defaulted (acc still recorded); curated overrides used for viral chains, allergens, IgE, PDGF subunits.
- Full per-target audit: `utexas_targets_audit.tsv`

### Aptamer type & chemistry

- Emitted rows: DNA **450**, RNA **388**
- Declared chemistry (all downloaded rows, top): ssDNA=896, ssRNA=438, 2'-fluoro-RNA=108, 2'-amino-RNA=23, 5-uracil-modified-DNA=7, 2'-O-Me-RNA=6

### Flagged aptamers (sequence normalisation)

- Emitted rows with a sequence flag: **317** (5'/3' end-markers are removed silently and NOT flagged)
  - `uniprot_curated_override`: 220
  - `target_selected_on_cells`: 73
  - `stripped_nonACGTUN`: 32
  - `inline_modification_annotation`: 13
  - `iupac_ambiguity_code`: 10
  - `type_inferred`: 3
  - `multi_sequence_suspected`: 3
  - `mixed_T_and_U`: 3

---

## Cleaning  ·  positives_raw.csv → positives_clean.csv

Three ordered row-removal stages on the merged positives. Canonicalisation (`dna2rna`: T→U, non-ACGU→N for aptamers; uppercase+strip whitespace/`*` for proteins) is for MATCHING only — stored sequences stay native. The Li benchmark test split is read-only (leak check); it is never filtered or modified.

### Attrition ladder

| stage | rows | aptadb | utexas |
|---|---:|---:|---:|
| raw | 1474 | 636 | 838 |
| after low-drop | 1180 | 636 | 544 |
| after dedup | 1151 | 633 | 518 |
| after leak-removal | 1102 | 602 | 500 |
| after length | 1052 | 577 | 475 |

- **STAGE 0 — low-confidence** (DROP=True): dropped **294** `match_conf==low` rows.
- **STAGE 1 — dedup** (key = canon(aptamer)×canon(protein), keep aptadb>utexas then high>low then first): removed **29** duplicates; **14** collisions were cross-source (aptadb∩utexas).
- **STAGE 2 — Li-test leakage** (aptamer-level, both labels, 415 distinct canon test aptamers): dropped **49** positives whose aptamer appears in the frozen test set — **that is how contaminated a naive run would have been.**
- **STAGE 3 — length**: dropped **49** proteins >867 tokens (token cap, not residue cap) and **1** aptamers >200 nt.

**Final: 1052 clean positives** (aptadb 577 / utexas 475).  Ladder: 1474 → 1180 → 1151 → 1102 → 1052.

