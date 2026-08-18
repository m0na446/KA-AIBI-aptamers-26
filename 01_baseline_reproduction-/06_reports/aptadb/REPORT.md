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

