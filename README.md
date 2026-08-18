# Evaluating Binding Predictors for Aptamer Discovery

### Construction Gaps in Interaction Benchmarks

Mona Yassine, Abeer Albakran, Kerven Durdymyradov · KAUST Academy, August 2026

---

Code, data and results for a reproducibility audit of
[AptaTrans](https://github.com/PNUMLB/AptaTrans) and an evaluation of whether
learned aptamer–protein binding predictors work on protein targets they have
not seen during training.

**Summary of the finding.** Reported performance on the benchmark this field
uses reflects recognition of protein targets seen during training rather than
learned aptamer–protein interaction. Under evaluation where no target appears
in more than one partition, no configuration we tested performs above chance,
including one built on ESM-2 protein language model embeddings.

---

## Repository layout

```
dataset/                       the released dataset
01_baseline_reproduction/      reproducibility audit of the released artifacts
02_target_disjoint_evaluation/ re-curation, protein-grouped split, all runs
```

Both stage folders use the same seven subfolders:

| | |
|---|---|
| `01_data/` | dataset pickles and CSVs at every stage |
| `02_scripts/` | curation, split construction, negative regeneration, training, evaluation |
| `03_slurm/` | job scripts as submitted |
| `04_results/` | per-run `results.json`, plus aggregated summaries |
| `05_logs/` | training logs, per-epoch validation metrics |
| `06_reports/` | curation reports per data source, protocol notes |
| `07_weights/` | fine-tuned checkpoints (omitted from the repository; see the closing note) |

Stage 01 uses one subfolder per run or per source inside `03_slurm/`,
`04_results/`, `06_reports/` and `07_weights/`, because several files exist in
more than one differing version and none were renamed. Stage 02 keeps these
flat.

Some dataset files appear in both stage folders, since both stages drew on the
same sources. Each stage keeps its own copy so its scripts run without
reference to the other. The released dataset is at the top level under
`dataset/`.

---

## The four defects in the released artifacts

Each would inflate the reported ROC-AUC of 0.921 on its own.

**1 — The distributed weights are not the weights that were evaluated.**
Scoring the released fine-tuned checkpoint on the paper's own test partition
gives ROC-AUC 1.000, accuracy 1.000, MCC 1.000: all 580 pairs classified
correctly. Pair-level overlap between the partitions is only 5 of 578 unique
test pairs, too small to account for this.

**2 — Checkpoint selection uses the test set.** `_train_epoch` in
`aptatrans_pipeline.py` saves whichever checkpoint maximises test ROC-AUC.
There is no validation partition in the fine-tuning path.

**3 — The partitions are not target-disjoint.** Of the 121 proteins in the test
partition, 120 (99.2%) also appear in training, along with 406 of 415 aptamers
(97.8%). Across the dataset as a whole these are 83.3% and 57.3%; the test-side
figures are what matter for interpreting the reported result. The file also
contains 18 exactly duplicated rows.

**4 — The code does not run on current PyTorch.** The repository pins
`torch==2.0.1` and ships no environment specification. Under newer builds the
attention module fails with `CUBLAS_STATUS_INVALID_VALUE` from
`cublasSgemmStridedBatched`, reproducible on synthetic tensors independent of
the model. Two dependencies are absent from the stated requirements: `einops`,
and `matplotlib`, which is imported at `aptatrans_pipeline.py` line 6.
`config/default.yaml` also ships with `dim: 64` and must be patched to
`dim: 128` or the released checkpoints will not load. On IBEX,
`machine_learning/2025.01` works and `2026.02` does not.

---

## A second gap, exposed by correcting the third

Splitting by protein is the obvious fix for target overlap. Doing so reveals a
property of the benchmark that random splitting conceals.

For the majority of test positives, the aptamer appears in the training
partition **only as a negative**. Negative pairs are built by pairing each
aptamer with proteins it is not reported to bind, so under a target-disjoint
partition an aptamer's negatives and its positive can land on opposite sides:

```
    A1 binds P0                          (A1, P0)  positive
    negatives built for A1               (A1, P1)  negative
                                         (A1, P2)  negative
                                         (A1, P3)  negative

    partition by protein:

        TRAIN   (A1, P1) negative
                (A1, P2) negative        model learns: A1 does not bind
                (A1, P3) negative
        ------------------------------------------------------------
        TEST    (A1, P0) positive        the one case where A1 does bind
```

Measured across four datasets:

| Dataset and split | Inverted test positives | Accuracy from aptamer's training label | Accuracy always predicting negative |
|---|---|---|---|
| Li et al., as distributed | 131/145 (90.3%) | 71.3% | 76.1% |
| Re-curated, row-level | 183/237 (77.2%) | 72.6% | 76.7% |
| Re-curated, protein-grouped | 175/233 (75.1%) | 72.2% | 77.4% |
| Li et al., protein-grouped | 133/144 (92.4%) | 68.5% | 76.1% |

The inversion is present in the reference benchmark as distributed. In every
dataset, predicting a test pair's label from that aptamer's training history is
**less accurate** than predicting the negative class unconditionally, so the
history points the wrong way. Under random splitting the model can identify the
protein instead and never relies on it; remove the overlap and it is the only
signal available, which is what produces below-chance rather than chance-level
scores.

Regenerating negatives within each partition after splitting removes the
inversion entirely (0/233) and raises the target-disjoint result from
0.465 ± 0.010 to 0.515 ± 0.020.

---

## Results

### Performance against target overlap

| Data | Split | Negatives | Test-side overlap | Test ROC-AUC |
|---|---|---|---|---|
| Li et al. | random, as shipped | before split | 99.2% | 0.753 ± 0.022 |
| Re-curated | row-level random | before split | 98.0% | 0.689 ± 0.019 |
| Li et al. | protein-grouped | before split | 0% | 0.428 ± 0.019 |
| Re-curated | protein-grouped | before split | 0% | 0.465 ± 0.010 |
| Re-curated | protein-grouped | **after split** | 0% | **0.515 ± 0.020** |

The last row is the only condition free of both gaps, and is what the
conclusions rest on. The two overlapping conditions land within 0.065 of one
another despite differing in dataset, curation, source databases and partition
size.

### Stage 01: reproducing the reference

Retraining from the clean pretrained encoders with a validation split carved
out of the training partition, on the Li et al. data under its distributed
partition:

| Run | Test ROC-AUC | Accuracy | F1 | MCC |
|---|---|---|---|---|
| Paper, reported | 0.921 | 0.876 | 0.761 | 0.679 |
| Released weights | 1.000 | 1.000 | 1.000 | 1.000 |
| Single seed, job 48984032 | 0.7386 | 0.7379 | 0.5394 | 0.3652 |
| Seed sweep, n=3 | 0.753 ± 0.022 | 0.7845 ± 0.0196 | 0.5484 ± 0.0465 | 0.4105 ± 0.0515 |
| Exact replication | 0.769 | 0.250 | 0.400 | 0.000 |

Per seed the sweep gave 0.7318, 0.7760 and 0.7501, selected at epochs 80, 151
and 165 on validation ROC-AUC of 0.9740, 0.9580 and 0.9674. Scoring the
final-epoch weights instead gives 0.751 ± 0.015, so the gap between validation
and test is not an artifact of choosing the best epoch. Validation was 15% of
the training partition, drawn at random and stratified on the label, so it
carries near-total protein overlap with training; the gap between validation at
0.97 and test at 0.75 is the same effect this work characterises, appearing
within a single run.

The exact replication withholds no validation data and selects the checkpoint
on test ROC-AUC exactly as the reference code does. It reaches 0.769, close to
the validation-selected figure rather than to the reported 0.921, so selection
on test does not account for the remaining gap.

### Released weights, with and without targets they had seen

39 of the 106 proteins in our grouped test partition appear in the Li et al.
training data. Removing them gives a subset unseen by both models.

| Model | Test partition | ROC-AUC | MCC |
|---|---|---|---|
| Released AptaTrans | grouped, 947 rows | 0.572 | 0.000 |
| Released AptaTrans | doubly-disjoint, 704 rows | **0.444** | 0.000 |
| Ours | doubly-disjoint, 704 rows | 0.467 | 0.000 |
| Ours | grouped, 947 rows | 0.465 | 0.000 |

Removing the 39 seen proteins drops the released model by 0.128. Ours, having
seen none of them either way, does not move. Both assign the positive label to
every pair in the disjoint subset.

### Is protein representation the bottleneck?

Substituting ESM-2 (650M, pretrained on ~65M UniRef sequences) for AptaTrans's
3-mer transformer encoder, on the corrected split:

| Model | ROC-AUC | MCC |
|---|---|---|
| Logistic regression, ESM-2 + aptamer k-mers | 0.531 | 0.032 |
| MLP (256 hidden), ESM-2 + aptamer k-mers | 0.561 ± 0.009 | 0.090 |
| Ablation: aptamer k-mers only | 0.529 | 0.044 |
| Ablation: ESM-2 embeddings only | **0.500** | 0.000 |
| AptaTrans, same split | 0.515 ± 0.020 | 0.031 ± 0.028 |

Protein-only scores exactly 0.500 with MCC 0.000, the expected null, confirming
the split leaks no protein-level label information. Aptamer-only scores 0.529
and the full model 0.531: adding a 1280-dimensional protein embedding improves
ROC-AUC by 0.002. What signal exists comes from properties of individual
aptamer sequences, not from the pairing.

---

## Dataset

| File | Rows | Description |
|---|---|---|
| `dataset_li.pickle` | 2,900 | AptaTrans reference, as distributed |
| `dataset_aptamize.pickle` | 4,788 | Re-curated from AptaDB and UTexas, before filtering |
| `dataset_split.pickle` | 4,733 | Protein-grouped 70/10/20, negatives from before the split |
| `dataset_rowsplit.pickle` | 4,733 | Same rows, row-level random split |
| `dataset_split_disjoint.pickle` | 4,490 | Test set filtered to proteins unseen by both models |
| `dataset_li_grouped.pickle` | 2,900 | Li et al. data, protein-grouped |
| `dataset_split_negfix.pickle` | 4,740 | **Corrected: negatives generated within partitions** (identical to the final, released dataset under `dataset/`) |
| `protein_embeddings_esm2.npz` | 369 × 1280 | ESM-2 embeddings, so the baseline reruns without a GPU |

`dataset_split_negfix.pickle` is the one to use.

**Schema.** Four columns matching the AptaTrans pickle: `label`
(`positive`/`negative`), `aptamer`, `protein`, `dataset`
(`training dataset`/`validation dataset`/`test dataset`).

**Corrected partitions.** 3,344 / 464 / 932 rows across 142 / 74 / 93 proteins.
1,185 positives, ratio exactly 1:3 in every partition, zero protein overlap,
zero label inversion.

**Curation.** 1,185 positives from AptaDB and the UTexas Aptamer Database, with
per-pair provenance retained, against 725 in the reference set. Character
filtering removed 55 rows: 24 aptamers containing `N`, 16 proteins containing
`X`, 11 aptamers containing both thymine and uracil, 2 with gap characters, 2
duplicates. Sequence length was left unfiltered, matching the reference
dataset, which despite a stated 200 nt / 1000 aa cap contains aptamers of
6–274 nt and proteins of 52–1,676 aa.

**Held-out targets.** Six proteins with clinically or experimentally
established aptamers were placed in the test partition by construction:
VEGF-A (pegaptanib), complement C5 (avacincaptad pegol), nucleolin (AS1411),
CCL2 (NOX-E36), PTK7 (sgc8c), thrombin (TBA/HD22).

---

## Reproducing

On IBEX, `module load machine_learning/2025.01`. Not `2026.02`, see defect 4.

### Stage 01

Setup runs once on the login node: installs Miniforge, creates the environment,
clones the upstream repository, pulls the Git-LFS assets, patches the config,
and refuses to train.

```bash
bash setup_ibex.sh
```

Curation, in order. Each adapter appends to a shared `positives_raw.csv` and is
idempotent per source.

```bash
python aptadb_adapter.py
python fetch_uniprot.py
python utexas_adapter.py
python clean_positives.py
```

The seed sweep and its aggregation. The shipped `run_ibex.sh` runs against
`dataset_aptamize.pickle`; the archived figures came from the same script
pointed at the Li benchmark, reproducible by calling the training script
directly once per seed.

```bash
sbatch run_ibex.sh
python aggregate.py --glob 'models/our_run_seed*/results.json' | tee variance_summary.txt

python train_clean.py --batch_size 8 --epochs 200 --lr 1e-5 --seed 0 \
    --data ./data/dataset_li.pickle --save_name our_run_seed0
```

The replication arm. Step 1 in the job script is a smoke test, enabled by
default; comment it out and uncomment step 2 for the full run.

```bash
sbatch run_replicate_ibex.sh
```

Negative regeneration takes the protein-grouped split as input and rebuilds
negatives independently within each partition, at 1:3 per protein, an
eight-use cap per aptamer, and seed 42.

```bash
python regenerate_negatives.py
python check_negative_poisoning.py <split pickle>
```

### Stage 02

```bash
pip install --user einops fair-esm
cd AptaTrans

# construct the splits
python split_by_protein.py               # protein-grouped
python make_row_split.py                 # row-level control
python resplit_li_by_protein.py          # Li et al., protein-grouped
python make_disjoint_test.py             # doubly-disjoint subset
# negatives regenerated within partitions -> dataset_split_negfix.pickle

# verify before training
python check_negative_poisoning.py data/dataset_split_negfix.pickle

# train, three seeds each
sbatch --export=ALL,SEED=1004,NAME=negfix train_negfix.slurm
sbatch --export=ALL,SEED=1004,NAME=li_grouped train_li_grouped.slurm

# evaluate released weights without retraining
python finetune.py --data data/dataset_split_disjoint.pickle \
    --save-name released_eval --eval-only --results results_released_disjoint.json

# ESM-2 baseline: embedding needs internet, so run on a login node
python embed_proteins_esm2.py
python train_esm2_baseline.py --data data/dataset_split_negfix.pickle
```

`finetune.py` subclasses AptaTrans's pipeline rather than editing it, so the
upstream repository is unmodified. Every training script verifies zero protein
overlap before starting and aborts if the check fails.

---

## What this does and does not establish

**Does.** This architecture, at this data volume, under these hyperparameters,
does not generalise to unseen protein targets. Reported performance on the
common benchmark supports re-ranking candidates for a target with known
binders, which is a real application, but not discovery against a novel target.

**Does not.** That the task is infeasible. Physics-based scoring methods are
unaffected by construction, having no training set through which leakage could
occur. Whether a larger dataset, a different interaction architecture, or a
richer aptamer representation would succeed is untested.

**Consequence for generation.** Apta-MCTS uses the binding predictor as its
scoring function, querying it at every simulation step. If the predictor is at
chance for an unseen target, the search is optimising against noise for exactly
the case a design engine addresses. We did not test the generator and do not
claim it fails; the dependency is structural, and testing it is the priority
next experiment.

---

## Caveats

- Threshold-dependent metrics are unstable here. Across three control seeds MCC
  was 0.269, 0.000 and 0.221 despite ROC-AUC of 0.708, 0.691 and 0.669. ROC-AUC
  is the only metric we treat as comparable across runs.
- Seeds vary training randomness only. Each split was generated once with a
  fixed seed and held constant, so split-to-split variance is unmeasured.
- We regenerated negatives for our own dataset but not for the Li et al. data,
  since that would modify the distributed benchmark beyond re-partitioning. Its
  0.428 figure retains a 92.4% inversion rate and is not directly comparable to
  our corrected 0.515.
- Where a target is proteolytically processed (thrombin, activated protein C,
  neuropeptide Y), the canonical UniProt sequence is the precursor and includes
  regions absent from the mature protein used experimentally.
- Batch size differs between the two stages: 8 in stage 01, which is what fits
  in 32 GB of VRAM, against the paper's 16 in stage 02, run on an A100. Each is
  held constant within its stage, so comparisons inside a stage are clean, but
  the two stages are not matched on this parameter.
- The released-weights evaluation at 1.000 and the exact replication at 0.769
  have no `results.json` under stage 01. Both figures are recorded in prose;
  those run artifacts were not retained. Every other figure in this README has
  a results file behind it.
- Epoch-1 validation ROC-AUC was 0.4835 in the stage 01 log for job 48984032. A
  high value there would indicate the contaminated `*_best_auc.pt` weights had
  been loaded in place of the clean encoders.

---

## Note on `07_weights/`

Fine-tuned checkpoints are roughly 28 MB per run, and stage 01's folder alone
is 116 MB. Both stages' `07_weights/` are excluded from this repository, since
GitHub rejects files over 100 MB. They are available on request.
`04_results/` and `05_logs/` document every run without them; the checkpoints
are needed only to re-score without retraining.

## Dataset download

[Download the released dataset](https://drive.google.com/drive/folders/1XEoDgkMzz2hCrMjf4GYKgS9txXKk2DNT?usp=sharing)
