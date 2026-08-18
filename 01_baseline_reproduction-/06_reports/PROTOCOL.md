# Evaluation Protocol (FROZEN)

> **Environment (recorded — dovletgo/IBEX, job 49284907):** `python` = 3.12.13 ·
> `torch` = 2.10.0+cu128 · `conda env` = `aptatrans` at `/ibex/user/dovletgo/miniforge3` ·
> deps: einops, pandas, scikit-learn, pyyaml, numpy, **matplotlib** — matplotlib is
> imported by `aptatrans_pipeline.py` line 6 but is NOT in requirements.txt; setup
> fails without it. `config/default.yaml` must be patched `dim: 64` → `128` or the
> checkpoints won't load. (The collaborator's original env was Python 3.12.12 /
> PyTorch 2.10.0+cu128 — i.e. this run reproduced it on a rebuilt environment.)

Every future arm of this project — old-data re-curation, new-data, full-model
changes, multi-objective scoring — **must reuse this exact harness** so results
are comparable. A change "wins" only if its mean ± std separates from the
baseline below. Do not change anything in this file's "Pinned" section to make
a number look better; if you must change it, that starts a *new* baseline and
every arm has to be re-run.

Baseline to beat (clean re-train, seed sweep): see `aggregate.py` output.
Single-run reference was test ROC-AUC **0.739**; the seed sweep replaces it with
a mean ± std.

---

## Pinned — identical across every arm

| Item | Value | Why it is fixed |
|---|---|---|
| **Dataset** | `data/dataset_li.pickle` | The Li et al. benchmark. |
| **Train/test split** | the split **baked into the pickle** (its `dataset` column) | **NEVER re-split test.** Test = **580 pairs** (145 positive / 435 negative). Re-splitting would make numbers incomparable and can leak. |
| **Validation** | carved out of **train only**, `val_frac = 0.15`, **stratified** on the label | Keeps the ~1:3 pos:neg ratio; test is never touched for selection. |
| **Split seed** | `split_seed = --seed` | Each seed gets a different train/val partition; test is unchanged. |
| **Primary metric** | `roc_auc` from `utils.get_scores` | Threshold-free. `pr_auc` is the secondary threshold-free metric. |
| **Secondary metrics** | `acc`, `mcc`, `f1` from `get_scores` | Reported, but `get_scores` tunes the decision threshold to max-F1 **on the test set**, so these three are mildly optimistic. Rank arms by `roc_auc`. |
| **batch_size** | `8` | Paper uses 16, but 16 OOMs a 32 GB GPU (peak ~20 GB at 8). This is the one deliberate deviation; keep it constant so it cancels out in every comparison. |
| **epochs** | `200` (no early stopping) | Matches the run that produced 0.739. |
| **lr** | `1e-5` | Paper/repo value. |
| **Starting weights** | the two **clean** pretrained encoders (`pretrained_encoder_rna.pt`, `pretrained_encoder_protein.pt`) | Self-supervised; never saw binding labels. **Never** start from `*_best_auc.pt` (those are contaminated: they score 1.000 vs 0.921 in the paper). |
| **Optimizer / loss / model dims** | whatever `AptaTransPipeline` sets by default (dim 128) | Unchanged from the repo. |

## The two intentional method changes (vs the AptaTrans repo)

These are **part of the frozen protocol** — every arm keeps both:

1. **Val-based checkpoint selection.** The repo's `_train_epoch` saves the
   checkpoint whenever **test** AUC improves — i.e. it selects on the test set.
   We select on the held-out **validation** split instead.
2. **Test touched only at the very end.** The test set is used **only** for the
   final report, never for selection, tuning, or early stopping.

## Test-scoring rule

- The test set is **never** used to choose a model, a hyperparameter, an epoch,
  or a threshold — only to report the final number(s).
- Test is evaluated in **one** end-of-run step, on **fixed** checkpoints:
  - `test_best` — the **best-on-validation** checkpoint. **This is the
    deliverable / headline number.**
  - `test_final` — the **final-epoch (200)** weights. Diagnostic only: it lets
    us confirm across seeds that validation (~0.92) stays far above test (~0.74)
    at the *same* epoch, so the val/test gap is a real generalization gap, not
    an artifact of picking the luckiest epoch.
- Both are scored on the same fixed 580-pair test set; neither influenced
  training. Report `test_best`; keep `test_final` for the gap check.

## Variance protocol (how we report a result)

- Run **≥ 3 seeds** (`--array=0-2`, more if GPUs are free). Each seed changes
  the train/val split **and** training randomness; the **test set is identical**
  for every seed.
- Report **mean ± std** across seeds (via `aggregate.py`), not a single run.
- With n = 3 the std is **indicative** (rough run-to-run noise floor), not a
  precise confidence interval. Treat a candidate improvement as real only if it
  clears the baseline by clearly more than this spread.

## Provenance (proven in every run's log)

- `train_clean.py` prints the **SHA-256** of the two encoder files it loads and
  asserts no `*_best_auc.pt` is read to initialise training
  (`load_best_model=False`).
- It warns if **epoch-1 validation AUC** is not near 0.5 (the honest start from
  clean encoders; our baseline logged **0.48**). A high epoch-1 AUC ⇒ suspect
  contamination.

## Reproduce

```bash
cd /ibex/user/habiam0b/mona_student/AptaTrans
sbatch run_ibex.sh          # array: seeds 0,1,2 -> models/our_run_seed{0,1,2}/
python aggregate.py         # mean +/- std across seeds  (CPU, login node OK)
```

## Do NOT

- Do **not** re-split or subset the test set.
- Do **not** modify or delete anything under `models/default/` (both the clean
  encoders and the contaminated weights live there — leave both).
- Do **not** change batch_size / epochs / lr / val_frac / the metric when
  comparing arms. Changing any of them re-bases the baseline.
