# AptaTrans clean re-training — run `our_run`

Re-training of AptaTrans (https://github.com/pnumlb/AptaTrans) from the
`train_clean.py` script, run on the KAUST IBEX cluster.

## Run details

| | |
|---|---|
| SLURM job ID | 48984032 |
| State | COMPLETED |
| Started | 2026-07-16 19:28:04 |
| Wall time | 7h 23m 55s |
| GPU | 1x A100 |
| AptaTrans commit | 59a8a8f |
| Python / PyTorch | 3.12.12 / 2.10.0+cu128 |

## Config

- `batch_size` 8  — note: the paper's value is 16, but 16 OOMs on a 32 GB GPU
  (peak VRAM at batch 8 is ~20 GB). This is the one deliberate deviation.
- `epochs` 200 (all completed, no early stopping)
- `lr` 1e-05

## Results

Best model selected by validation ROC-AUC: **epoch 166**, val ROC-AUC **0.9510**.

Held-out test set (580 samples: 435 negative / 145 positive):

| Metric | Value |
|---|---|
| ROC-AUC | 0.7386 |
| Accuracy | 0.7379 |
| MCC | 0.3652 |
| F1 | 0.5394 |
| PR-AUC | 0.5037 |
| threshold | 0.501 |

Per-class test report:

```
              precision    recall  f1-score   support
           0       0.86      0.78      0.82       435
           1       0.48      0.61      0.54       145
    accuracy                           0.74       580
   macro avg       0.67      0.70      0.68       580
weighted avg       0.76      0.74      0.75       580
```

## Open question worth a look

There is a large gap between validation ROC-AUC (0.951) and test ROC-AUC (0.739).
Possible causes not yet investigated: train/val overlap, a val-vs-test distribution
difference, or overfitting to the validation set via best-epoch selection over 200
epochs. Flagging rather than concluding — it has not been diagnosed.

## Contents

```
README.md                        this file
results.json                     metrics + config, as emitted by train_clean.py
train_clean.py                   the training script that was run
run_ibex.sh                      the SLURM submission script
logs/aptatrans_48984032.out      full training log (per-epoch)
logs/aptatrans_48984032.err      stderr (only benign sklearn warnings)
models/                          best-model checkpoints (selected at epoch 166)
  conv_best_auc.pt
  encoder_apta_best_auc.pt
  encoder_prot_best_auc.pt
  predictor_best_auc.pt
  to_im_best_auc.pt
```

Not included: `resume.pt` (70 MB, only useful for resuming training in place) and
the two `pretrained_encoder_*.pt` files (regenerated automatically from the repo).
Ask if either is wanted.
