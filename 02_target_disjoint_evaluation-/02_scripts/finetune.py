#!/usr/bin/env python3
"""
Fine-tune AptaTrans on the re-curated, protein-grouped dataset.

Differs from the repo's training path in three ways:

1. Reads a three-way split. The repo's get_dataset() only recognises
   "training dataset" and "test dataset", so validation rows would be dropped.

2. Selects checkpoints on VALIDATION. The repo evaluates the test set every
   epoch and saves whichever checkpoint scores highest on it
   (aptatrans_pipeline.py lines 245-254). That makes the reported test score a
   maximum over epochs rather than a held-out measurement.

3. Touches the test set exactly once, after training finishes, using the
   checkpoint validation selected.

Nothing in the original repo is modified - this subclasses it.

Usage:
    python finetune.py --data data/dataset_split.pickle --save-name aptamize
"""

import argparse
import json
import os
import pickle
import shutil
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from aptatrans_pipeline import AptaTransPipeline
from utils import (API_Dataset, augment_apis, get_scores, rna2vec, str2bool,
                   tokenize_sequences)


# ---------------------------------------------------------------------------
# Three-way version of utils.get_dataset
# ---------------------------------------------------------------------------
def get_dataset_3way(filepath, prot_max_len, n_prot_vocabs, prot_words):
    """
    Same encoding as utils.get_dataset, but returns train/val/test.

    Augmentation is applied to training only - matching the original, which
    augments train and leaves test raw.

    Column order is positional: [:, 0] label, [:, 1] aptamer, [:, 2] protein.
    """
    with open(filepath, "rb") as fr:
        dataset = pickle.load(fr)

    required = {"training dataset", "validation dataset", "test dataset"}
    found = set(dataset["dataset"].unique())
    missing = required - found
    if missing:
        sys.exit(f"ERROR: split(s) missing from {filepath}: {missing}\n"
                 f"       found: {found}")

    d_train = np.array(dataset[dataset["dataset"] == "training dataset"])
    d_val   = np.array(dataset[dataset["dataset"] == "validation dataset"])
    d_test  = np.array(dataset[dataset["dataset"] == "test dataset"])

    print(f"  train {len(d_train):5d}   val {len(d_val):5d}   test {len(d_test):5d}")

    # augment training set only
    arg_apta, arg_prot, arg_y = augment_apis(d_train[:, 1], d_train[:, 2], d_train[:, 0])
    print(f"  train after augmentation: {len(arg_apta)}")

    def encode(apta, prot, y):
        return [
            rna2vec(apta),
            tokenize_sequences(prot, prot_max_len, n_prot_vocabs, prot_words),
            str2bool(y),
        ]

    ds_train = encode(arg_apta, arg_prot, arg_y)
    ds_val   = encode(d_val[:, 1],  d_val[:, 2],  d_val[:, 0])
    ds_test  = encode(d_test[:, 1], d_test[:, 2], d_test[:, 0])

    return ds_train, ds_val, ds_test


# ---------------------------------------------------------------------------
# Pipeline subclass
# ---------------------------------------------------------------------------
class AptamizePipeline(AptaTransPipeline):

    def set_data_for_training(self, datapath, batch_size):
        """Replaces the parent method. Parent hardcodes ./data/dataset_li.pickle
        and builds only two loaders."""
        print(f"loading {datapath}")
        ds_train, ds_val, ds_test = get_dataset_3way(
            datapath, self.prot_max_len, self.n_prot_vocabs, self.prot_words
        )

        self.train_loader = DataLoader(
            API_Dataset(ds_train[0], ds_train[1], ds_train[2]),
            batch_size=batch_size, shuffle=True)
        self.val_loader = DataLoader(
            API_Dataset(ds_val[0], ds_val[1], ds_val[2]),
            batch_size=batch_size, shuffle=False)
        self.test_loader = DataLoader(
            API_Dataset(ds_test[0], ds_test[1], ds_test[2]),
            batch_size=batch_size, shuffle=False)

    def _train_epoch(self, epoch):
        """Checkpoint selection on validation. The test loader is not touched."""
        self._set_train_mode()
        loss_train, _, _ = self._batch_step(self.train_loader, train_mode=True)

        self._set_eval_mode()
        with torch.no_grad():
            loss_val, pred_val, target_val = self._batch_step(
                self.val_loader, train_mode=False)
        scores = get_scores(target_val, pred_val)

        print(f"[epoch {epoch:3d}]  train loss {loss_train:.6f}  |  "
              f"val loss {loss_val:.6f}  val AUC {scores['roc_auc']:.6f}  "
              f"val ACC {scores['acc']:.6f}  val F1 {scores['f1']:.6f}")

        self.history.append({
            "epoch": epoch,
            "train_loss": float(loss_train),
            "val_loss": float(loss_val),
            "val_auc": float(scores["roc_auc"]),
            "val_acc": float(scores["acc"]),
            "val_f1": float(scores["f1"]),
            "val_mcc": float(scores["mcc"]),
        })

        if scores["roc_auc"] > self.best_auc:
            self.best_auc = scores["roc_auc"]
            self.best_epoch = epoch
            self._save_best_model()
            print(f"           new best (val AUC {self.best_auc:.6f}) - checkpoint saved")

        return scores

    def train(self, epochs, lr=1e-5, patience=None, max_hours=None):
        """Train, then evaluate test ONCE using the validation-selected checkpoint."""
        self.best_auc = 0.0
        self.best_epoch = 0
        self.history = []
        self._initialize_optimizer_and_criterion(lr)

        t0 = time.time()

        for epoch in range(1, epochs + 1):
            self._train_epoch(epoch)

            elapsed = (time.time() - t0) / 3600
            per_epoch = elapsed / epoch
            if epoch == 1:
                print(f"           {per_epoch*60:.1f} min/epoch -> "
                      f"{per_epoch*epochs:.1f} h for {epochs} epochs")

            # stop with time to spare so test evaluation still runs, rather than
            # being killed mid-epoch by SLURM with no final metrics
            if max_hours and (elapsed + per_epoch) > max_hours:
                print(f"\napproaching {max_hours}h limit at epoch {epoch} "
                      f"({elapsed:.1f}h elapsed) - stopping to run test evaluation")
                break

            if patience and (epoch - self.best_epoch) >= patience:
                print(f"\nno val improvement for {patience} epochs - stopping at {epoch}")
                break

        print(f"\ntraining done ({(time.time()-t0)/3600:.2f}h). "
              f"best val AUC {self.best_auc:.6f} at epoch {self.best_epoch}")
        return self.evaluate_test()

    def evaluate_test(self):
        """The only place the test set is scored."""
        print("\n" + "=" * 62)
        print("TEST EVALUATION - checkpoint selected on validation")
        print("=" * 62)

        if not hasattr(self, "criterion"):
            self._initialize_optimizer_and_criterion(1e-5)

        self._load_best_model()
        self._set_eval_mode()
        with torch.no_grad():
            loss, pred, target = self._batch_step(self.test_loader, train_mode=False)
        scores = get_scores(target, pred)

        print(f"loss      {loss:.6f}")
        for k in ["roc_auc", "pr_auc", "acc", "f1", "mcc", "threshold"]:
            print(f"{k:9s} {scores[k]:.6f}")
        print()
        print(scores["cls_report"])

        return {
            "test_loss": float(loss),
            "test_roc_auc": float(scores["roc_auc"]),
            "test_pr_auc": float(scores["pr_auc"]),
            "test_acc": float(scores["acc"]),
            "test_f1": float(scores["f1"]),
            "test_mcc": float(scores["mcc"]),
            "best_val_auc": float(self.best_auc),
            "best_epoch": int(self.best_epoch),
        }


# ---------------------------------------------------------------------------
def stage_pretrained_encoders(save_name, source="default"):
    """
    The pipeline loads pretrained encoders from ./models/{save_name}/.
    A fresh save_name has an empty folder, so load_best_pt silently falls back
    to random initialisation. Copy them in first.
    """
    dst = f"./models/{save_name}"
    os.makedirs(dst, exist_ok=True)

    for fname in ["pretrained_encoder_rna.pt", "pretrained_encoder_protein.pt"]:
        src_path = f"./models/{source}/{fname}"
        dst_path = f"{dst}/{fname}"
        if not os.path.exists(src_path):
            sys.exit(f"ERROR: {src_path} not found - cannot fine-tune without pretrained encoders")
        if not os.path.exists(dst_path):
            shutil.copy2(src_path, dst_path)
            print(f"  staged {fname}")
        else:
            print(f"  {fname} already present")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data",       default="data/dataset_split.pickle")
    ap.add_argument("--save-name",  default="aptamize",
                    help="writes to ./models/<name>/ - do NOT use 'default', "
                         "that would overwrite the released weights")
    ap.add_argument("--epochs",     type=int,   default=200)
    ap.add_argument("--batch-size", type=int,   default=16)
    ap.add_argument("--lr",         type=float, default=1e-5)
    ap.add_argument("--seed",       type=int,   default=1004)
    ap.add_argument("--patience",   type=int,   default=None,
                    help="stop if val AUC hasn't improved for N epochs")
    ap.add_argument("--max-hours",  type=float, default=None,
                    help="stop cleanly before this many hours so test eval still runs")
    ap.add_argument("--eval-only",  action="store_true",
                    help="skip training, score the test set from the saved checkpoint")
    ap.add_argument("--results",    default=None,
                    help="write metrics to this JSON file")
    args = ap.parse_args()

    if args.save_name == "default":
        sys.exit("ERROR: --save-name 'default' would overwrite the released weights")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")
    if device == "cpu":
        print("WARNING: no GPU detected, this will be very slow")

    print("\nstaging pretrained encoders:")
    stage_pretrained_encoders(args.save_name)

    print("\nbuilding pipeline")
    pipeline = AptamizePipeline(
        dim=128,
        mult_ff=2,
        n_layers=6,
        n_heads=8,
        dropout=0.1,
        save_name=args.save_name,
        load_best_pt=True,      # start from the released pretrained encoders
        load_best_model=False,  # but NOT from the fine-tuned weights
        device=device,
        seed=args.seed,
    )

    print("\nloading data")
    pipeline.set_data_for_training(args.data, batch_size=args.batch_size)

    if args.eval_only:
        print("\neval-only: scoring test set from the saved checkpoint")
        pipeline.best_auc, pipeline.best_epoch, pipeline.history = 0.0, 0, []
        results = pipeline.evaluate_test()
    else:
        print(f"\ntraining for up to {args.epochs} epochs, lr={args.lr}")
        results = pipeline.train(args.epochs, lr=args.lr,
                                 patience=args.patience, max_hours=args.max_hours)

    out = args.results or f"./models/{args.save_name}/results.json"
    with open(out, "w") as f:
        json.dump({"args": vars(args),
                   "results": results,
                   "history": pipeline.history}, f, indent=2)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
