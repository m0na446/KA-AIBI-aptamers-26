#!/usr/bin/env python
"""
=============================================================================
EXACT REPLICATION of the AptaTrans paper's training setup, with fresh weights.
=============================================================================

PURPOSE
-------
Our honest run (validation split + selection-on-validation) gave test
ROC-AUC 0.739. The paper reports 0.921. This script reproduces THEIR setup as
closely as possible, changing only one thing: the weights start fresh instead
of being the contaminated ones they uploaded.

If this lands near 0.92 -> the gap is fully explained by their methodology
   (selection-on-test + training on the full set).
If this lands near 0.74 -> their methodology does NOT explain the gap, and
   something else is going on that is worth finding.
If it lands in between (~0.80-0.86) -> both effects are real and stacking,
   with some residual left unexplained.

WHAT IS KEPT IDENTICAL TO THEIRS
--------------------------------
  * full training set, 4640 augmented pairs -- NO validation set carved out
  * checkpoint selection by best TEST auc, exactly as their _train_epoch does
  * same hyperparameters: lr 1e-5, 200 epochs, AdamW, BCELoss
  * same data file, same pre-defined train/test split from the pickle
  * same model architecture and same pretrained encoders

WHAT IS DIFFERENT (deliberately, and only this)
-----------------------------------------------
  * to_im / conv / predictor start FRESHLY INITIALISED rather than loading
    their uploaded *_best_auc.pt files. Those uploaded weights score 1.000 on
    test, i.e. they behave as though they were fit on the test data, so they
    cannot be used to reproduce anything.

WHAT IS ADDED (infrastructure only, does not affect the result)
---------------------------------------------------------------
  * resume-after-kill support (their train() always restarts from epoch 1)
  * quiet logging (their per-batch printing floods a SLURM log file)
  * per-epoch trajectory saved to JSON for plotting

CODE PROVENANCE
---------------
THEIRS : AptaTransPipeline, the model, get_dataset, API_Dataset, get_scores,
         set_data_for_training, _batch_step, _save_best_model, predict,
         _initialize_optimizer_and_criterion
OURS   : resume checkpointing, logging, trajectory recording, results.json

USAGE (nothing needs editing)
-----------------------------
  python train_replicate.py --smoke              # ~1 min, checks VRAM + speed
  python train_replicate.py --batch_size 8       # the real run
Re-run the identical command to resume after a time-limit kill.
=============================================================================
"""

import argparse   # parses the --batch_size / --epochs flags from the command line
import json       # writes the final results file
import os         # file existence checks, path joining, makedirs
import shutil     # copies the pretrained encoder files
import time       # measures per-epoch and total runtime

import numpy as np   # arrays for the score computations
import torch         # the deep learning framework everything runs on

# ---- imports from THEIR repo (must be run from the AptaTrans root) ----------
from aptatrans_pipeline import AptaTransPipeline   # their pipeline class
from utils import get_scores                       # their metric calculator


class ReplicatePipeline(AptaTransPipeline):
    """
    Subclass of THEIR pipeline.

    Deliberately does NOT override set_data_for_training() -- theirs already
    builds the full training set with no validation split, which is exactly
    the setup we are replicating.

    Deliberately does NOT change the selection rule -- our _train_epoch below
    still selects on TEST, matching theirs. We only add logging and history.
    """

    # ------------------------------------------------------------------ #
    # OURS. Their version prints a line for EVERY batch using end='\r'.
    # In a notebook that overwrites one line and looks fine. In a SLURM log
    # file it produces hundreds of thousands of lines. We print every 200th.
    # ------------------------------------------------------------------ #
    def _print_batch_progress(self, batch_idx, loader, train_mode, values=None):
        if batch_idx % 200 == 0:                       # only every 200th batch
            mode = "train" if train_mode else "eval "  # label which phase
            print(f"    {mode} {batch_idx}/{len(loader)}  loss {values:.4f}",
                  flush=True)                          # flush = write immediately

    # ------------------------------------------------------------------ #
    # OURS, but FUNCTIONALLY IDENTICAL to their _train_epoch.
    #
    # Their version: trains one epoch, scores on test_loader, saves the model
    # if that test score beat the previous best. We keep that exact behaviour
    # (this is the whole point -- we are replicating selection-on-test).
    #
    # The ONLY additions are: timing, richer print output, and appending the
    # epoch's scores to self.history for later plotting. None of these change
    # what the model learns or which checkpoint gets saved.
    # ------------------------------------------------------------------ #
    def _train_epoch(self, epoch):
        t_epoch = time.time()                       # start the epoch timer

        # ---- training pass: this is where the weights actually change ----
        self._set_train_mode()                      # theirs: enables dropout etc.
        loss_train, _, _ = self._batch_step(        # theirs: one full pass over
            self.train_loader, train_mode=True      #   the training data, with
        )                                           #   gradients and updates

        # ---- evaluation pass on TEST (their selection set) ----
        self._set_eval_mode()                       # theirs: disables dropout
        with torch.no_grad():                       # no gradients -> faster, less memory
            loss_test, pred_test, target_test = self._batch_step(
                self.test_loader, train_mode=False  # theirs: forward pass only
            )
        scores = get_scores(target_test, pred_test) # theirs: computes auc/acc/f1/mcc

        # ---- OURS: one readable summary line per epoch ----
        print(f"[EPOCH {epoch}] train_loss {loss_train:.6f} "
              f"test_loss {loss_test:.6f} | "
              f"TEST auc {scores['roc_auc']:.4f} acc {scores['acc']:.4f} "
              f"f1 {scores['f1']:.4f} mcc {scores['mcc']:.4f} | "
              f"{time.time() - t_epoch:.0f}s", flush=True)

        # ---- selection on TEST -- THEIR rule, kept deliberately ----
        if scores["roc_auc"] > self.best_auc:       # did this epoch beat the best?
            self.best_auc = scores["roc_auc"]       # remember the new best score
            self.best_epoch = epoch                 # and which epoch produced it
            self._save_best_model()                 # theirs: writes 5 .pt files
            print(f"    -> new best TEST auc {self.best_auc:.4f} @ epoch {epoch}",
                  flush=True)

        # ---- OURS: record the full trajectory so we can plot it later ----
        self.history.append({
            "epoch": epoch,
            "train_loss": float(loss_train),
            "test_loss": float(loss_test),
            "test_auc": float(scores["roc_auc"]),
            "test_acc": float(scores["acc"]),
            "test_f1": float(scores["f1"]),
            "test_mcc": float(scores["mcc"]),
        })

    # ------------------------------------------------------------------ #
    # OURS. Their _save_best_model() writes only the 5 model weight files.
    # That is not enough to resume a killed job: it has no optimizer state
    # (Adam keeps running averages that matter) and no epoch counter.
    # This writes everything needed to continue exactly where we stopped.
    # ------------------------------------------------------------------ #
    def _save_resume(self, path, epoch):
        torch.save({
            "epoch": epoch,                                    # where to restart
            "best_auc": self.best_auc,                         # best score so far
            "best_epoch": self.best_epoch,                     # which epoch it was
            "history": self.history,                           # full trajectory
            "encoder_aptamer": self.encoder_aptamer.state_dict(),  # 5 model parts
            "encoder_protein": self.encoder_protein.state_dict(),
            "to_im": self.to_im.state_dict(),
            "conv": self.conv.state_dict(),
            "predictor": self.predictor.state_dict(),
            "optimizer": self.optimizer.state_dict(),          # Adam's internal state
        }, path)

    def _load_resume(self, path):
        # map_location ensures it loads correctly regardless of which GPU saved it
        ck = torch.load(path, map_location=self.device)
        self.encoder_aptamer.load_state_dict(ck["encoder_aptamer"])
        self.encoder_protein.load_state_dict(ck["encoder_protein"])
        self.to_im.load_state_dict(ck["to_im"])
        self.conv.load_state_dict(ck["conv"])
        self.predictor.load_state_dict(ck["predictor"])
        self.optimizer.load_state_dict(ck["optimizer"])
        self.best_auc = ck["best_auc"]
        self.best_epoch = ck["best_epoch"]
        self.history = ck["history"]
        return ck["epoch"]                                     # last completed epoch

    # ------------------------------------------------------------------ #
    # OURS. Replaces their train(). Their version hardcodes best_auc = 0 and
    # always starts at epoch 1, so a killed job loses everything. The training
    # loop itself is otherwise identical.
    # ------------------------------------------------------------------ #
    def train_resumable(self, epochs, lr, ckpt_path, max_hours):
        self._initialize_optimizer_and_criterion(lr)   # theirs: AdamW + BCELoss
        self.best_auc = 0.0        # best test auc seen so far
        self.best_epoch = 0        # epoch that produced it
        self.history = []          # per-epoch record
        start_epoch = 1            # default: start from the beginning

        # if a resume file exists, pick up where we left off
        if os.path.exists(ckpt_path):
            last = self._load_resume(ckpt_path)
            start_epoch = last + 1
            print(f"[resume] checkpoint found at epoch {last}, continuing from "
                  f"{start_epoch} (best test auc so far {self.best_auc:.4f})",
                  flush=True)

        if start_epoch > epochs:                       # already finished
            print("[resume] run already complete", flush=True)
            return "complete"

        t_start = time.time()
        for epoch in range(start_epoch, epochs + 1):
            self._train_epoch(epoch)                   # one full epoch
            self._save_resume(ckpt_path, epoch)        # save state after each

            # stop cleanly before SLURM's wall clock kills us mid-write,
            # otherwise the resume file could be left corrupted
            if (time.time() - t_start) / 3600 > max_hours:
                print(f"\n[time limit] {max_hours}h reached, stopping cleanly "
                      f"at epoch {epoch}. Re-submit the same command to "
                      f"continue.", flush=True)
                return "time_limited"

        return "complete"


def main():
    # ---------------- command line arguments ----------------
    ap = argparse.ArgumentParser()
    # 8 worked on the A100 that ran our honest job. Their README says 16, but
    # that needs ~25-30 GB during training. The smoke test will catch an OOM.
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=200)      # theirs
    ap.add_argument("--lr", type=float, default=1e-5)       # theirs
    ap.add_argument("--save_name", type=str, default="replicate_run")
    # stop gracefully a bit before a 24h SLURM limit
    ap.add_argument("--max_hours", type=float, default=23.0)
    ap.add_argument("--smoke", action="store_true",
                    help="run 10 steps, print speed and VRAM, then exit")
    args = ap.parse_args()

    print("=" * 70, flush=True)
    print("AptaTrans REPLICATION -- their setup exactly, fresh weights",
          flush=True)
    print("  * full training set, NO validation split", flush=True)
    print("  * checkpoint selection on TEST (their rule, kept deliberately)",
          flush=True)
    print(f"config: {vars(args)}", flush=True)
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        print(f"GPU: {p.name} ({p.total_memory / 1e9:.0f} GB)", flush=True)
    else:
        print("WARNING: no GPU found -- this will be unusably slow", flush=True)
    print("=" * 70, flush=True)

    # ---------------- copy the CLEAN pretrained encoders ----------------
    # We copy ONLY pretrained_encoder_*.pt. We deliberately do NOT copy the
    # *_best_auc.pt files -- those are the ones that score 1.000 on test.
    # The pretrained encoders are safe: they came from self-supervised
    # masked-token / secondary-structure pretraining on bpRNA and PDB, which
    # never involved any aptamer-protein binding labels.
    src = "models/default"                      # where the repo ships them
    dst = f"models/{args.save_name}"            # our own working directory
    os.makedirs(dst, exist_ok=True)             # create it if missing
    for fname in ["pretrained_encoder_rna.pt", "pretrained_encoder_protein.pt"]:
        if not os.path.exists(os.path.join(dst, fname)):     # skip if already there
            if not os.path.exists(os.path.join(src, fname)):
                raise FileNotFoundError(
                    f"Missing {src}/{fname}. This script must be run from the "
                    f"root of a full clone of https://github.com/pnumlb/AptaTrans"
                )
            shutil.copy(os.path.join(src, fname), os.path.join(dst, fname))
    print(f"[setup] pretrained encoders ready in {dst}/", flush=True)

    # ---------------- build the pipeline ----------------
    pipeline = ReplicatePipeline(
        load_best_pt=True,       # theirs: DO load pretrained_encoder_*.pt (clean)
        load_best_model=False,   # theirs: do NOT load *_best_auc.pt (contaminated)
                                 #   -> to_im, conv, predictor start fresh
        save_name=args.save_name,
        device="cuda" if torch.cuda.is_available() else "cpu",
    )
    # Expect the line "Pre-trained models loaded successfully!" here.
    # If it instead says "No pre-trained model files found", STOP -- the copy
    # above failed and the encoders would start random, invalidating the run.

    # THEIRS, unmodified. Builds train_loader (full 4640 augmented pairs) and
    # test_loader (580 pairs). Note there is NO validation loader -- that is
    # exactly the setup we are replicating.
    pipeline.set_data_for_training(batch_size=args.batch_size)
    print(f"[data] {len(pipeline.train_loader)} train batches, "
          f"{len(pipeline.test_loader)} test batches, no validation set",
          flush=True)

    # ---------------- smoke test path ----------------
    if args.smoke:
        # Runs a handful of real training steps to confirm the batch size fits
        # in VRAM and to measure speed, then exits without training properly.
        pipeline._initialize_optimizer_and_criterion(lr=args.lr)   # theirs
        pipeline._set_train_mode()                                 # theirs
        t0 = None
        for i, (apta, prot, y) in enumerate(pipeline.train_loader):
            if i >= 10:                       # only 10 steps
                break
            pipeline.optimizer.zero_grad()    # clear gradients from last step
            y_pred = pipeline.predict(apta, prot)                  # theirs: forward
            y_true = y.clone().detach().float().to(pipeline.device)
            loss = pipeline.criterion(torch.flatten(y_pred), y_true)
            loss.backward()                   # compute gradients
            pipeline.optimizer.step()         # update the weights
            if i == 0:
                # start the clock AFTER step 1: the first step includes one-time
                # CUDA/cuDNN warmup and is several times slower than the rest,
                # so including it would badly distort the average
                t0 = time.time()
            print(f"  step {i+1}/10  loss {loss.item():.4f}", flush=True)

        per_step = (time.time() - t0) / 9     # 9 intervals across steps 2-10
        spe = len(pipeline.train_loader)      # steps per epoch
        print(f"\n>>> {per_step:.2f} sec/step (warmup excluded)")
        print(f">>> {spe} steps/epoch -> {per_step * spe / 60:.1f} min/epoch")
        print(f">>> 200 epochs ~= {per_step * spe * 200 / 3600:.1f} hours")
        print(f">>> peak VRAM {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
        print("\nSMOKE TEST PASSED -- this batch size fits.", flush=True)
        return

    # ---------------- the real run ----------------
    ckpt = os.path.join(dst, "resume.pt")
    t0 = time.time()
    status = pipeline.train_resumable(args.epochs, args.lr, ckpt, args.max_hours)

    print("\n" + "=" * 70, flush=True)
    print("REPLICATION RESULT", flush=True)
    print("=" * 70, flush=True)
    print(f"status              : {status}", flush=True)
    print(f"runtime             : {(time.time() - t0) / 3600:.2f} h", flush=True)
    print(f"best TEST ROC-AUC   : {pipeline.best_auc:.4f} "
          f"(epoch {pipeline.best_epoch})", flush=True)

    # pull the full metric set from the epoch that won
    best_row = next((h for h in pipeline.history
                     if h["epoch"] == pipeline.best_epoch), None)
    if best_row:
        print(f"  accuracy          : {best_row['test_acc']:.4f}", flush=True)
        print(f"  f1                : {best_row['test_f1']:.4f}", flush=True)
        print(f"  mcc               : {best_row['test_mcc']:.4f}", flush=True)

    print("\n--- comparison ---", flush=True)
    print(f"  paper reports              : 0.921", flush=True)
    print(f"  their uploaded weights     : 1.000  (contaminated)", flush=True)
    print(f"  our honest run (val-select): 0.739", flush=True)
    print(f"  THIS replication           : {pipeline.best_auc:.4f}", flush=True)
    print("\nInterpretation:", flush=True)
    print("  ~0.92 -> their methodology fully explains the gap", flush=True)
    print("  ~0.74 -> methodology does NOT explain it, look elsewhere", flush=True)
    print("  in between -> both effects real, plus an unexplained residual",
          flush=True)

    # ---------------- write results to disk ----------------
    out = {
        "setup": "exact replication: full train set, no validation, "
                 "selection on test, fresh weights from pretrained encoders",
        "config": vars(args),
        "status": status,
        "best_test_roc_auc": float(pipeline.best_auc),
        "best_epoch": int(pipeline.best_epoch),
        "best_epoch_metrics": best_row,
        "reference": {
            "paper_reported": 0.921,
            "uploaded_weights_contaminated": 1.000,
            "our_honest_val_selected": 0.739,
        },
        "history": pipeline.history,     # full per-epoch trajectory for plotting
    }
    with open(os.path.join(dst, "results_replicate.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n[done] wrote {dst}/results_replicate.json", flush=True)


if __name__ == "__main__":
    main()
