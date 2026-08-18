#!/usr/bin/env python
"""
Clean re-training of the AptaTrans API predictor.

=============================================================================
WHY THIS SCRIPT EXISTS
=============================================================================
The released AptaTrans checkpoint (models/default/*_best_auc.pt) scores
ROC-AUC 1.000 on the published test set, against 0.921 reported in the paper.

We verified the dataset is fine: the train/test split is pre-defined inside
dataset_li.pickle (via a "dataset" column, not a random split), and the two
sets overlap by only 5/578 pairs = 0.86% -- far too few to explain a perfect
score. So the released WEIGHTS were fit on the test data, not the data itself.

This script therefore:
  1. Discards the released fine-tuned weights entirely.
  2. Re-trains starting from the PRETRAINED ENCODERS ONLY, which are clean --
     they came from self-supervised masked-token / secondary-structure
     pretraining on bpRNA + PDB and never saw aptamer-protein binding labels.
  3. Fixes a second issue: the reference _train_epoch() saves the checkpoint
     whenever TEST auc improves, i.e. it selects on the test set. We carve a
     validation split out of train, select on that, and touch test exactly
     once, at the very end.

=============================================================================
THEIRS vs OURS
=============================================================================
THEIRS : AptaTransPipeline, the model, get_dataset, API_Dataset, get_scores,
         _batch_step, _save_best_model, _load_best_model, _initialize_
         optimizer_and_criterion, predict
OURS   : validation split, val-based checkpoint selection, full-state
         checkpoint/resume, quiet logging, one-shot final test evaluation

=============================================================================
USAGE
=============================================================================
  # smoke test first -- ~1 min, confirms no OOM and prints sec/step
  python train_clean.py --smoke

  # real run
  python train_clean.py --batch_size 16 --epochs 200

Resume is automatic: if the job is killed (time limit etc.), just re-submit
the identical command and it picks up from the last completed epoch.
=============================================================================
"""

import argparse
import glob
import hashlib
import json
import os
import random
import shutil
import time

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

# --- theirs, from the AptaTrans repo -----------------------------------------
from aptatrans_pipeline import AptaTransPipeline
from utils import get_dataset, API_Dataset, get_scores


def sha256_file(path, chunk=1 << 20):
    """OURS. Streaming SHA-256 of a file, for logging weight provenance."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


class CleanPipeline(AptaTransPipeline):
    """AptaTransPipeline with an honest validation split and resume support."""

    # ------------------------------------------------------------------ #
    # OURS. Their version prints every single batch with end='\r'.
    # In an interactive notebook that overwrites one line; in a SLURM log
    # file it produces ~200,000 lines of unreadable garbage. Print rarely.
    # ------------------------------------------------------------------ #
    def _print_batch_progress(self, batch_idx, loader, train_mode, values=None):
        if batch_idx % 200 == 0:
            mode = "train" if train_mode else "eval "
            print(f"    {mode} {batch_idx}/{len(loader)}  loss {values:.4f}",
                  flush=True)

    # ------------------------------------------------------------------ #
    # OURS. Theirs builds only train_loader + test_loader. We additionally
    # carve a validation set out of TRAIN so that checkpoint selection never
    # touches test. stratify= preserves the ~1:3 positive:negative ratio.
    # ------------------------------------------------------------------ #
    def set_data_for_training(self, batch_size, val_frac=0.15, split_seed=42,
                              data_path="./data/dataset_li.pickle"):
        # theirs -- reads the pickle; the train/test split is baked into the
        # pickle itself (its 'dataset' column), we do not re-split it
        ds_train, ds_test = get_dataset(
            data_path,
            self.prot_max_len, self.n_prot_vocabs, self.prot_words,
        )

        idx = np.arange(len(ds_train[0]))
        tr_idx, va_idx = train_test_split(
            idx,
            test_size=val_frac,
            random_state=split_seed,
            stratify=np.array(ds_train[2]),
        )

        def make(dset, indices, shuffle):
            return DataLoader(
                API_Dataset(np.array(dset[0])[indices],
                            np.array(dset[1])[indices],
                            np.array(dset[2])[indices]),
                batch_size=batch_size,
                shuffle=shuffle,
            )

        self.train_loader = make(ds_train, tr_idx, True)
        self.val_loader = make(ds_train, va_idx, False)   # OURS -- selection only
        self.test_loader = DataLoader(                    # theirs -- touched once
            API_Dataset(ds_test[0], ds_test[1], ds_test[2]),
            batch_size=batch_size,
            shuffle=False,
        )

        print(f"[data] source {data_path} | train {len(tr_idx)} | "
              f"val {len(va_idx)} | test {len(ds_test[0])} | "
              f"{len(self.train_loader)} steps/epoch", flush=True)

    # ------------------------------------------------------------------ #
    # OURS. Mirrors their _train_epoch exactly, with ONE change:
    # val_loader replaces test_loader for the score used to decide whether
    # to save. That single substitution is the methodological fix.
    # ------------------------------------------------------------------ #
    def _train_epoch(self, epoch):
        t0 = time.time()

        self._set_train_mode()                                    # theirs
        loss_train, _, _ = self._batch_step(self.train_loader,    # theirs
                                            train_mode=True)

        self._set_eval_mode()                                     # theirs
        with torch.no_grad():
            _, pred_val, targ_val = self._batch_step(self.val_loader,
                                                     train_mode=False)
        s = get_scores(targ_val, pred_val)                        # theirs

        print(f"[EPOCH {epoch}] train_loss {loss_train:.6f} | "
              f"VAL auc {s['roc_auc']:.4f} acc {s['acc']:.4f} "
              f"f1 {s['f1']:.4f} mcc {s['mcc']:.4f} | "
              f"{time.time() - t0:.0f}s",
              flush=True)

        # OURS. Honest-start tripwire. From the CLEAN pretrained encoders + a
        # random predictor head, epoch-1 VAL auc should sit near 0.5 (our
        # baseline logged 0.48). A high value here means the model began with
        # binding knowledge it should not have -- i.e. contaminated
        # *_best_auc.pt weights leaked in. Warn loudly; do not crash.
        if epoch == 1 and s["roc_auc"] > 0.70:
            print(f"    [WARN] epoch-1 VAL auc {s['roc_auc']:.4f} is far above "
                  f"the ~0.5 honest start -- verify the contaminated "
                  f"*_best_auc.pt weights were NOT loaded.", flush=True)

        if s["roc_auc"] > self.best_auc:
            self.best_auc = s["roc_auc"]
            self.best_epoch = epoch
            self._save_best_model()                               # theirs
            print(f"    -> new best (val auc {self.best_auc:.4f} @ ep {epoch})",
                  flush=True)

    # ------------------------------------------------------------------ #
    # OURS. Their _save_best_model() writes only the five model state dicts.
    # That is not enough to resume a killed job: no optimizer state, no epoch
    # counter. This writes everything needed to continue exactly where we
    # stopped, so a SLURM time limit costs us nothing but the current epoch.
    # ------------------------------------------------------------------ #
    def _save_resume(self, path, epoch):
        torch.save({
            "epoch": epoch,
            "best_auc": self.best_auc,
            "best_epoch": self.best_epoch,
            "encoder_aptamer": self.encoder_aptamer.state_dict(),
            "encoder_protein": self.encoder_protein.state_dict(),
            "to_im": self.to_im.state_dict(),
            "conv": self.conv.state_dict(),
            "predictor": self.predictor.state_dict(),
            "optimizer": self.optimizer.state_dict(),
        }, path)

    def _load_resume(self, path):
        ck = torch.load(path, map_location=self.device)
        self.encoder_aptamer.load_state_dict(ck["encoder_aptamer"])
        self.encoder_protein.load_state_dict(ck["encoder_protein"])
        self.to_im.load_state_dict(ck["to_im"])
        self.conv.load_state_dict(ck["conv"])
        self.predictor.load_state_dict(ck["predictor"])
        self.optimizer.load_state_dict(ck["optimizer"])
        self.best_auc = ck["best_auc"]
        self.best_epoch = ck["best_epoch"]
        return ck["epoch"]

    # ------------------------------------------------------------------ #
    # OURS. Replaces their train(). Theirs hardcodes best_auc = 0 and always
    # starts at epoch 1, so it cannot resume. Same loop otherwise.
    # ------------------------------------------------------------------ #
    def train_resumable(self, epochs, lr, ckpt_path):
        self._initialize_optimizer_and_criterion(lr)   # theirs
        self.best_auc = 0.0
        self.best_epoch = 0
        start_epoch = 1

        if os.path.exists(ckpt_path):
            last = self._load_resume(ckpt_path)
            start_epoch = last + 1
            print(f"[resume] found checkpoint at epoch {last}, "
                  f"continuing from {start_epoch} "
                  f"(best val auc so far {self.best_auc:.4f})", flush=True)

        if start_epoch > epochs:
            # The in-memory model already holds the FINAL-epoch weights: the
            # os.path.exists(ckpt_path) branch above called _load_resume(),
            # which loads resume.pt = the last completed epoch. So main() can
            # score test_final on it directly before loading the best-val ckpt.
            print("[resume] already complete, skipping to evaluation",
                  flush=True)
            return

        for epoch in range(start_epoch, epochs + 1):
            self._train_epoch(epoch)
            self._save_resume(ckpt_path, epoch)


def smoke_test(pipeline, n_steps=10):
    """
    OURS. Diagnostic only -- runs a handful of real training steps and reports
    seconds/step, then exits. Purpose: confirm the batch size fits in VRAM and
    measure speed BEFORE committing to a long job.

    NOTE ON TIMING: step 1 includes one-time CUDA/cuDNN warmup and is much
    slower than the rest. We therefore time from step 2 onward.
    """
    pipeline._initialize_optimizer_and_criterion(lr=1e-5)   # theirs
    pipeline._set_train_mode()                              # theirs

    t_start = None
    for i, (apta, prot, y) in enumerate(pipeline.train_loader):
        if i >= n_steps:
            break
        pipeline.optimizer.zero_grad()
        y_pred = pipeline.predict(apta, prot)               # theirs
        y_true = y.clone().detach().float().to(pipeline.device)
        loss = pipeline.criterion(torch.flatten(y_pred), y_true)
        loss.backward()
        pipeline.optimizer.step()

        if i == 0:
            # start the clock AFTER warmup
            t_start = time.time()
        print(f"  step {i+1}/{n_steps}  loss {loss.item():.4f}", flush=True)

    per_step = (time.time() - t_start) / (n_steps - 1)
    spe = len(pipeline.train_loader)
    print(f"\n>>> {per_step:.2f} sec/step (warmup excluded)")
    print(f">>> {spe} steps/epoch -> {per_step * spe / 60:.1f} min/epoch")
    print(f">>> 200 epochs ~= {per_step * spe * 200 / 3600:.1f} hours")
    print(f">>> peak VRAM {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
    print("\nSmoke test passed -- no OOM. Safe to launch the real run.")


def score_test(pipeline):
    """
    OURS. Score the model CURRENTLY IN MEMORY on the held-out test set.
    No checkpoint is loaded here on purpose -- the caller decides which weights
    are in memory (final-epoch vs best-on-validation) so we can score both.
    """
    pipeline._set_eval_mode()

    preds, targets = [], []
    with torch.no_grad():
        for apta, prot, y in pipeline.test_loader:
            y_pred = pipeline.predict(apta, prot)           # theirs
            preds.extend(torch.flatten(y_pred).cpu().numpy())
            targets.extend(torch.flatten(y).cpu().numpy())

    return get_scores(np.array(targets), np.array(preds))   # theirs


def main():
    ap = argparse.ArgumentParser()
    # batch_size 16 is THEIR value from the README/paper. Keep it if VRAM
    # allows -- matching their config is the point. It needs >~15 GB during
    # training (it OOMs a 15 GB T4). Drop to 8 or 4 only if necessary.
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=200)   # theirs
    ap.add_argument("--lr", type=float, default=1e-5)    # theirs
    ap.add_argument("--save_name", type=str, default="our_run")
    ap.add_argument("--data", type=str, default="./data/dataset_li.pickle",
                    help="training pickle (train/test split baked into its "
                         "'dataset' column). Default = Li baseline; pass "
                         "./data/dataset_aptamize.pickle for the new-data arm.")
    ap.add_argument("--seed", type=int, default=42,
                    help="seeds RNGs AND the train/val split; the fixed test "
                         "set is unaffected. Vary this to get an error bar.")
    ap.add_argument("--smoke", action="store_true",
                    help="run 10 steps, print timing, exit")
    args = ap.parse_args()

    # ---------------------------------------------------------------- #
    # OURS. Seed EVERYTHING from args.seed, BEFORE the pipeline is built and
    # BEFORE the data is split, so a given seed reproduces this run and
    # different seeds give an independent train/val split + training noise.
    # We deliberately do NOT set cudnn.deterministic -- it would cost speed
    # for reproducibility we don't need yet. The fixed 580-pair TEST set is
    # identical for every seed; only the internal train/val partition and the
    # training randomness change.
    #   CAVEAT: if aptatrans_pipeline.AptaTransPipeline.__init__ itself calls
    #   torch.manual_seed(<its own default>), model-init/shuffle randomness is
    #   pinned across seeds and ONLY the split varies -- still a valid error
    #   bar, just narrower. Verify once on IBEX:
    #       grep -n manual_seed aptatrans_pipeline.py
    #   If it reseeds, add `seed=args.seed` to the CleanPipeline(...) call below.
    # ---------------------------------------------------------------- #
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    print("=" * 70, flush=True)
    print("AptaTrans clean re-training", flush=True)
    print(f"config: {vars(args)}", flush=True)
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)} "
              f"({torch.cuda.get_device_properties(0).total_memory / 1e9:.0f} GB)",
              flush=True)
    else:
        print("WARNING: no GPU visible -- this will be unusably slow", flush=True)
    print("=" * 70, flush=True)

    # ---------------------------------------------------------------- #
    # OURS. Copy ONLY the pretrained encoders into our working directory.
    # We deliberately do NOT copy *_best_auc.pt -- those are the
    # contaminated weights. models/default/ is left untouched.
    # ---------------------------------------------------------------- #
    src, dst = "models/default", f"models/{args.save_name}"
    os.makedirs(dst, exist_ok=True)
    for fname in ["pretrained_encoder_rna.pt", "pretrained_encoder_protein.pt"]:
        if not os.path.exists(os.path.join(dst, fname)):
            if not os.path.exists(os.path.join(src, fname)):
                raise FileNotFoundError(
                    f"Missing {src}/{fname}. Run this script from the root of a "
                    f"full clone of https://github.com/pnumlb/AptaTrans"
                )
            shutil.copy(os.path.join(src, fname), os.path.join(dst, fname))
    print(f"[setup] pretrained encoders ready in {dst}/", flush=True)

    # ---------------------------------------------------------------- #
    # OURS (provenance). Permanent proof in every log that THIS run starts
    # from the CLEAN self-supervised encoders -- not the contaminated
    # *_best_auc.pt fine-tuned weights, and not random init.
    # ---------------------------------------------------------------- #
    print("[provenance] SHA-256 of the encoder weights this run loads:",
          flush=True)
    for fname in ["pretrained_encoder_rna.pt", "pretrained_encoder_protein.pt"]:
        p = os.path.abspath(os.path.join(dst, fname))
        print(f"    {sha256_file(p)}  {p}", flush=True)

    # Contamination guard. _load_best_model() is the ONLY path that reads
    # *_best_auc.pt; it must never initialise training (it runs once, at the
    # end, on purpose). On a FRESH run the run dir must contain no *_best_auc.pt
    # yet -- only the two encoders we just copied. (On resume our own clean
    # best-val checkpoint legitimately exists, so the check is fresh-run only.)
    load_best_model = False      # never initialise from contaminated weights
    if not os.path.exists(os.path.join(dst, "resume.pt")):
        stray = glob.glob(os.path.join(dst, "*_best_auc.pt"))
        assert not stray, (f"contamination guard: fresh run but *_best_auc.pt "
                           f"already present in {dst}: {stray}")
    n_src = len(glob.glob(os.path.join(src, "*_best_auc.pt")))
    print(f"[provenance] load_best_model={load_best_model}; the {n_src} "
          f"contaminated *_best_auc.pt in {src}/ are NOT read to start "
          f"training.", flush=True)
    assert load_best_model is False, "refusing to load contaminated weights"

    pipeline = CleanPipeline(
        load_best_pt=True,       # theirs -- loads pretrained_encoder_*.pt (CLEAN)
        load_best_model=load_best_model,  # OURS -- explicit False, guarded above
        save_name=args.save_name,
        device="cuda" if torch.cuda.is_available() else "cpu",
    )
    # Expect: "Pre-trained models loaded successfully!"
    # If you see "No pre-trained model files found" instead, STOP -- the copy
    # above failed and training would start from random encoders.

    pipeline.set_data_for_training(batch_size=args.batch_size,
                                   split_seed=args.seed,
                                   data_path=args.data)    # OURS -- per-seed split

    if args.smoke:
        smoke_test(pipeline)
        return

    ckpt = os.path.join(dst, "resume.pt")
    t0 = time.time()
    pipeline.train_resumable(args.epochs, args.lr, ckpt)
    print(f"\n[done] training took {(time.time() - t0) / 3600:.2f} h", flush=True)
    print(f"[done] best val auc {pipeline.best_auc:.4f} "
          f"@ epoch {pipeline.best_epoch}", flush=True)

    print("\n" + "=" * 70, flush=True)
    print("FINAL TEST EVALUATION (test set touched for the first time)",
          flush=True)
    print("=" * 70, flush=True)

    def _report(tag, sc):
        print(f"\n[test @ {tag}]", flush=True)
        for k in ["roc_auc", "acc", "mcc", "f1", "pr_auc"]:
            print(f"  {k:8s} {sc[k]:.4f}", flush=True)

    # (1) FINAL-epoch weights. The model in memory right now is epoch
    #     {args.epochs} -- train_resumable leaves the last-trained (or resumed)
    #     weights loaded on every path. Score test on it BEFORE overwriting
    #     memory with the best-val checkpoint. Diagnostic only: lets us confirm
    #     across seeds that VAL (~0.92) stays far above TEST (~0.74) at the SAME
    #     epoch, so the val/test gap is genuine, not a best-epoch artifact.
    scores_final = score_test(pipeline)
    _report(f"FINAL-epoch weights (epoch {args.epochs})", scores_final)

    # (2) BEST-ON-VALIDATION checkpoint -- THE deliverable. Loading it
    #     overwrites the in-memory weights, so it must run second.
    #     _load_best_model() swallows all exceptions (repo behaviour), so a
    #     wrong/missing path would SILENTLY leave the final-epoch weights in
    #     place and mislabel them as best. Assert the checkpoint exists first.
    best_files = glob.glob(os.path.join(dst, "*_best_auc.pt"))
    assert best_files, (f"best-val checkpoint missing in {dst} -- cannot "
                        f"evaluate the deliverable (did any epoch improve val?)")
    pipeline._load_best_model()    # theirs -- loads models/{save_name}/*_best_auc.pt
    scores_best = score_test(pipeline)
    _report(f"BEST-VAL checkpoint (epoch {pipeline.best_epoch})", scores_best)
    print("\n" + scores_best["cls_report"], flush=True)

    out = {
        "config": vars(args),
        "seed": args.seed,
        "best_val_auc": float(pipeline.best_auc),
        "best_epoch": int(pipeline.best_epoch),
        # test_best = deliverable (best-on-val ckpt); test_final = diagnostic
        # (final-epoch weights, the same ones VAL ~0.92 is measured on).
        "test_best": {k: float(v) for k, v in scores_best.items()
                      if k != "cls_report"},
        "test_final": {k: float(v) for k, v in scores_final.items()
                       if k != "cls_report"},
    }
    with open(os.path.join(dst, "results.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"[done] results written to {dst}/results.json", flush=True)

    # Sanity note for whoever reads the log:
    #   paper reports test ROC-AUC 0.921
    #   released (contaminated) weights give 1.000
    #   an honest re-train should land somewhere around 0.88-0.92.
    #   If this prints 1.000, something is wrong -- do not trust it.


if __name__ == "__main__":
    main()
