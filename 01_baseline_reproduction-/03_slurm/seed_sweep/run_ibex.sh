#!/bin/bash
# =============================================================================
# SLURM submission script for IBEX -- AptaTrans clean baseline, SEED SWEEP.
# Regenerated for /ibex/user/dovletgo (own space, own Miniforge + conda env).
#
# WHAT THIS RUNS
#   A SLURM JOB ARRAY -- one task per seed (--array=0-2 => seeds 0,1,2), each
#   on its own A100. Task i runs the IDENTICAL baseline (batch_size 8, epochs
#   200, lr 1e-5) with --seed i and writes to its own models/aptamize_seed{i}/.
#   The only thing that changes between tasks is the seed. This turns the
#   single-run baseline (test ROC-AUC 0.739, no error bar) into a
#   variance-estimated one; aggregate.py then reports mean +/- std.
#
# HOW TO RUN  (only AFTER setup_ibex.sh has printed "SETUP OK")
#   cd /ibex/user/dovletgo/AptaTrans && sbatch run_ibex.sh
#   (bump the array to --array=0-4 for 5 seeds if A100s are free)
#
# RESUMABLE, PER SEED. Each task resumes from its own
#   models/our_run_seed{i}/resume.pt. Re-submitting continues unfinished seeds
#   and lets finished ones just re-evaluate. Nothing collides -- separate
#   save_name per seed.
# =============================================================================

#SBATCH --job-name=aptatrans
#SBATCH --array=0-2
#SBATCH --time=18:00:00
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=128G
#SBATCH --cpus-per-task=16
#SBATCH --output=logs/aptatrans_%A_%a.out
#SBATCH --error=logs/aptatrans_%A_%a.err

mkdir -p logs

# ---- IBEX ENVIRONMENT SETUP (dovletgo) -------------------------------------
cd /ibex/user/dovletgo/AptaTrans

source /ibex/user/dovletgo/miniforge3/etc/profile.d/conda.sh
conda activate aptatrans
# ----------------------------------------------------------------------------

nvidia-smi
echo "[array] job ${SLURM_ARRAY_JOB_ID} task ${SLURM_ARRAY_TASK_ID} -> seed ${SLURM_ARRAY_TASK_ID}"

# --- STEP 1: smoke test (~1 min) --------------------------------------------
# Confirms the batch size fits in VRAM and prints sec/step + projected hours.
# Re-enable if you change GPU/batch.
# python train_clean.py --smoke --batch_size 8

# --- STEP 2: the real run (one seed per array task) -------------------------
# batch_size 8 fits (peak ~20 GB; 16 OOMs a 32 GB GPU). Padded tensor dims are
# identical to baseline, so bs=8 still fits any A100. dataset_aptamize's train
# set is ~1.8x the Li baseline (4208 vs 2320 pairs) => ~13.4 h / 200 epochs per
# seed, NOT the baseline's 7.4 h; --time above is sized for that. Seed = array
# index; each seed's checkpoints/resume.pt/results.json land in
# models/aptamize_seed{index}/.
python train_clean.py --batch_size 8 --epochs 200 --lr 1e-5 --seed $SLURM_ARRAY_TASK_ID --data ./data/dataset_aptamize.pickle --save_name aptamize_seed$SLURM_ARRAY_TASK_ID
