#!/bin/bash
# =============================================================================
# SLURM submission script for IBEX -- AptaTrans clean re-training.
#
# HOW TO RUN
#   1. git clone https://github.com/pnumlb/AptaTrans.git
#   2. cd AptaTrans
#   3. copy train_clean.py and this script into this directory
#   4. sbatch "run ibex.sh"        <- submits the real run
#
# The job is RESUMABLE. If it hits the time limit, just `sbatch "run ibex.sh"`
# again and it continues from the last completed epoch automatically.
# =============================================================================

#SBATCH --job-name=aptatrans
#SBATCH --time=72:00:00
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=128G
#SBATCH --cpus-per-task=16
#SBATCH --output=logs/aptatrans_%j.out
#SBATCH --error=logs/aptatrans_%j.err

mkdir -p logs

# ---- IBEX ENVIRONMENT SETUP ------------------------------------------------
cd /ibex/user/habiam0b/mona_student/AptaTrans

source /ibex/user/habiam0b/miniconda3/etc/profile.d/conda.sh
conda activate latestPython
# ----------------------------------------------------------------------------

nvidia-smi

# --- STEP 1: smoke test (~1 min) --------------------------------------------
# Confirms the batch size fits in VRAM and prints sec/step + projected hours.
# Already passed at batch_size 8 (~20 GB peak). Re-enable if you change GPU/batch.
# python train_clean.py --smoke --batch_size 8

# --- STEP 2: the real run ---------------------------------------------------
# batch_size 8 fits a 32 GB GPU (16 OOMs). ~5 min/epoch -> ~17 h for 200 epochs.
python train_clean.py --batch_size 8 --epochs 200
