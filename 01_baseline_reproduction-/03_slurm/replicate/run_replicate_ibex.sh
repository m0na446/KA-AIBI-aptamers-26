#!/bin/bash
# =============================================================================
# IBEX submission -- AptaTrans exact replication (fresh weights, their setup)
#
# SETUP
#   1. git clone https://github.com/pnumlb/AptaTrans.git
#   2. cd AptaTrans
#   3. put train_replicate.py and this file in that directory
#   4. edit the two marked lines below for your environment
#   5. sbatch run_replicate_ibex.sh
#
# The job is RESUMABLE: if it hits the time limit, just sbatch it again and
# it continues from the last completed epoch automatically.
# =============================================================================

#SBATCH --job-name=apta_rep          # name shown in squeue
#SBATCH --gres=gpu:1                 # request 1 GPU
#SBATCH --cpus-per-task=4            # CPU cores for data loading
#SBATCH --mem=48G                    # system RAM (not GPU memory)
#SBATCH --time=24:00:00              # wall clock limit
#SBATCH --output=logs/apta_rep_%j.out   # stdout, %j = job id
#SBATCH --error=logs/apta_rep_%j.err    # stderr

mkdir -p logs                        # SLURM will not create this itself

# ---- ADJUST THESE TWO LINES FOR YOUR IBEX ENVIRONMENT ----------------------
# Run `module avail conda` on IBEX to find the right module name.
# module load anaconda3
# conda activate <your_env_name>
# ----------------------------------------------------------------------------

nvidia-smi                           # log which GPU we actually got

# STEP 1 -- smoke test, about 1 minute. Confirms the batch size fits in VRAM
# and prints the projected runtime. Comment this line out once it passes.
python train_replicate.py --smoke --batch_size 8

# STEP 2 -- the real run. Uncomment after the smoke test passes.
# If the smoke test reported an out-of-memory error, lower to --batch_size 4.
# python train_replicate.py --batch_size 8
