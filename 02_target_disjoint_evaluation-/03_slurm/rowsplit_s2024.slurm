#!/bin/bash
#SBATCH --job-name=rowsplit
#SBATCH --account=pi-boffid
#SBATCH --output=logs/rowsplit_%j.out
#SBATCH --error=logs/rowsplit_%j.err
#SBATCH --time=1-00:00:00
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#
# CONTROL RUN. Identical to train.slurm in every respect except the input
# file, which uses a row-level random split instead of a protein-grouped one.
# Writes to models/rowsplit, so it cannot interfere with the grouped run.

set -euo pipefail

cd $WORK/AptaTrans
mkdir -p logs

echo "job $SLURM_JOB_ID on $SLURMD_NODENAME, started $(date)"
echo "CONTROL: row-level random split"
echo "=============================================="

module purge
module load machine_learning/2025.01

nvidia-smi

python - <<'PY'
import torch, pickle
print("torch", torch.__version__, "| cuda", torch.version.cuda)
assert torch.cuda.is_available(), "no GPU visible"
print("device:", torch.cuda.get_device_name(0))

q = torch.randn(16, 8, 275, 16, device="cuda")
k = torch.randn(16, 8, 275, 16, device="cuda")
torch.einsum("b h i d, b h j d -> b h i j", q, k)
torch.cuda.synchronize()
print("batched einsum: OK")

with open("data/dataset_rowsplit.pickle", "rb") as f:
    d = pickle.load(f)
print(d["dataset"].value_counts())
tr = set(d[d["dataset"]=="training dataset"]["protein"])
te = set(d[d["dataset"]=="test dataset"]["protein"])
# overlap is INTENDED here - this is the control condition
print(f"protein overlap train/test: {len(tr & te)} (expected non-zero)")
assert len(tr & te) > 0, "no overlap - wrong file?"
PY

echo "=============================================="
# every hyperparameter identical to the grouped run
python finetune.py \
    --data       data/dataset_rowsplit.pickle \
    --save-name  rowsplit_s2024 \
    --epochs     200 \
    --batch-size 16 \
    --lr         1e-5 \
    --seed       1004 \
    --patience   30 \
    --max-hours  23

echo "=============================================="
echo "finished $(date)"
