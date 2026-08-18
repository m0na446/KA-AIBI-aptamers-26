#!/bin/bash
#SBATCH --job-name=aptamize
#SBATCH --account=pi-boffid
#SBATCH --output=logs/train_%j.out
#SBATCH --error=logs/train_%j.err
#
# No --partition line: gpu4/gpu24/gpu72 are routing partitions SLURM assigns
# from the walltime request. Asking for them directly is denied.
# 1 day routes to the gpu24 pool. Longer requests wait longer in the queue,
# so don't raise this further without a reason.
#SBATCH --time=08:00:00
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G

set -euo pipefail

cd $WORK/AptaTrans
mkdir -p logs

echo "job $SLURM_JOB_ID on $SLURMD_NODENAME, started $(date)"
echo "=============================================="

module purge
# 2025.01, NOT 2026.02. The 2026.02 cuBLAS build fails on batched matmul
# (CUBLAS_STATUS_INVALID_VALUE) on both V100 and A100, even for plain
# synthetic tensors. Verified working on 2025.01.
module load machine_learning/2025.01

nvidia-smi

python - <<'PY'
import torch, pickle
print("torch", torch.__version__, "| cuda", torch.version.cuda)
assert torch.cuda.is_available(), "no GPU visible"
print("device:", torch.cuda.get_device_name(0))

# the op that fails under 2026.02 - fail in seconds, not mid-training
q = torch.randn(16, 8, 275, 16, device="cuda")
k = torch.randn(16, 8, 275, 16, device="cuda")
torch.einsum("b h i d, b h j d -> b h i j", q, k)
torch.cuda.synchronize()
print("batched einsum: OK")

with open("data/dataset_split_negfix.pickle", "rb") as f:
    d = pickle.load(f)
print(d["dataset"].value_counts())
tr = set(d[d["dataset"]=="training dataset"]["protein"])
va = set(d[d["dataset"]=="validation dataset"]["protein"])
te = set(d[d["dataset"]=="test dataset"]["protein"])
leak = len(tr & te) + len(tr & va) + len(va & te)
print("protein leakage:", leak)
assert leak == 0, "LEAKAGE - aborting"
PY

echo "=============================================="
# --max-hours stops cleanly before the 24h wall and still runs test evaluation,
# rather than being killed mid-epoch with no final metrics.
python finetune.py \
    --data       data/dataset_split_negfix.pickle \
    --save-name  ${NAME:-negfix} \
    --epochs     200 \
    --batch-size 16 \
    --lr         1e-5 \
    --seed       ${SEED:-1004} \
    --patience   30 \
    --max-hours  7

echo "=============================================="
echo "finished $(date)"
