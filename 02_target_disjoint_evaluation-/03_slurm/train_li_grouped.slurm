#!/bin/bash
#SBATCH --job-name=li_grouped
#SBATCH --account=pi-boffid
#SBATCH --output=logs/li_grouped_%j.out
#SBATCH --error=logs/li_grouped_%j.err
#SBATCH --time=1-00:00:00
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#
# Li et al. data, unmodified, but split by protein instead of randomly.
# Compare against the 0.753 +/- 0.022 baseline measured on the same data
# under its shipped random split. Dataset held constant, split varied.
#
# Submit three times with different SEED / NAME to get n=3:
#   sbatch --export=ALL,SEED=1004,NAME=li_grouped       train_li_grouped.slurm
#   sbatch --export=ALL,SEED=2024,NAME=li_grouped_s2024 train_li_grouped.slurm
#   sbatch --export=ALL,SEED=3407,NAME=li_grouped_s3407 train_li_grouped.slurm

set -euo pipefail

SEED=${SEED:-1004}
NAME=${NAME:-li_grouped}

cd $WORK/AptaTrans
mkdir -p logs

echo "job $SLURM_JOB_ID on $SLURMD_NODENAME, seed $SEED, name $NAME"
echo "started $(date)"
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

with open("data/dataset_li_grouped.pickle", "rb") as f:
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
python finetune.py \
    --data       data/dataset_li_grouped.pickle \
    --save-name  $NAME \
    --epochs     200 \
    --batch-size 16 \
    --lr         1e-5 \
    --seed       $SEED \
    --patience   30 \
    --max-hours  23

echo "=============================================="
echo "finished $(date)"
