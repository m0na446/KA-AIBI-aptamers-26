# DEPLOY — AptaTrans 3-seed variance run on IBEX (your own space)

Everything lives under `/ibex/user/dovletgo` (big quota); the small home dir
stays empty. You run **one** setup on the login node, then **one** `sbatch`.

**Files in this bundle**
| file | role |
|---|---|
| `setup_ibex.sh` | run ONCE on the login node — installs Miniforge+env+deps, clones the repo, verifies assets, patches config, drops in the scripts |
| `run_ibex.sh` | the SLURM array job (3 seeds); submitted with `sbatch` |
| `train_clean.py`, `aggregate.py`, `PROTOCOL.md` | reused unchanged from the earlier bundle |

---

## (i) From your Mac — stage the bundle on IBEX
```bash
cd "/Users/abeer/KAUST BI Specialization/Stage 4🌟/active"
ssh dovletgo@glogin.ibex.kaust.edu.sa 'mkdir -p /ibex/user/dovletgo/aptatrans_bundle'
scp train_clean.py run_ibex.sh aggregate.py PROTOCOL.md setup_ibex.sh \
    dovletgo@glogin.ibex.kaust.edu.sa:/ibex/user/dovletgo/aptatrans_bundle/
```

## (ii) On IBEX — one-shot setup (LOGIN node, CPU only)
```bash
ssh dovletgo@glogin.ibex.kaust.edu.sa
bash /ibex/user/dovletgo/aptatrans_bundle/setup_ibex.sh
```
Wait for **`SETUP OK`**. The script is idempotent — if it stops, fix the one
thing it names and just run it again.

**If it stops at phase f (asset check)** that's the Git-LFS issue — the
pretrained encoders / dataset arrived as tiny pointer files:
```bash
cd /ibex/user/dovletgo/AptaTrans && git lfs install && git lfs pull
bash /ibex/user/dovletgo/aptatrans_bundle/setup_ibex.sh    # re-run
```
If `git lfs pull` still doesn't produce real (MB-sized) files, fetch the three
assets from the AptaTrans repo's releases/authors, drop them in place, re-run.

## (iii) Submit the 3-seed array (login node)
```bash
cd /ibex/user/dovletgo/AptaTrans && sbatch run_ibex.sh
```

## (iv) Watch it start
```bash
squeue --me                              # tasks appear as <JOBID>_0, _1, _2
tail -f logs/aptatrans_<JOBID>_0.out
```
Confirm the clean start: **epoch-1 VAL auc ≈ 0.48 with no `[WARN]`**. The log
also prints two SHA-256 lines proving it loaded the clean encoders (not the
contaminated `*_best_auc.pt`).

## (v) Aggregate when all 3 seeds finish
~7.4 h per seed; **~7.4 h total if the three A100s run at once**, longer if they
queue one-at-a-time.
```bash
cd /ibex/user/dovletgo/AptaTrans
source /ibex/user/dovletgo/miniforge3/etc/profile.d/conda.sh   # if 'conda' isn't found
conda activate aptatrans
python aggregate.py | tee variance_summary.txt
```

## (vi) Pull results back to your Mac
```bash
# from your Mac:
cd "/Users/abeer/KAUST BI Specialization/Stage 4🌟/active"
mkdir -p seed_results
scp dovletgo@glogin.ibex.kaust.edu.sa:/ibex/user/dovletgo/AptaTrans/variance_summary.txt .
scp dovletgo@glogin.ibex.kaust.edu.sa:'/ibex/user/dovletgo/AptaTrans/models/our_run_seed*/results.json' seed_results/
```

---

### Reminders
- **Never train on the login node** — only `sbatch`. `setup_ibex.sh` does
  CPU-only work and refuses to train.
- Re-submitting `sbatch run_ibex.sh` is safe: each seed resumes from its own
  `resume.pt`; finished seeds just re-evaluate.
- `models/default/*_best_auc.pt` (contaminated) are never used — `train_clean.py`
  sets `load_best_model=False` and the log proves the clean start.
- After setup, paste the printed `python`/`torch` versions into `PROTOCOL.md`
  (the TODO at its top) so the environment is pinned for future arms.
