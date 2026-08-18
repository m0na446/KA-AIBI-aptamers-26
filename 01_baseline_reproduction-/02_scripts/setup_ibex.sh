#!/bin/bash
# =============================================================================
# setup_ibex.sh  --  ONE-SHOT, idempotent setup for the AptaTrans 3-seed
# variance run, entirely under /ibex/user/dovletgo.
#
# RUN THIS ONCE ON THE IBEX *LOGIN* NODE (glogin). It does light CPU work only:
# install Miniforge (if needed), create a conda env, install deps, clone the
# repo, pull Git-LFS assets, patch the config, drop in our scripts, and run a
# CPU-only import smoke test. It NEVER trains -- training is `sbatch run_ibex.sh`
# on a GPU node. Safe to re-run: every step is skip-if-done or overwrite.
#
# On any hard failure it STOPS with an actionable message. Fix, then re-run.
# =============================================================================
set -o pipefail

# ---- config ----------------------------------------------------------------
USER_DIR=/ibex/user/dovletgo
WORKDIR="$USER_DIR/AptaTrans"
CONDA_DIR="$USER_DIR/miniforge3"
STAGE="$USER_DIR/aptatrans_bundle"
ENV_NAME=aptatrans
PY_VER=3.12
REPO_URL=https://github.com/pnumlb/AptaTrans
TORCH_PIN="torch==2.10.0"
CU_INDEX="https://download.pytorch.org/whl/cu128"
MIN_BYTES=$((100 * 1024))          # assets smaller than this are LFS pointers

# ---- helpers ---------------------------------------------------------------
say()   { printf '%s\n' "$*"; }
phase() { printf '\n========================================\n%s\n========================================\n' "$*"; }
warn()  { printf '  [WARN] %s\n' "$*" >&2; }
die()   { printf '\n[FATAL] %s\n' "$*" >&2; exit 1; }

say "setup_ibex.sh starting on $(hostname) at $(date)"
say "target space: $USER_DIR   (work: $WORKDIR)"

# ---- a. writable preflight -------------------------------------------------
phase "a. Preflight -- is $USER_DIR writable?"
[ -d "$USER_DIR" ] || die "$USER_DIR does not exist. Is your IBEX username right? (expected dovletgo)"
_probe="$USER_DIR/.setup_write_test.$$"
if touch "$_probe" 2>/dev/null; then
    rm -f "$_probe"
    say "  OK: $USER_DIR is writable"
else
    die "$USER_DIR is NOT writable by you. Check quota/permissions. Not proceeding."
fi
mkdir -p "$STAGE" || die "could not create staging dir $STAGE"

# ---- b. conda / Miniforge (into MY space if absent) ------------------------
phase "b. Conda / Miniforge"
if [ -f "$CONDA_DIR/etc/profile.d/conda.sh" ]; then
    say "  found Miniforge at $CONDA_DIR (previous run) -- reusing"
    CONDA_BASE="$CONDA_DIR"
elif command -v conda >/dev/null 2>&1; then
    CONDA_BASE="$(conda info --base 2>/dev/null)"
    say "  found an existing conda on PATH -- base: $CONDA_BASE"
    if [ "$CONDA_BASE" != "$CONDA_DIR" ]; then
        warn "this conda ($CONDA_BASE) is NOT $CONDA_DIR, which run_ibex.sh hard-codes"
        warn "in its 'source .../miniforge3/etc/profile.d/conda.sh' line. Either:"
        warn "  (1) edit run_ibex.sh to source $CONDA_BASE/etc/profile.d/conda.sh, or"
        warn "  (2) remove/ignore that conda so a fresh Miniforge lands in $CONDA_DIR."
    fi
else
    say "  no conda found -- installing Miniforge into $CONDA_DIR"
    arch="$(uname -m)"
    mf="Miniforge3-$(uname)-${arch}.sh"
    url="https://github.com/conda-forge/miniforge/releases/latest/download/${mf}"
    say "  downloading $url"
    curl -fL -o "/tmp/$mf" "$url" || die "Miniforge download failed (network/proxy on the login node?)"
    bash "/tmp/$mf" -b -p "$CONDA_DIR" || die "Miniforge batch install into $CONDA_DIR failed"
    rm -f "/tmp/$mf"
    CONDA_BASE="$CONDA_DIR"
    say "  Miniforge installed at $CONDA_DIR"
fi
# shellcheck disable=SC1090,SC1091
source "$CONDA_BASE/etc/profile.d/conda.sh" || die "could not source $CONDA_BASE/etc/profile.d/conda.sh"
say "  conda: $(command -v conda)  ($(conda --version 2>/dev/null))"

# ---- c. env ----------------------------------------------------------------
phase "c. conda env '$ENV_NAME' (python $PY_VER)"
if conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
    say "  env '$ENV_NAME' exists -- skipping create"
else
    conda create -y -n "$ENV_NAME" "python=$PY_VER" || die "conda create -n $ENV_NAME failed"
fi
conda activate "$ENV_NAME" || die "conda activate $ENV_NAME failed"
say "  active: $(python -V 2>&1)  ($(command -v python))"

# ---- d. python deps --------------------------------------------------------
phase "d. Python deps (PyTorch cu128 + libraries)"
say "  installing $TORCH_PIN from $CU_INDEX"
if pip install "$TORCH_PIN" --index-url "$CU_INDEX"; then
    say "  installed $TORCH_PIN"
else
    warn "$TORCH_PIN not available on $CU_INDEX -- installing the latest cu128 torch instead"
    pip install torch --index-url "$CU_INDEX" || die "torch cu128 install failed"
fi
say "  torch = $(python -c 'import torch; print(torch.__version__)' 2>/dev/null || echo '??')"
pip install einops pandas scikit-learn pyyaml numpy || die "pip install of core libraries failed"
if ! command -v git-lfs >/dev/null 2>&1; then
    say "  installing git-lfs from conda-forge"
    conda install -y -c conda-forge git-lfs || warn "git-lfs install failed; needed only if assets are LFS pointers (phase f)"
fi

# ---- e. clone --------------------------------------------------------------
phase "e. Clone AptaTrans into $WORKDIR"
if [ -d "$WORKDIR/.git" ]; then
    say "  $WORKDIR is already a git clone -- skipping"
elif [ -e "$WORKDIR" ] && [ -n "$(ls -A "$WORKDIR" 2>/dev/null)" ]; then
    die "$WORKDIR exists, is non-empty, and is not a git clone. Move it aside and re-run."
else
    git clone "$REPO_URL" "$WORKDIR" || die "git clone $REPO_URL failed (network/proxy?)"
fi
cd "$WORKDIR" || die "cannot cd into $WORKDIR"
if command -v git-lfs >/dev/null 2>&1; then
    git lfs install --local >/dev/null 2>&1 || true
    if [ -f .gitattributes ] && grep -q 'filter=lfs' .gitattributes; then
        say "  repo declares Git LFS -- running 'git lfs pull' to fetch real encoders/dataset"
        git lfs pull || warn "git lfs pull failed -- the asset check in phase f will catch it"
    else
        say "  no LFS filters in .gitattributes -- assets are probably committed directly"
    fi
else
    warn "git-lfs not available; if phase f flags pointer files, install it and re-run"
fi
if [ -f requirements.txt ]; then
    say "  installing repo requirements.txt"
    pip install -r requirements.txt || warn "requirements.txt had errors -- core libs already present, continuing"
fi

# ---- f. verify heavy assets are REAL files (HARD STOP) ---------------------
phase "f. Verify pretrained encoders + dataset are REAL files (not LFS pointers)"
LFS_MSG="pretrained encoders / dataset didn't come through -- likely Git LFS. Run \`git lfs pull\` in $WORKDIR, or fetch them from the repo's releases/authors. Not proceeding."
check_asset() {
    local f="$1"
    [ -f "$f" ] || die "MISSING: $f  --  $LFS_MSG"
    local bytes
    bytes=$(stat -c %s "$f" 2>/dev/null || stat -f %z "$f" 2>/dev/null)
    if [ -z "$bytes" ] || [ "$bytes" -lt "$MIN_BYTES" ]; then
        die "TOO SMALL (${bytes:-unknown} bytes): $f looks like a Git-LFS pointer, not real data.  --  $LFS_MSG"
    fi
    say "  OK ($((bytes / 1024)) KB): $f"
}
check_asset "$WORKDIR/models/default/pretrained_encoder_rna.pt"
check_asset "$WORKDIR/models/default/pretrained_encoder_protein.pt"
check_asset "$WORKDIR/data/dataset_li.pickle"

# ---- g. patch config/default.yaml  dim -> 128 ------------------------------
phase "g. Patch config/default.yaml  dim -> 128"
CFG="$WORKDIR/config/default.yaml"
[ -f "$CFG" ] || die "missing $CFG -- unexpected repo layout"
say "  before: $(grep -nE '^[[:space:]]*dim[[:space:]]*:' "$CFG" || echo '(no dim line found)')"
# only rewrite a dim line whose value is exactly 64 (idempotent: no-op if already 128)
sed -i -E 's/^([[:space:]]*dim[[:space:]]*:[[:space:]]*)64\b/\1128/' "$CFG" || die "sed patch of $CFG failed"
say "  after:  $(grep -nE '^[[:space:]]*dim[[:space:]]*:' "$CFG" || echo '(no dim line found)')"
if grep -qE '^[[:space:]]*dim[[:space:]]*:[[:space:]]*128\b' "$CFG"; then
    say "  OK: dim is 128"
else
    die "dim is still not 128 in $CFG. Edit it by hand -- the shipped 128-dim checkpoints won't load at dim 64."
fi

# ---- h. install my bundle files (overwrite the repo's copies) --------------
phase "h. Copy my scripts from $STAGE into $WORKDIR"
for f in train_clean.py aggregate.py PROTOCOL.md run_ibex.sh; do
    [ -f "$STAGE/$f" ] || die "missing $STAGE/$f -- did DEPLOY.md step (i) scp the bundle here?"
    cp -f "$STAGE/$f" "$WORKDIR/$f" || die "failed to copy $f into $WORKDIR"
    say "  installed $f"
done
# Pre-create logs/ NOW: SLURM opens --output=logs/... before the job body's
# 'mkdir -p logs' runs, so on a fresh clone the first sbatch would otherwise
# have nowhere to write its log. (--output is relative to the submit dir, which
# DEPLOY.md tells you is $WORKDIR.)
mkdir -p "$WORKDIR/logs" || die "could not create $WORKDIR/logs"
say "  ensured $WORKDIR/logs exists (for SLURM --output)"

# ---- i. seed check ---------------------------------------------------------
phase "i. Seed check -- does aptatrans_pipeline.__init__ reseed?"
PIPE="$WORKDIR/aptatrans_pipeline.py"
if [ -f "$PIPE" ] && grep -nE 'manual_seed' "$PIPE" >/dev/null 2>&1; then
    say "  grep -n manual_seed aptatrans_pipeline.py:"
    grep -nE 'manual_seed' "$PIPE" | sed 's/^/      /'
    warn "aptatrans_pipeline.py calls manual_seed. IF that call is inside __init__,"
    warn "model-init/shuffle randomness is PINNED across seeds -- only the train/val"
    warn "split would vary (still a valid error bar, just narrower). To vary training"
    warn "randomness too, add  seed=args.seed  to the CleanPipeline(...) call near the"
    warn "bottom of train_clean.py. (No change needed if the match is NOT in __init__.)"
else
    say "  seed check OK -- no manual_seed in aptatrans_pipeline.py; the top-of-main()"
    say "  seeding in train_clean.py governs everything."
fi

# ---- j. import smoke test (CPU only) ---------------------------------------
phase "j. Import smoke test (CPU only -- no GPU on the login node is EXPECTED)"
cd "$WORKDIR" || die "cannot cd into $WORKDIR"
SMOKE=$(python -c "import torch, einops, pandas, sklearn, yaml; from aptatrans_pipeline import AptaTransPipeline; from utils import get_dataset, API_Dataset, get_scores; print('IMPORTS OK', torch.__version__)" 2>&1)
if printf '%s' "$SMOKE" | grep -q 'IMPORTS OK'; then
    say "  $SMOKE"
else
    printf '%s\n' "$SMOKE" | sed 's/^/    /'
    mod=$(printf '%s' "$SMOKE" | grep -oE "No module named '[^']+'" | head -1 | sed "s/No module named '//; s/'//")
    if [ -n "$mod" ]; then
        case "$mod" in
            sklearn) pipname="scikit-learn" ;;
            yaml)    pipname="pyyaml" ;;
            *)       pipname="$mod" ;;
        esac
        warn "missing module '$mod'  ->  fix with:  pip install $pipname"
    else
        warn "import failed for a reason other than a missing module (see trace above)."
    fi
    die "import smoke test failed. Fix the above, then re-run this script (idempotent)."
fi

# ---- k. done ---------------------------------------------------------------
phase "k. SETUP OK"
say "Environment (record these in PROTOCOL.md's TODO):"
say "  python  : $(python -V 2>&1)"
say "  torch   : $(python -c 'import torch; print(torch.__version__)' 2>/dev/null)"
say "  conda   : $CONDA_BASE   (env: $ENV_NAME)"
say "  workdir : $WORKDIR"
say ""
say "SETUP OK -- next: cd $WORKDIR && sbatch run_ibex.sh"
