#!/bin/bash
#
# Lynx - install + prepare step of a pipeline (see lynx/pipeline/LynxRun.json)
#
# Runs on the LOGIN node (lynx1) over ssh, OUTSIDE of Slurm: no SLURM_JOB_ID, no GPU, but
# internet access. The compute nodes have NO internet, so everything the run step needs is
# built here, on scratch ($HOME is on lustre, the compute nodes see the same files):
#   - python + venvs, milabench checkout, benchmark venvs
#   - the run step checks the datasets / weights out of the cherrybin archive ($CHERRYBIN_DB)
#
# The environment is cached in $SCRATCH/milabench/envs/<key> and reused as much as possible:
# a fresh install is slow and flaky (package indexes, git dependencies, builds).
#   - the key is ONLY python / arch / cuda / torch (+ ENV_GENERATION): a new suite, a new
#     --select, a new commit all reuse the same venv
#   - a new commit moves the checkouts, `milabench install` only runs when the dependencies
#     changed (requirements / toml of the benches, .pin/, config/, pyproject.toml) or the
#     selection (CONFIG_PATH + MILABENCH_ARGS) was never installed in it (a whole config covers
#     its --select subsets)
#     and then it is incremental, in the same venv (uv only installs what changed)
#   - a failed install keeps the previous venv if it was complete (MILABENCH_STRICT_INSTALL=1 to
#     fail instead)
# MILABENCH_FORCE_PREPARE=1 runs the install even if nothing changed; bump ENV_GENERATION to start
# over from an empty environment. The pipeline run ($JR_PIPELINE_ID) gets a link to it:
# $SCRATCH/milabench/pipelines/$JR_PIPELINE_ID/cuda -> envs/<key>/cuda
#
# The checkout is shared by every pipeline of the environment: a prepare moving it to a new commit
# while another pipeline is running changes the code under that run.
#
# The login node is shared with everybody (120 cores): builds are limited to MAX_JOBS.
#
# KEEP IN SYNC with lynx_run.sh
#
# The settings below can be set by the pipeline ("env" of the job, see lynx/pipeline/LynxSmoke.json):
# the same script installs the full suite or the smoke tests.
export MILABENCH_BRANCH=${MILABENCH_BRANCH-main}
# job name in the dashboard
export JR_JOB_LABEL="prepare"
export PYTHON_VERSION=3.12
export MILABENCH_GPU_ARCH=cuda
export MILABENCH_REPO=https://github.com/milabench/milabench.git
export CHERRYBIN_REPO=https://github.com/Delaunay/cherrybin.git
export CHERRYBIN_BRANCH=main
# torch 2.15 wheels are on the cu132 index (platforms.toml defaults)
export CUDA_VERSION="132"
export PYTORCH_VERSION="2.15.0"
# the full benchmark suite (relative to the milabench checkout)
export CONFIG_PATH=${CONFIG_PATH-config/all.yaml}
# extra milabench arguments, e.g. --select <bench>,<bench> for a subset
export MILABENCH_ARGS=${MILABENCH_ARGS-""}
# 1: do not run `milabench install` (the venv was installed by hand); the venv check and the
# fix-ups still run.
export MILABENCH_SKIP_INSTALL=${MILABENCH_SKIP_INSTALL-}
# 1: a failed install fails the step, even if the previous venv is complete
export MILABENCH_STRICT_INSTALL=${MILABENCH_STRICT_INSTALL-}
# 1: prepare the benches missing from the cherrybin archive (or whose prepare changed) here and add
# them to the archive. Off by default: the archive was copied from trillium WITHOUT its
# fingerprints (<archive>.fingerprints.json), every bench would look stale and the whole suite
# would be downloaded again. Copy the fingerprints over first.
export CHERRYBIN_UPDATE=${CHERRYBIN_UPDATE-}
# 0: the benches need no data (smoke tests), the cherrybin archive is not checked
export CHERRYBIN_CHECKOUT=${CHERRYBIN_CHECKOUT-1}
# ---

export HF_TOKEN="{{ secrets.HF_TOKEN }}"
export MILABENCH_HF_TOKEN="$HF_TOKEN"

# No GPU here: tell the CUDA builds (TE, sglang, ...) which GPUs to compile for
#   B200 = 10.0, RTX PRO 6000 Blackwell = 12.0
export TORCH_CUDA_ARCH_LIST="10.0;12.0"

# Set it AFTER exporting the secrets :)
set -ex

# The ssh runner exports JR_JOB_DIR (job folder) and JR_PIPELINE_ID (shared by the run steps)
OUTPUT_DIRECTORY="${JR_JOB_DIR:-$PWD}"
mkdir -p $OUTPUT_DIRECTORY/meta

# /etc/profile.d sets SCRATCH=/scratch/<u>/<user>, which does not exist (yet): ~/.bashrc overrides it
if [ -z "$SCRATCH" ] || [ ! -d "$SCRATCH" ]; then
    SCRATCH="$HOME/myscratch"
fi
export SCRATCH
PIPELINE_DIR="$SCRATCH/milabench/pipelines/${JR_PIPELINE_ID:?run this script as a pipeline step}"

# Cache key of the environment: what makes a venv unusable for another, nothing else.
# Bump ENV_GENERATION to start over from an empty environment.
ENV_GENERATION=1
MILABENCH_SHA=$(git ls-remote $MILABENCH_REPO refs/heads/$MILABENCH_BRANCH | cut -f1)
CHERRYBIN_SHA=$(git ls-remote $CHERRYBIN_REPO refs/heads/$CHERRYBIN_BRANCH | cut -f1)
: "${MILABENCH_SHA:?could not resolve $MILABENCH_BRANCH}" "${CHERRYBIN_SHA:?could not resolve $CHERRYBIN_BRANCH}"
ENV_DESC="generation=$ENV_GENERATION python=$PYTHON_VERSION arch=$MILABENCH_GPU_ARCH cuda=$CUDA_VERSION torch=$PYTORCH_VERSION"
ENV_KEY=$(echo "$ENV_DESC" | sha1sum | cut -c1-12)
# Keep the path short: nox (milabench's venv creation) renames a venv to a hash when its path
# is longer than 87 chars, then milabench does not find it and installs nothing (exit 0 !)
ENV_DIR="$SCRATCH/milabench/envs/$ENV_KEY"

export MILABENCH_WORDIR="$ENV_DIR/$MILABENCH_GPU_ARCH"
export MILABENCH_BASE="$MILABENCH_WORDIR/results"
export MILABENCH_ENV="$MILABENCH_WORDIR/.env/$PYTHON_VERSION/"
export BENCHMARK_VENV="$MILABENCH_WORDIR/results/venv/torch"
export MILABENCH_SOURCE="$MILABENCH_WORDIR/milabench"
export MILABENCH_CONFIG="$MILABENCH_SOURCE/$CONFIG_PATH"
export MILABENCH_SHARED="$SCRATCH/shared"
# datasets / weights already downloaded (cherrybin archive), checked out by the run step
export CHERRYBIN_DB="${CHERRYBIN_DB:-$MILABENCH_SHARED/archive.db}"
export CHERRYBIN_SOURCE="$MILABENCH_WORDIR/cherrybin"
export MILABENCH_USE_TOML_DEPS=1

if [ $(( ${#BENCHMARK_VENV} + ${#PYTHON_VERSION} + 11 )) -gt 100 ]; then
    echo "error: $BENCHMARK_VENV is too long for nox (venv would be renamed), use a shorter path" >&2
    exit 1
fi

# Everything goes to scratch, the run step needs the python interpreter and the caches made here
export UV_PYTHON_INSTALL_DIR="$MILABENCH_WORDIR/uv/python"
export UV_CACHE_DIR="$MILABENCH_WORDIR/uv/cache"
export XDG_CACHE_HOME="$MILABENCH_WORDIR/cache"
export HF_HOME="$MILABENCH_WORDIR/cache/huggingface"
export TORCH_HOME="$MILABENCH_WORDIR/cache/torch"

mkdir -p $MILABENCH_WORDIR $MILABENCH_BASE/runs $PIPELINE_DIR
echo "$ENV_DESC" > $ENV_DIR/key.txt
# the run step finds the environment through the pipeline folder
ln -sfn $MILABENCH_WORDIR $PIPELINE_DIR/$MILABENCH_GPU_ARCH
echo "$ENV_DIR" > $OUTPUT_DIRECTORY/meta/env_dir.txt
cd $MILABENCH_WORDIR

PIN_GLOB="$MILABENCH_SOURCE/.pin/constraints.cuda$CUDA_VERSION.torch${PYTORCH_VERSION//./}*.txt"

# Two pipelines preparing the same environment: the second one waits, then reuses it
exec 9> $ENV_DIR/.lock
flock -w 43200 9 || echo "warning: could not lock $ENV_DIR/.lock"

# uv: ~/.local/bin is on lustre, the compute nodes can use it too
export UV=$HOME/.local/bin/uv
if [ ! -x "$UV" ]; then
    export UV="$MILABENCH_WORDIR/bin/uv"
    [ -x "$UV" ] || curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$MILABENCH_WORDIR/bin" UV_NO_MODIFY_PATH=1 sh
fi

# the login node is shared, do not take every core
export MAX_JOBS=${MAX_JOBS:-16}

# Fix-ups of the installed environment, also applied to an environment already prepared
# (they are not part of the cache key). Idempotent.
#
# xformers: PyPI has the same version as the milabench wheel (0.0.35) and wins the resolution,
# but it is built for another torch (no C++/CUDA ops, no Blackwell): replace it with the
# milabench wheel built for this torch / cuda.
XFORMERS_FIND_LINKS="https://github.com/milabench/wheels/releases/expanded_assets/torch${PYTORCH_VERSION%.*}-cu${CUDA_VERSION}"
xformers_ok() {
    $BENCHMARK_VENV/bin/python - <<'EOF'
import importlib.util, json, pathlib, sys
spec = importlib.util.find_spec("xformers")
if spec is None:
    sys.exit(0)
import torch
info = json.loads((pathlib.Path(spec.origin).parent / "cpp_lib.json").read_text())
print(f"xformers built for torch {info['version']['torch']}, cuda archs {info['env'].get('TORCH_CUDA_ARCH_LIST')}; torch is {torch.__version__}")
sys.exit(0 if info["version"]["torch"] == torch.__version__ else 1)
EOF
}
fix_xformers() {
    xformers_ok && return 0
    echo "xformers is built for another torch, installing the wheel from $XFORMERS_FIND_LINKS"
    $UV pip install --python $BENCHMARK_VENV/bin/python --no-deps --reinstall \
        --no-index --find-links "$XFORMERS_FIND_LINKS" xformers
    xformers_ok
}

post_install() {
    fix_xformers || { echo "error: xformers is still not built for this torch" >&2; return 1; }
}

check_archive() {
    if [ ! -f "$CHERRYBIN_DB" ]; then
        echo "error: cherrybin archive not found at $CHERRYBIN_DB" >&2
        return 1
    fi
    # rsync writes to a hidden temporary file next to the destination while copying
    if compgen -G "$(dirname $CHERRYBIN_DB)/.$(basename $CHERRYBIN_DB)*" > /dev/null; then
        echo "error: the cherrybin archive is still being copied:" >&2
        ls -la $(dirname $CHERRYBIN_DB)/.$(basename $CHERRYBIN_DB)* >&2
        return 1
    fi
}

# What the install depends on: the files declaring dependencies at the commit (their git blob
# hashes, so a code only commit does not change it) + what is installed. A new commit with the
# same fingerprint does not run `milabench install` again.
deps_fingerprint() {
    {
        echo "cuda_archs=$TORCH_CUDA_ARCH_LIST"
        # config/scaling/ (batch sizes) does not change what is installed, nor the pins of
        # the other platforms
        git -C $MILABENCH_SOURCE ls-files -s | awk -v pin="constraints.cuda$CUDA_VERSION.torch${PYTORCH_VERSION//./}" '
            $4 ~ /^config\/scaling\// { next }
            $4 ~ /^\.pin\// { if (index($4, ".pin/constraints.common") == 1 || index($4, ".pin/" pin) == 1) print; next }
            $4 ~ /(^|\/)requirements[^\/]*$/ || $4 ~ /\.toml$/ || $4 ~ /^config\// || $4 == "pyproject.toml" || $4 == "setup.py"
        '
    } | sha1sum | cut -c1-12
}

prepared_value() {
    sed -n "s/^$1=//p" $MILABENCH_WORDIR/.prepared 2>/dev/null | head -1
}

venv_ok() {
    $BENCHMARK_VENV/bin/python -c "import torch, benchmate, voir"
}

# State of the environment before this prepare
PREV_MILABENCH_SHA=$(prepared_value milabench)
PREV_CHERRYBIN_SHA=$(prepared_value cherrybin)
PREV_DEPS=$(prepared_value deps)
# Selections installed with these dependencies, one "installed=<config>|<args>" line each.
# The venv is shared by every suite (full suite, smoke tests, --select subsets): a selection
# already installed is not installed again, a config installed whole covers its subsets.
PREV_INSTALLED=$(sed -n "s/^installed=//p" $MILABENCH_WORDIR/.prepared 2>/dev/null || true)
SELECTION="$CONFIG_PATH|$MILABENCH_ARGS"
selection_covered() {
    printf '%s\n' "$PREV_INSTALLED" | grep -qxF -e "$SELECTION" -e "$CONFIG_PATH|"
}
# a venv complete before: kept when the install fails
PREV_COMPLETE=
[ -n "$PREV_DEPS" ] && venv_ok && PREV_COMPLETE=1

# milabench / cherrybin at the requested commit (a failed prepare resumes in the same folder).
# -f: the checkout is managed here, local edits are dropped
checkout() {   # <repo> <branch> <sha> <dir>
    if [ -d "$4/.git" ]; then
        git -C $4 cat-file -e "$3^{commit}" 2>/dev/null || git -C $4 fetch origin $2
    else
        git clone $1 -b $2 $4
    fi
    git -C $4 checkout -f -B $2 $3
}
checkout $MILABENCH_REPO $MILABENCH_BRANCH $MILABENCH_SHA $MILABENCH_SOURCE
checkout $CHERRYBIN_REPO $CHERRYBIN_BRANCH $CHERRYBIN_SHA $CHERRYBIN_SOURCE
git -C $MILABENCH_SOURCE log -1 --pretty=format:"%H %s%n" | tee $OUTPUT_DIRECTORY/meta/milabench_commit.txt
DEPS=$(deps_fingerprint)

echo "milabench $PREV_MILABENCH_SHA -> $MILABENCH_SHA"
echo "cherrybin $PREV_CHERRYBIN_SHA -> $CHERRYBIN_SHA"
echo "deps      $PREV_DEPS -> $DEPS"

# python is downloaded by uv into $UV_PYTHON_INSTALL_DIR (scratch), not the system python.
# milabench / cherrybin are editable installs of the checkouts: a new commit needs nothing, only a
# change of their own dependencies (in the fingerprint for milabench) reinstalls them
if [ ! -x "$MILABENCH_ENV/bin/python" ] || [ "$DEPS" != "$PREV_DEPS" ] || [ "$CHERRYBIN_SHA" != "$PREV_CHERRYBIN_SHA" ] || [ -n "$MILABENCH_FORCE_PREPARE" ]; then
    $UV venv --allow-existing --python=$PYTHON_VERSION --managed-python $MILABENCH_ENV
    $UV pip install --python $MILABENCH_ENV/bin/python -e $MILABENCH_SOURCE[$MILABENCH_GPU_ARCH]
    $UV pip install --python $MILABENCH_ENV/bin/python -e $CHERRYBIN_SOURCE
fi
. $MILABENCH_ENV/bin/activate

# no module system and no CUDA toolkit on lynx: the builds use the pip CUDA toolkit

# Single node, no GPU: only used for install/prepare, the run step makes its own on the GPU node
milabench slurm system > $MILABENCH_WORDIR/system.prepare.yaml

# Git dependencies (torchtune, ...): on trillium they cannot be built in a uv cache on NFS scratch.
# Lustre should not have that problem, kept as a fallback: built in a uv cache on the login node's
# RAM disk (/dev/shm, 250G) and installed from their git URL, then the install is retried.
GIT_UV_CACHE="/dev/shm/$USER/uv-git"
install_git_deps() {
    cat $PIN_GLOB | grep -E '^[A-Za-z0-9_.-]+ @ git\+' | sort -u | while read -r req; do
        echo "building $req in $GIT_UV_CACHE"
        UV_CACHE_DIR=$GIT_UV_CACHE $UV pip install --link-mode=copy --python $BENCHMARK_VENV/bin/python --no-deps "$req"
    done
}

run_install() {
    # No pin file for this combination yet (.pin/constraints.cuda<ver>.torch<ver>.txt): generate it
    # for the selected benchmarks, otherwise install stops with MissingPinError.
    # Saved with the job so it can be committed to the repo.
    if ! compgen -G "$PIN_GLOB" > /dev/null; then
        milabench tools pin --config $MILABENCH_CONFIG --set cuda=$CUDA_VERSION torch=$PYTORCH_VERSION $MILABENCH_ARGS
    fi
    # `milabench tools pin` exits 0 even when the pin fails: check its output
    if ! compgen -G "$PIN_GLOB" > /dev/null; then
        echo "error: no pin file for cuda=$CUDA_VERSION torch=$PYTORCH_VERSION, the pin failed (see log.stdout)" >&2
        return 1
    fi

    local INSTALL=(milabench install --config $MILABENCH_CONFIG --set cuda=$CUDA_VERSION torch=$PYTORCH_VERSION --system $MILABENCH_WORDIR/system.prepare.yaml $MILABENCH_ARGS)
    if ! "${INSTALL[@]}"; then
        echo "install failed, installing the git dependencies from a local cache and retrying"
        install_git_deps
        UV_CACHE_DIR=$GIT_UV_CACHE UV_LINK_MODE=copy "${INSTALL[@]}" || return 1
    fi
    # milabench install can exit 0 when a benchmark's install crashed: check the venv is there
    if ! venv_ok; then
        echo "error: $BENCHMARK_VENV is incomplete, the install failed (see log.stderr)" >&2
        return 1
    fi
}

INSTALL_STATE=reused
INSTALLED="$PREV_INSTALLED"
if [ -n "$MILABENCH_SKIP_INSTALL" ]; then
    echo "MILABENCH_SKIP_INSTALL set: milabench install skipped, using the venv as it is"
    INSTALL_STATE=skipped
elif [ "$DEPS" = "$PREV_DEPS" ] && [ -n "$PREV_COMPLETE" ] && [ -z "$MILABENCH_FORCE_PREPARE" ] && selection_covered; then
    echo "dependencies unchanged since $PREV_MILABENCH_SHA and $SELECTION installed, milabench install skipped"
else
    # .prepared is rewritten at the end: an interrupted install is retried by the next prepare
    if run_install; then
        INSTALL_STATE=installed
        # same dependencies: the other selections are still installed
        if [ "$DEPS" = "$PREV_DEPS" ]; then
            INSTALLED=$(printf '%s\n%s\n' "$PREV_INSTALLED" "$SELECTION" | grep -v '^$' | sort -u)
        else
            INSTALLED="$SELECTION"
        fi
    elif [ -n "$PREV_COMPLETE" ] && [ -z "$MILABENCH_STRICT_INSTALL" ] && venv_ok; then
        echo "WARNING: install failed, keeping the previous venv (dependencies of $PREV_MILABENCH_SHA)." >&2
        echo "WARNING: the benches whose dependencies changed may fail. MILABENCH_STRICT_INSTALL=1 to fail instead." >&2
        INSTALL_STATE=failed-kept-previous
        # the next prepare tries the install again
        DEPS="$PREV_DEPS-retry"
    else
        exit 1
    fi
fi
cp $PIN_GLOB $OUTPUT_DIRECTORY/meta/ 2>/dev/null || true

if ! venv_ok; then
    echo "error: $BENCHMARK_VENV is incomplete" >&2
    exit 1
fi
post_install

# No `milabench prepare` here: the run step checks the datasets / weights out of the cherrybin
# archive onto each compute node (cherrybin is installed in the venv above)
if [ "$CHERRYBIN_CHECKOUT" != 0 ]; then
    check_archive
fi

if [ -n "$CHERRYBIN_UPDATE" ]; then
    # Prepared here (internet), written to the archive one at a time and deleted (--clean)
    milabench cherrybin update --only-stale --clean --shared "$CHERRYBIN_DB" \
        --config $MILABENCH_CONFIG --system $MILABENCH_WORDIR/system.prepare.yaml $MILABENCH_ARGS
fi

# Tells the run step (and the next prepares) the environment is complete
{
    echo "env=$ENV_DIR"
    echo "milabench=$MILABENCH_SHA"
    echo "cherrybin=$CHERRYBIN_SHA"
    echo "deps=$DEPS"
    printf '%s\n' "$INSTALLED" | grep -v '^$' | sed 's/^/installed=/'
    echo "install=$INSTALL_STATE"
    echo "pipeline=$JR_PIPELINE_ID"
    echo "prepare_job=$JR_JOB_ID"
    echo "host=$(hostname)"
    echo "time=$(date -Is)"
} > $MILABENCH_WORDIR/.prepared
