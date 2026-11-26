#!/bin/bash
#
# Lynx - run step of a pipeline (see lynx/pipeline/LynxRun.json)
#
# Runs on the GPU compute nodes: NO internet access. python, venvs and milabench were built on
# scratch (lustre, shared with the login node) by lynx_prepare.sh on the login node, in a cached
# environment linked from the pipeline run folder ($JR_PIPELINE_ID).
# Datasets / weights are checked out of the cherrybin archive onto each node's local disk.
# Nothing is downloaded or installed here.
#
# Several run steps can share one prepare (parallel jobs on different GPUs): each one writes
# its results to its own run folder.
#
# KEEP IN SYNC with lynx_prepare.sh
export MILABENCH_BRANCH=amd_mi355
export PYTHON_VERSION=3.12
export MILABENCH_GPU_ARCH=cuda
export MILABENCH_REPO=https://github.com/milabench/milabench.git
export CUDA_VERSION="132"
export PYTORCH_VERSION="2.15.0"
# the full benchmark suite (relative to the milabench checkout)
export CONFIG_PATH=config/all.yaml
# extra milabench arguments, e.g. --select <bench>,<bench> for a subset
# (only a subset of the prepared suite: the prepare step's MILABENCH_ARGS is part of the env key)
export MILABENCH_ARGS=""
# ---

export HF_TOKEN="{{ secrets.HF_TOKEN }}"
export MILABENCH_HF_TOKEN="$HF_TOKEN"

# Set it AFTER exporting the secrets :)
set -ex

# ===
OUTPUT_DIRECTORY=$(scontrol show job "$SLURM_JOB_ID" --json | jq -r '.jobs[0].standard_output' | xargs dirname)
mkdir -p $OUTPUT_DIRECTORY/meta
scontrol show job --json $SLURM_JOB_ID | jq '.jobs[0]' > $OUTPUT_DIRECTORY/meta/info.json
# ===

if [ -z "$SCRATCH" ] || [ ! -d "$SCRATCH" ]; then
    SCRATCH="$HOME/myscratch"
fi
export SCRATCH
# pipelines/<id>/cuda is a link to the cached environment (envs/<key>/cuda) made by the prepare step
export MILABENCH_WORDIR="$(readlink -f "$SCRATCH/milabench/pipelines/${JR_PIPELINE_ID:?run this script as a pipeline step}/$MILABENCH_GPU_ARCH")"
export MILABENCH_BASE="$MILABENCH_WORDIR/results"
export MILABENCH_ENV="$MILABENCH_WORDIR/.env/$PYTHON_VERSION/"
export BENCHMARK_VENV="$MILABENCH_WORDIR/results/venv/torch"
export MILABENCH_SOURCE="$MILABENCH_WORDIR/milabench"
export MILABENCH_CONFIG="$MILABENCH_SOURCE/$CONFIG_PATH"
export MILABENCH_SHARED="$SCRATCH/shared"
export CHERRYBIN_DB="${CHERRYBIN_DB:-$MILABENCH_SHARED/archive.db}"
export MILABENCH_USE_TOML_DEPS=1

if [ ! -f "$MILABENCH_WORDIR/.prepared" ]; then
    echo "error: $MILABENCH_WORDIR was not prepared (lynx_prepare.sh did not complete)"
    exit 1
fi
cat $MILABENCH_WORDIR/.prepared

# Same locations as the prepare step (interpreter, weights, datasets)
export UV_PYTHON_INSTALL_DIR="$MILABENCH_WORDIR/uv/python"
export UV_CACHE_DIR="$MILABENCH_WORDIR/uv/cache"
export HF_HOME="$MILABENCH_WORDIR/cache/huggingface"
export TORCH_HOME="$MILABENCH_WORDIR/cache/torch"

# Per job caches: compiled kernels are written while running
JOB_CACHE="$MILABENCH_WORDIR/jobs/$SLURM_JOB_ID"
mkdir -p $JOB_CACHE
# Copy of the job's output on scratch (the dashboard cleans up the job folder), unbuffered so
# nothing is lost if the job is killed
export PYTHONUNBUFFERED=1
exec > >(tee -a $JOB_CACHE/job.stdout) 2> >(tee -a $JOB_CACHE/job.stderr >&2)
export XDG_CACHE_HOME="$JOB_CACHE/cache"
export TRITON_CACHE_DIR="$JOB_CACHE/triton"
export TORCHINDUCTOR_CACHE_DIR="$JOB_CACHE/inductor"
export MILABENCH_SIZER_SAVE="$JOB_CACHE/scaling.yaml"

# Node local disk (b200: 14T, rtx: 3.5T). Slurm's TmpFS is /var/opt/slurm/localstorage,
# use $SLURM_TMPDIR if the cluster sets it.
# TODO: check which one is per job and cleaned up at the end on the first run
if [ -n "$SLURM_TMPDIR" ]; then
    LOCAL_ROOT="$SLURM_TMPDIR"
elif [ -w /var/opt/slurm/localstorage ]; then
    LOCAL_ROOT="/var/opt/slurm/localstorage/$USER/$SLURM_JOB_ID"
else
    LOCAL_ROOT="/tmp/$USER/$SLURM_JOB_ID"
fi
export TMPDIR="$LOCAL_ROOT/tmp"
mkdir -p $TMPDIR
df -h $LOCAL_ROOT /dev/shm || true

# No internet: fail fast instead of hanging on a download
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export UV_OFFLINE=1
export PIP_NO_INDEX=1
export WANDB_MODE=offline
# The jobrunner prologue sets a SOCKS proxy to the login node: huggingface_hub builds its http
# client from it before checking offline mode and fails (socksio is not installed). Offline anyway.
unset ALL_PROXY all_proxy HTTPS_PROXY https_proxy HTTP_PROXY http_proxy
# SDPA prefers cuDNN attention on B200 (torch 2.15), which builds a plan for every new sequence
# length: ~1.6 s each. Put it last: flash / memory efficient attention are used, cuDNN only for
# inputs they do not support.
export TORCH_CUDNN_SDPA_DEPRIORITIZED=1
# Report: drop the benchmarks that did not run (--select subset) instead of listing them as empty rows
export MILABENCH_REPORT_LEAN=1

. $MILABENCH_ENV/bin/activate

# TODO: no ffmpeg on the nodes (Ubuntu 24.04, no module system): torchcodec / whisper-transcribe fail
command -v ffmpeg || echo "no ffmpeg, whisper-transcribe will fail"

nvidia-smi || true

# On the GPU node(s) of this job
milabench slurm system > $JOB_CACHE/system.yaml

# Datasets / weights: checked out of the cherrybin archive onto every node of the job, on the
# node local disk (same path on each node). Generated datasets (FakeImageNet, ...) are built there too.
LOCAL_DIR="$LOCAL_ROOT/milabench"
export MILABENCH_DIRS_DATA="$LOCAL_DIR/data"
export MILABENCH_DIRS_CACHE="$LOCAL_DIR/cache"
set -o pipefail
srun --overlap --nodes=$SLURM_JOB_NUM_NODES --ntasks-per-node=1 \
    milabench cherrybin prepare --config $MILABENCH_CONFIG --system $JOB_CACHE/system.yaml \
        --shared $CHERRYBIN_DB --cache $LOCAL_DIR/blobs $MILABENCH_ARGS 2>&1 | tee $JOB_CACHE/cherrybin_prepare.log \
    || echo "cherrybin checkout incomplete: the benchmarks missing from the archive will fail"
du -sh $LOCAL_DIR || true

RUN_NAME="lynx.$SLURM_JOB_ID"
RC=0
milabench run --config $MILABENCH_CONFIG --system $JOB_CACHE/system.yaml --run-name $RUN_NAME $MILABENCH_ARGS || RC=$?

# Copy the results of every node of the job, not only the main one.
# Identical files are skipped (--checksum), a different version is not lost
# (--backup renames it <file>.replaced-by.<host>)
RUNS_OUT="$OUTPUT_DIRECTORY/runs"
mkdir -p $RUNS_OUT

srun --overlap --nodes=$SLURM_JOB_NUM_NODES --ntasks-per-node=1 bash -c \
    "rsync -a --checksum --backup --suffix=.replaced-by.\$SLURMD_NODENAME $MILABENCH_BASE/runs/$RUN_NAME $RUNS_OUT/" \
    || echo "collect failed on some nodes"

# node local data, unless slurm cleans it up
if [ -z "$SLURM_TMPDIR" ]; then
    srun --overlap --nodes=$SLURM_JOB_NUM_NODES --ntasks-per-node=1 rm -rf "$LOCAL_ROOT" || true
fi

# ===
scontrol show job --json $SLURM_JOB_ID | jq '.jobs[0]' > $OUTPUT_DIRECTORY/meta/info.json
# ===

exit $RC
