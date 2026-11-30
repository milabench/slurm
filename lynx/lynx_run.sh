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
#
# The settings below can be set by the pipeline ("env" of the job, see lynx/pipeline/LynxSmoke.json).
export MILABENCH_BRANCH=${MILABENCH_BRANCH-main}
export PYTHON_VERSION=3.12
export MILABENCH_GPU_ARCH=cuda
export MILABENCH_REPO=https://github.com/milabench/milabench.git
export CUDA_VERSION="132"
export PYTORCH_VERSION="2.15.0"
# the full benchmark suite (relative to the milabench checkout)
export CONFIG_PATH=${CONFIG_PATH-config/all.yaml}
# extra milabench arguments, e.g. --select <bench>,<bench> for a subset
# (only a subset of the prepared suite: the prepare step's MILABENCH_ARGS is part of the env key)
export MILABENCH_ARGS=${MILABENCH_ARGS-""}
# extra arguments of `milabench run` only (not of the data checkout), e.g. config overrides:
#   --override torchatari.argv.--num-envs=64
export MILABENCH_RUN_ARGS=${MILABENCH_RUN_ARGS-""}
# 0: the benches need no data (smoke tests), nothing is checked out of the cherrybin archive
export CHERRYBIN_CHECKOUT=${CHERRYBIN_CHECKOUT-1}
# run name: <RUN_PREFIX>.<slurm job id>
export RUN_PREFIX=${RUN_PREFIX-lynx}
# job name in the dashboard ({NAME}: the value the pipeline gives NAME), e.g.
# "lynx-atari-fast-envs256 --select torchatari"
export JR_JOB_LABEL="{RUN_PREFIX} {MILABENCH_ARGS}"
# measurements the auto batch sizer uses (relative to the milabench checkout): config/scaling/B200.yaml,
# the measurements of every B200 cluster (memory per batch size does not depend on the cluster; the
# perf results stay split per cluster, by run name). "" = milabench's default, config/scaling/<GPU>.yaml
export SCALING_CONFIG=${SCALING_CONFIG-config/scaling/B200.yaml}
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
export MILABENCH_SIZER_SAVE="$JOB_CACHE/scaling.yaml"
if [ -n "$SCALING_CONFIG" ]; then
    if [ -n "$MILABENCH_SIZER_AUTO" ] && [ -z "$MILABENCH_SIZER_BATCH_SIZE" ] && [ ! -f "$MILABENCH_SOURCE/$SCALING_CONFIG" ]; then
        echo "error: $SCALING_CONFIG is not in the milabench checkout, the auto sizer would have no measurement" >&2
        exit 1
    fi
    export MILABENCH_SIZER_CONFIG="$MILABENCH_SOURCE/$SCALING_CONFIG"
fi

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
# Compiled kernels (Triton, torch inductor) on the node's local disk, not on scratch: the 8 vLLM
# tensor parallel workers compile at the same time, and on Lustre one of them could not load a
# kernel another had just written ("Failed to run autotuning code block: CUDA driver error: file
# not found", a random worker; vllm-moe LynxMain_978e4566 and LynxMainVllmMoe_5b6b9c08,
# vllm-dense LynxSizing 11-27). The server was killed and the benchmark failed.
export TRITON_CACHE_DIR="$LOCAL_ROOT/triton"
export TORCHINDUCTOR_CACHE_DIR="$LOCAL_ROOT/inductor"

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
# Lynx InfiniBand: the Mila nodes are in partition key 0x8001. Without it the first inter-node
# transfer fails (IBV_WC_RETRY_EXC_ERR, then "corrupted comm object detected").
# NCCL takes the INDEX of the key in the HCA table (NCCL_IB_PKEY), not its value: on the 8 GPU
# rails (mlx5_0-3, 8, 9, 12, 13) index 0 is the default 0x7fff and index 1 is 0x8001. mlx5_4-7 do
# not have 0x8001: the HCA list is exact ("=", mlx5_1 would also match mlx5_10-13).
export NCCL_IB_PKEY=${NCCL_IB_PKEY-1}
export NCCL_IB_HCA=${NCCL_IB_HCA-=mlx5_0,mlx5_1,mlx5_2,mlx5_3,mlx5_8,mlx5_9,mlx5_12,mlx5_13}
# Say which transport failed instead of only "corrupted comm object"
export NCCL_DEBUG=${NCCL_DEBUG-WARN}
# System libraries the lynx nodes do not have, unpacked (dpkg-deb -x, no root) from the Ubuntu 24.04
# packages of the cluster mirror into $SCRATCH/syslibs/root: libOpenGL.so.0 (libopengl0, libglvnd0)
# for torchatari (envpool imports gfootball) and the FFmpeg 6 libraries (libav*58-60 and the
# dependencies missing on the login node) for torchcodec in whisper-transcribe-single.
# Opt-in (LYNX_SYSLIBS=1, set by make_run_pipelines.py for those benchmarks): the other ones keep
# the node's libraries only.
SYSLIBS="$SCRATCH/syslibs/root/usr/lib/x86_64-linux-gnu"
if [ "${LYNX_SYSLIBS-0}" = 1 ]; then
    if [ -d "$SYSLIBS" ]; then
        export LD_LIBRARY_PATH="$SYSLIBS:$SYSLIBS/lapack:$SYSLIBS/pulseaudio${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    else
        echo "warning: LYNX_SYSLIBS=1 but $SYSLIBS is missing" >&2
    fi
fi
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
if [ "$CHERRYBIN_CHECKOUT" != 0 ]; then
    srun --overlap --nodes=$SLURM_JOB_NUM_NODES --ntasks-per-node=1 \
        milabench cherrybin prepare --config $MILABENCH_CONFIG --system $JOB_CACHE/system.yaml \
            --shared $CHERRYBIN_DB --cache $LOCAL_DIR/blobs $MILABENCH_ARGS 2>&1 | tee $JOB_CACHE/cherrybin_prepare.log \
        || echo "cherrybin checkout incomplete: the benchmarks missing from the archive will fail"
    du -sh $LOCAL_DIR || true
fi

RUN_NAME="$RUN_PREFIX.$SLURM_JOB_ID"
RC=0
milabench run --config $MILABENCH_CONFIG --system $JOB_CACHE/system.yaml --run-name $RUN_NAME $MILABENCH_ARGS $MILABENCH_RUN_ARGS || RC=$?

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
