#!/bin/bash
#
# Lynx - batch size sizing of ONE benchmark (see lynx/pipeline/LynxSizing.json)
#
# The sizing (config/sizing.yaml) is a multirun: 27 passes with different sizer settings, the last
# ones (auto_*) sizing the batch from what the first ones measured. The measurements are per
# benchmark, so the benchmarks are independent: one job per benchmark, each one running the 27
# passes of its benchmark in order. Its data only is checked out of the cherrybin archive.
#
# Measurements: $SCRATCH/milabench/sizing/$JR_PIPELINE_ID/$BENCH/scaling.yaml (seeded from
# SIZING_SEED), merged by lynx_sizing_merge.sh once every benchmark is done.
# A job killed (time limit) and run again resumes: the passes done are in multirun.jsonl.
#
# Exits 0 once the passes ran, even if some (OOM is expected when sizing) or all of them failed:
# the merge waits for every job to COMPLETE, one bad benchmark must not block the others. The
# benchmarks without new measurements are listed by the merge (and meta/sizing_summary.txt).
# It fails only when the job could not run at all (setup).
#
# Same environment as lynx_run.sh, KEEP IN SYNC.
#
# Set by the pipeline ("env" of the job):
export BENCH=${BENCH:?BENCH, the benchmark to size, is not set}
# job name in the dashboard ({BENCH}: the value the pipeline gives BENCH)
export JR_JOB_LABEL="sizing {BENCH}"
export MILABENCH_BRANCH=${MILABENCH_BRANCH-main}
export PYTHON_VERSION=3.12
export MILABENCH_GPU_ARCH=cuda
export CUDA_VERSION="132"
export PYTORCH_VERSION="2.15.0"
# the suite the benchmark comes from (relative to the milabench checkout)
export CONFIG_PATH=${CONFIG_PATH-config/all.yaml}
# the multirun to run (relative to the milabench checkout)
export SIZING_CONFIG=${SIZING_CONFIG-config/sizing.yaml}
# measurements to start from (relative to the milabench checkout), "" to start from nothing.
# Default: nothing (from scratch); config/scaling/B200.yaml starts from every B200 measurement
export SIZING_SEED=${SIZING_SEED-}
# 0: the benchmark needs no data
export CHERRYBIN_CHECKOUT=${CHERRYBIN_CHECKOUT-1}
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
export MILABENCH_WORDIR="$(readlink -f "$SCRATCH/milabench/pipelines/${JR_PIPELINE_ID:?run this script as a pipeline step}/$MILABENCH_GPU_ARCH")"
export MILABENCH_BASE="$MILABENCH_WORDIR/results"
export MILABENCH_ENV="$MILABENCH_WORDIR/.env/$PYTHON_VERSION/"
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

export UV_PYTHON_INSTALL_DIR="$MILABENCH_WORDIR/uv/python"
export UV_CACHE_DIR="$MILABENCH_WORDIR/uv/cache"
export HF_HOME="$MILABENCH_WORDIR/cache/huggingface"
export TORCH_HOME="$MILABENCH_WORDIR/cache/torch"

# Sizing state of this benchmark: kept across the reruns of the job (not per slurm job)
SIZING_DIR="$SCRATCH/milabench/sizing/$JR_PIPELINE_ID/$BENCH"
mkdir -p $SIZING_DIR
PROFILE="$SIZING_DIR/scaling.yaml"
if [ ! -f "$PROFILE" ]; then
    if [ -n "$SIZING_SEED" ] && [ -f "$MILABENCH_SOURCE/$SIZING_SEED" ]; then
        cp "$MILABENCH_SOURCE/$SIZING_SEED" "$PROFILE"
    fi
fi
echo "$SLURM_JOB_ID $(hostname) $(date -Is)" >> $SIZING_DIR/jobs.txt
# measurements made after this are new (the seed has measurements already)
[ -f $SIZING_DIR/started ] || date +%s > $SIZING_DIR/started

JOB_CACHE="$MILABENCH_WORDIR/jobs/$SLURM_JOB_ID"
mkdir -p $JOB_CACHE
export PYTHONUNBUFFERED=1
exec > >(tee -a $JOB_CACHE/job.stdout) 2> >(tee -a $JOB_CACHE/job.stderr >&2)
export XDG_CACHE_HOME="$JOB_CACHE/cache"

# Every pass reads and writes the measurements of this benchmark.
# The passes of sizing.yaml set sizer.save / sizer.config to a relative scaling_profile.yaml, which
# wins over these variables and resolves against the working directory (the job folder, cleaned up
# by the dashboard). Point that name at $PROFILE: the sizer opens it for writing, which follows the
# link (a dangling link creates $PROFILE).
export MILABENCH_SIZER_SAVE="$PROFILE"
export MILABENCH_SIZER_CONFIG="$PROFILE"
if [ -f scaling_profile.yaml ] && [ ! -L scaling_profile.yaml ] && [ ! -f "$PROFILE" ]; then
    cp scaling_profile.yaml "$PROFILE"
fi
ln -sfn "$PROFILE" scaling_profile.yaml
# passes already done (a rerun of the job skips them)
export MILABENCH_MULTIRUN_CACHE="$SIZING_DIR/multirun.jsonl"
# the run folders are named after the pass (mult_0.25x.<time>): one folder per benchmark, the
# jobs of the other benchmarks run at the same time on the same scratch
export MILABENCH_DIRS_RUNS="$SIZING_DIR/runs"

if [ -n "$SLURM_TMPDIR" ]; then
    LOCAL_ROOT="$SLURM_TMPDIR"
elif [ -w /var/opt/slurm/localstorage ]; then
    LOCAL_ROOT="/var/opt/slurm/localstorage/$USER/$SLURM_JOB_ID"
else
    LOCAL_ROOT="/tmp/$USER/$SLURM_JOB_ID"
fi
export TMPDIR="$LOCAL_ROOT/tmp"
# Compiled kernels on the node's local disk, not on scratch (see lynx_run.sh): on Lustre a vLLM
# worker could not load a kernel another one had just written ("CUDA driver error: file not found")
export TRITON_CACHE_DIR="$LOCAL_ROOT/triton"
export TORCHINDUCTOR_CACHE_DIR="$LOCAL_ROOT/inductor"
mkdir -p $TMPDIR

# No internet: fail fast instead of hanging on a download
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export UV_OFFLINE=1
export PIP_NO_INDEX=1
export WANDB_MODE=offline
unset ALL_PROXY all_proxy HTTPS_PROXY https_proxy HTTP_PROXY http_proxy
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
export MILABENCH_REPORT_LEAN=1

. $MILABENCH_ENV/bin/activate

nvidia-smi || true

# The multirun is read from the system configuration
milabench slurm system > $JOB_CACHE/system.yaml
if grep -q "^multirun:" $JOB_CACHE/system.yaml; then
    echo "error: the system configuration already has a multirun" >&2
    exit 1
fi
cat "$MILABENCH_SOURCE/$SIZING_CONFIG" >> $JOB_CACHE/system.yaml
cp $JOB_CACHE/system.yaml $SIZING_DIR/system.yaml

LOCAL_DIR="$LOCAL_ROOT/milabench"
export MILABENCH_DIRS_DATA="$LOCAL_DIR/data"
export MILABENCH_DIRS_CACHE="$LOCAL_DIR/cache"
set -o pipefail
if [ "$CHERRYBIN_CHECKOUT" != 0 ]; then
    srun --overlap --nodes=$SLURM_JOB_NUM_NODES --ntasks-per-node=1 \
        milabench cherrybin prepare --config $MILABENCH_CONFIG --system $JOB_CACHE/system.yaml \
            --shared $CHERRYBIN_DB --cache $LOCAL_DIR/blobs --select $BENCH 2>&1 | tee $JOB_CACHE/cherrybin_prepare.log \
        || echo "cherrybin checkout incomplete: $BENCH may fail"
    du -sh $LOCAL_DIR || true
fi

# The 27 passes; a failed pass (OOM, ...) does not stop the others
RC=0
milabench run --config $MILABENCH_CONFIG --system $JOB_CACHE/system.yaml --select $BENCH || RC=$?
echo "$BENCH: milabench run exited with $RC"
echo "$RC" > $SIZING_DIR/exit_code

# measurements of this benchmark only, as a summary in the job folder
python - "$PROFILE" "$BENCH" "$(cat $SIZING_DIR/started)" <<'EOF' | tee $OUTPUT_DIRECTORY/meta/sizing_summary.txt || true
import sys, yaml
data = yaml.safe_load(open(sys.argv[1])) or {}
started = int(sys.argv[3])
obs = [o for o in (data.get(sys.argv[2]) or {}).get("observations", []) if int(o.get("time", 0)) >= started]
ok = [o for o in obs if not o.get("oom")]
oom = [o for o in obs if o.get("oom")]
print(f"{sys.argv[2]}: {len(ok)} new measurements, {len(oom)} OOM")
for o in obs:
    print(f"  bs={o.get('batch_size'):>5}  {o.get('memory', 'OOM' if o.get('oom') else '?')}")
EOF
cp $PROFILE $OUTPUT_DIRECTORY/meta/scaling.yaml || true

# Copy the run folders of this job (all the passes) into the job folder
mkdir -p $OUTPUT_DIRECTORY/runs
rsync -a $SIZING_DIR/runs/ $OUTPUT_DIRECTORY/runs/ || echo "collect failed"

if [ -z "$SLURM_TMPDIR" ]; then
    rm -rf "$LOCAL_ROOT" || true
fi

# ===
scontrol show job --json $SLURM_JOB_ID | jq '.jobs[0]' > $OUTPUT_DIRECTORY/meta/info.json
# ===

if grep -q ": 0 new measurements, 0 OOM" $OUTPUT_DIRECTORY/meta/sizing_summary.txt; then
    echo "WARNING: no new measurement for $BENCH (milabench run exited with $RC), see the log" >&2
fi
exit 0
