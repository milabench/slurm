#!/bin/bash
#
# Lynx - merge the measurements of the sizing jobs (see lynx/pipeline/LynxSizing.json)
#
# Runs on the login node over ssh once every lynx_sizing.sh job is done. Each job measured one
# benchmark in $SCRATCH/milabench/sizing/$JR_PIPELINE_ID/<bench>/scaling.yaml (seeded from
# SIZING_SEED): the section of that benchmark is taken from its file, the benchmarks that were not
# sized keep the section of the seed.
#
# Output (to commit as config/scaling/B200-lynx.yaml: lynx has its own measurements, not mixed with
# Trillium's config/scaling/B200.yaml; lynx_run.sh reads that file):
#   $SCRATCH/milabench/sizing/$JR_PIPELINE_ID/scaling.yaml
#   meta/scaling.yaml + meta/sizing_report.txt of this job
#
# Settings, set by the pipeline ("env" of the job):
export MILABENCH_GPU_ARCH=cuda
export PYTHON_VERSION=3.12
# the measurements the sizing jobs started from (relative to the milabench checkout)
export SIZING_SEED=${SIZING_SEED-}
# ---
set -ex

OUTPUT_DIRECTORY="${JR_JOB_DIR:-$PWD}"
mkdir -p $OUTPUT_DIRECTORY/meta

if [ -z "$SCRATCH" ] || [ ! -d "$SCRATCH" ]; then
    SCRATCH="$HOME/myscratch"
fi
MILABENCH_WORDIR="$(readlink -f "$SCRATCH/milabench/pipelines/${JR_PIPELINE_ID:?run this script as a pipeline step}/$MILABENCH_GPU_ARCH")"
MILABENCH_SOURCE="$MILABENCH_WORDIR/milabench"
SIZING_ROOT="$SCRATCH/milabench/sizing/$JR_PIPELINE_ID"

SEED=""
if [ -n "$SIZING_SEED" ] && [ -f "$MILABENCH_SOURCE/$SIZING_SEED" ]; then
    SEED="$MILABENCH_SOURCE/$SIZING_SEED"
fi

# milabench's yaml dump keeps the layout of the scaling files
. $MILABENCH_WORDIR/.env/$PYTHON_VERSION/bin/activate

python - "$SIZING_ROOT" "$SEED" "$OUTPUT_DIRECTORY/meta/sizing_report.txt" <<'EOF'
import os, sys, yaml

root, seed, report_path = sys.argv[1], sys.argv[2], sys.argv[3]

merged = {}
if seed:
    with open(seed) as fp:
        merged = yaml.safe_load(fp) or {}

report = []
missing = []
for bench in sorted(os.listdir(root)):
    folder = os.path.join(root, bench)
    profile = os.path.join(folder, "scaling.yaml")
    if not os.path.isdir(folder) or not os.path.isfile(profile):
        continue

    with open(profile) as fp:
        data = yaml.safe_load(fp) or {}

    try:
        started = int(open(os.path.join(folder, "started")).read().strip())
    except (OSError, ValueError):
        started = 0
    try:
        rc = open(os.path.join(folder, "exit_code")).read().strip()
    except OSError:
        rc = "?"

    section = data.get(bench)
    obs = (section or {}).get("observations", [])
    new = [o for o in obs if int(o.get("time", 0)) >= started]
    ok = [o for o in new if not o.get("oom")]
    oom = [o for o in new if o.get("oom")]

    if not new:
        missing.append(bench)
        report.append(f"{bench:<32} NO NEW MEASUREMENT (milabench run exit code {rc}), seed kept")
        continue

    merged[bench] = section
    sizes = sorted({o.get("batch_size") for o in ok})
    report.append(f"{bench:<32} {len(ok):>3} measurements {len(oom):>3} OOM   batch sizes {sizes}")

summary = [f"{len(report) - len(missing)} benchmarks sized, {len(missing)} without new measurement"]
if missing:
    summary.append("without new measurement: " + ", ".join(missing))
text = "\n".join(summary + [""] + report) + "\n"
print(text)
with open(report_path, "w") as fp:
    fp.write(text)

out = os.path.join(root, "scaling.yaml")
try:
    from milabench.sizer import _dump_scaling_yaml
    with open(out, "w") as fp:
        _dump_scaling_yaml(merged, fp)
except ImportError:
    with open(out, "w") as fp:
        yaml.safe_dump(merged, fp, sort_keys=True)
print("merged into", out)
EOF

cp $SIZING_ROOT/scaling.yaml $OUTPUT_DIRECTORY/meta/scaling.yaml
