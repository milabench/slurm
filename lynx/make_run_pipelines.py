#!/usr/bin/env python
"""Generate the lynx run pipelines: a complete B200 column for lynx, one job per benchmark

    LynxDefault   default batch sizes                                       RUN_PREFIX lynx-default
    LynxResized   auto batch size from config/scaling/B200.yaml            RUN_PREFIX lynx-resized
                  (the LynxSizing merge, committed to milabench first)
    LynxOptimized the fastest recorded batch size (sizer.optimized)          RUN_PREFIX lynx-optimized
    LynxMI355bs   the batch size of the MI355X resized run (B200 vs MI355  RUN_PREFIX lynx-mi355bs
                  report), for an apples-to-apples point

Lynx perf results are not mixed with Trillium's (another cluster): their own run names. The
measurements of the sizer are shared (config/scaling/B200.yaml). Each pipeline: prepare (login node) -> one lynx_run.sh job per benchmark, in parallel.

    python slurm/lynx/make_run_pipelines.py [--milabench milabench] [--report analysis/b200_vs_mi355/report.tsv]
"""

import argparse
import csv
import json
import os
import sys

from make_sizing_pipeline import HERE, benchmarks


# slow benchmarks (llm, diffusion): the 24h profiles instead of the 4h ones
LONG = {
    "llm-full-mp-gpus", "llm-lora-mp-gpus", "llm-full-mp-nodes", "llm-lora-ddp-nodes",
    "txt-to-image-single", "diffusion-nodes", "diffusion-gpus", "llm-chat-completion",
    "vllm-dense-physics-gpus", "vllm-moe-code-gpus", "rlhf-gpus",
}

# Not resized: their "batch size" is not what fills the GPU (under 5 GB at the largest size
# measured) and the sizer's extrapolation breaks them before memory does (LynxResized_232d9365):
# dqn's batch above its replay buffer (131072), ppo's num_steps leaving 0 updates in
# total_timesteps, brax at 6M out of JAX compile resources. They run at their default size.
NOT_MEMORY_BOUND = {"brax", "dqn", "ppo"}

# slower than the default executor timeout (3600 s) at their resized batch size: recursiongfn at
# ~50 s/iteration takes about an hour to log its 60 rates (LynxResizedSlow_e7d9c7a7)
TIMEOUT = {"recursiongfn": "7200"}

# need the system libraries unpacked in $SCRATCH/syslibs (see LYNX_SYSLIBS in lynx_run.sh)
SYSLIBS = {"torchatari", "whisper-transcribe-single"}


# MI355X resized batch sizes missing from the report (from the B200 vs MI355 analysis session).
# diffusion-nodes is left out on purpose: its MI355X resized run is broken (bs1)
MI355_EXTRA = {"llm-full-mp-nodes": 80, "llm-lora-ddp-nodes": 112}


def mi355_batch_sizes(report):
    sizes = dict(MI355_EXTRA)
    with open(report) as fp:
        for row in csv.DictReader(fp, delimiter="\t"):
            try:
                sizes[row["Benchmark"]] = int(float(row["MI355X resized batch"]))
            except (KeyError, TypeError, ValueError):
                pass
    return sizes


LYNX_GPU_MIB = 179 * 1024
# measured or predicted memory above this share of the GPU: too close to OOM, not run
FIT_LIMIT = 0.95


def _mib(value):
    import re
    m = re.match(r"\s*([\d.]+)\s*(MiB|GiB|MB|GB)?", str(value))
    if not m:
        return None
    x = float(m.group(1))
    return x * 1024 if m.group(2) in ("GiB", "GB") else x


def fits(scaling, bench, batch_size):
    """(verdict, detail) of a batch size from the lynx measurements of the benchmark

    verdict: "fits", "oom" or "unknown". Linear fit of the memory against the batch size (the
    sizer's own model), bounded by the batch sizes recorded as OOM.
    """
    obs = (scaling.get(bench) or {}).get("observations", [])
    points = sorted({(int(o["batch_size"]), _mib(o["memory"])) for o in obs
                     if not o.get("oom") and o.get("memory") and _mib(o["memory"])})
    ooms = [int(o["batch_size"]) for o in obs if o.get("oom")]

    if ooms and batch_size >= min(ooms):
        return "oom", f"OOM recorded at bs{min(ooms)}"
    same = [m for b, m in points if b == batch_size]
    if same:
        used = max(same) / LYNX_GPU_MIB
        return ("fits" if used <= FIT_LIMIT else "oom"), f"measured {used:.0%}"
    if len({b for b, _ in points}) < 2:
        return "unknown", f"{len(points)} measurement(s)"
    n = len(points)
    sx = sum(b for b, _ in points); sy = sum(m for _, m in points)
    sxx = sum(b * b for b, _ in points); sxy = sum(b * m for b, m in points)
    slope = (n * sxy - sx * sy) / (n * sxx - sx * sx)
    used = (slope * batch_size + (sy - slope * sx) / n) / LYNX_GPU_MIB
    return ("fits" if used <= FIT_LIMIT else "oom"), f"predicted {used:.0%}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--milabench", default=os.path.join(HERE, "..", "..", "milabench"))
    parser.add_argument("--config", default="config/all.yaml")
    parser.add_argument("--report", default=os.path.join(HERE, "..", "..", "analysis", "b200_vs_mi355", "report.tsv"))
    parser.add_argument("--scaling", default="config/scaling/B200.yaml")
    parser.add_argument("--select", default=None, help="only these benchmarks (comma separated)")
    parser.add_argument("--fit-scaling", default=None,
                        help="lynx measurements LynxMI355bs is checked against (default: --scaling in the milabench "
                             "checkout). LynxMI355bs is not written without them")
    args = parser.parse_args()

    single, multi, nobatch = benchmarks(os.path.abspath(args.milabench), args.config)
    if args.select:
        wanted = set(args.select.split(","))
        single = [b for b in single if b in wanted]
        multi = [b for b in multi if b in wanted]
        nobatch = [b for b in nobatch if b in wanted]

    common = {"CONFIG_PATH": args.config, "MILABENCH_EXECUTOR_TIMEOUT": "3600", "SCALING_CONFIG": args.scaling}

    def job(bench, env):
        nodes = bench in multi
        profile = f"lynx/b200/{2 if nodes else 1}x8xB200" + ("-24h" if bench in LONG else "")
        extra = {"LYNX_SYSLIBS": "1"} if bench in SYSLIBS else {}
        if bench in TIMEOUT and env.get("MILABENCH_SIZER_AUTO"):
            extra["MILABENCH_EXECUTOR_TIMEOUT"] = TIMEOUT[bench]
        return {"type": "job", "script": "lynx_run.sh", "profile": profile,
                "env": {**common, **env, **extra, "MILABENCH_ARGS": f"--select {bench}"}}

    def write(name, jobs):
        pipeline = {
            "name": name,
            "type": "pipeline",
            "definition": {"type": "sequential", "name": "Main Sequence", "jobs": [
                {"type": "job", "script": "lynx_prepare.sh", "profile": "lynx/login/login",
                 "env": {"CONFIG_PATH": args.config, "MILABENCH_ARGS": ""}},
                {"type": "parallel", "name": "Runs", "jobs": jobs},
            ]},
            "job_id": None,
        }
        out = os.path.join(HERE, "pipeline", f"{name}.json")
        with open(out, "w") as fp:
            json.dump(pipeline, fp, indent=2)
            fp.write("\n")
        nodes = sum(2 if "2x8" in j["profile"] else 1 for j in jobs)
        print(f"{out}: {len(jobs)} jobs, {nodes} node slots")

    # every benchmark, the nobatch ones (llama, flops) included
    everything = sorted(single + nobatch) + multi
    write("LynxDefault", [job(b, {"RUN_PREFIX": "lynx-default"}) for b in everything])

    sized = single + multi
    # CAP_OBSERVED: never a batch size larger than the largest one measured to run. The fit is
    # linear and extrapolates far past what works (LynxResized_232d9365: bert-fp16 432, pna 26240
    # out of memory). The edge of OOM comes from LynxSizingEdge (config/sizing_edge.yaml).
    # No overhead override: the measurements are lynx's own (LynxSizing + LynxSizingEdge), the cap
    # keeps the size at the largest one measured to run, i.e. the edge of OOM.
    resized = {"RUN_PREFIX": "lynx-resized", "MILABENCH_SIZER_AUTO": "1", "MILABENCH_SIZER_CAP_OBSERVED": "1"}
    write("LynxResized", [
        job(b, {"RUN_PREFIX": "lynx-resized"} if b in NOT_MEMORY_BOUND else resized)
        for b in sized
    ])

    # The fastest recorded batch size (sizer.optimized): the batch size of the observation with the
    # best perf that fits, below the OOM bound; auto sizing (the edge) when there is no perf (the
    # -nodes entries have none)
    optimized = {**resized, "RUN_PREFIX": "lynx-optimized", "MILABENCH_SIZER_OPTIMIZED": "1"}
    write("LynxOptimized", [
        job(b, {"RUN_PREFIX": "lynx-optimized"} if b in NOT_MEMORY_BOUND else optimized)
        for b in sized
    ])

    # The MI355X batch sizes fill 288 GB, lynx has 179 GB: only the ones the lynx measurements
    # (LynxSizing merge) say fit are run. The others have no "MI355X batch size" point on B200, their
    # lynx-resized result is already the largest batch that fits.
    import yaml

    fit_scaling = args.fit_scaling or os.path.join(os.path.abspath(args.milabench), args.scaling)
    if not os.path.exists(fit_scaling):
        print(f"LynxMI355bs not written: no lynx measurements at {fit_scaling}")
        print("  run LynxSizing, merge it into config/scaling/B200.yaml (or pass --fit-scaling), rerun this")
        return
    with open(fit_scaling) as fp:
        scaling = yaml.safe_load(fp) or {}

    mi355 = mi355_batch_sizes(args.report)
    kept, dropped, unknown = [], [], []
    for b in sized:
        if b not in mi355:
            continue
        verdict, detail = fits(scaling, b, mi355[b])
        line = f"{b} bs{mi355[b]} ({detail})"
        if verdict == "fits":
            kept.append(b)
        elif verdict == "oom":
            dropped.append(line)
        else:
            unknown.append(line)
            kept.append(b)

    write("LynxMI355bs", [
        job(b, {"RUN_PREFIX": "lynx-mi355bs", "MILABENCH_SIZER_AUTO": "1", "MILABENCH_SIZER_BATCH_SIZE": str(mi355[b])})
        for b in kept
    ])
    print(f"  does not fit in {LYNX_GPU_MIB // 1024} GB, not run: {'; '.join(dropped) or '-'}")
    print(f"  not enough lynx measurements to tell, run anyway: {'; '.join(unknown) or '-'}")
    missing = sorted(b for b in sized if b not in mi355)
    print(f"  no MI355X resized batch size in the report: {', '.join(missing) or '-'}")


if __name__ == "__main__":
    sys.path.insert(0, HERE)
    main()
