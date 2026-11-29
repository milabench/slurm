#!/usr/bin/env python
"""Generate lynx/pipeline/LynxSizing.json: one sizing job per benchmark of the suite

    prepare (login node) -> [ lynx_sizing.sh BENCH=<bench>  x N, in parallel ] -> merge (login node)

The benchmarks are read from the suite with milabench (a milabench checkout + its python):

    python slurm/lynx/make_sizing_pipeline.py --milabench milabench [--config config/all.yaml]

Skipped: the disabled benchmarks and the `nobatch` ones (no batch size to size: llama, flops).
The multi-node benchmarks get a 2 node profile.
"""

import argparse
import json
import os
import sys


HERE = os.path.dirname(os.path.abspath(__file__))


def benchmarks(milabench, config):
    sys.path.insert(0, milabench)
    from milabench.config import build_config

    cwd = os.getcwd()
    os.chdir(milabench)
    try:
        cfg = build_config(config)
    finally:
        os.chdir(cwd)

    single, multi, skipped = [], [], []
    for name, bench in sorted(cfg.items()):
        if name.startswith("_") or not bench.get("enabled"):
            continue
        if "nobatch" in (bench.get("tags") or []):
            skipped.append(name)
            continue
        if int(bench.get("num_machines", 1) or 1) > 1:
            multi.append(name)
        else:
            single.append(name)
    return single, multi, skipped


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--milabench", default=os.path.join(HERE, "..", "..", "milabench"))
    parser.add_argument("--config", default="config/all.yaml")
    parser.add_argument("--sizing", default="config/sizing.yaml")
    parser.add_argument("--seed", default="", help="measurements to start from (relative to the milabench checkout); "
                        "default none (from scratch); config/scaling/B200.yaml to start from every B200 measurement")
    parser.add_argument("--profile", default="lynx/b200/1x8xB200-24h")
    parser.add_argument("--profile-nodes", default="lynx/b200/2x8xB200-24h")
    parser.add_argument("--name", default="LynxSizing")
    parser.add_argument("--select", default=None, help="only these benchmarks (comma separated)")
    parser.add_argument("--long", default="", help="benchmarks given the 48h profiles (comma separated)")
    parser.add_argument("--env", action="append", default=[], metavar="KEY=VALUE",
                        help="exported in every sizing job, e.g. MILABENCH_SIZER_OVERHEAD_OVERRIDE=10%%")
    args = parser.parse_args()

    single, multi, skipped = benchmarks(os.path.abspath(args.milabench), args.config)
    if args.select:
        wanted = set(args.select.split(","))
        unknown = wanted - set(single) - set(multi)
        if unknown:
            sys.exit(f"unknown or skipped benchmarks: {sorted(unknown)}")
        single = [b for b in single if b in wanted]
        multi = [b for b in multi if b in wanted]

    env = {"CONFIG_PATH": args.config, "SIZING_CONFIG": args.sizing, "SIZING_SEED": args.seed}
    for item in args.env:
        key, sep, value = item.partition("=")
        if not sep:
            sys.exit(f"--env {item}: expected KEY=VALUE")
        env[key] = value

    long = set(filter(None, args.long.split(",")))
    unknown = long - set(single) - set(multi)
    if unknown:
        sys.exit(f"--long: not in the selection: {sorted(unknown)}")

    def job(bench, profile):
        if bench in long:
            profile = profile.replace("-24h", "-48h")
        return {"type": "job", "script": "lynx_sizing.sh", "profile": profile, "env": {**env, "BENCH": bench}}

    pipeline = {
        "name": args.name,
        "type": "pipeline",
        "definition": {
            "type": "sequential",
            "name": "Main Sequence",
            "jobs": [
                # the whole suite, so the venv covers every benchmark
                {"type": "job", "script": "lynx_prepare.sh", "profile": "lynx/login/login",
                 "env": {"CONFIG_PATH": args.config, "MILABENCH_ARGS": ""}},
                {
                    "type": "parallel",
                    "name": "Sizing",
                    "jobs": [job(b, args.profile) for b in single] + [job(b, args.profile_nodes) for b in multi],
                },
                {"type": "job", "script": "lynx_sizing_merge.sh", "profile": "lynx/login/login",
                 "env": {"SIZING_SEED": args.seed}},
            ],
        },
        "job_id": None,
    }

    out = os.path.join(HERE, "pipeline", f"{args.name}.json")
    with open(out, "w") as fp:
        json.dump(pipeline, fp, indent=2)
        fp.write("\n")

    print(f"{out}: {len(single)} single node + {len(multi)} multi-node sizing jobs")
    print(f"  multi-node: {', '.join(multi) or '-'}")
    print(f"  skipped (nobatch): {', '.join(skipped) or '-'}")
    print(f"  48h: {', '.join(sorted(long)) or '-'}")


if __name__ == "__main__":
    main()
