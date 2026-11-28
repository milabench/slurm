"""Prepare a LynxSizing pipeline for rerunning only its corrupted passes.

Before the sizer fix, the auto_* passes of config/sizing.yaml sized the first pack of a
benchmark from scaling_profile.yaml (the multirun value, relative to the job folder) and the
others from MILABENCH_SIZER_CONFIG (missing): D0 ran the predicted batch size, D1..Dn the
default, and the pass saved one observation (average batch size, memory of D0). The passes
mult_*, add_*, fixed_* do not read the profile and are fine.

For every benchmark of the pipeline (finished steps only, a step still running is skipped):

  * the profile is the scaling_profile.yaml the step wrote in its job folder, or
    <profiles>/<bench>.yaml (copies of the job folders already cleaned up, from the dashboard)
  * the observations of the auto_* passes are dropped (an observation is saved when its pass
    ends: it belongs to the last pass of multirun.jsonl started before it)
  * the result is written to $SIZING_DIR/scaling.yaml, the file lynx_sizing.sh points the sizer
    to (MILABENCH_SIZER_CONFIG / SAVE) and lynx_sizing_merge.sh reads
  * the auto_* passes are removed from multirun.jsonl: rerunning the step only runs them

Everything replaced is kept next to it as <file>.before_repair.

    python lynx_sizing_repair.py LynxSizing_ccf99a2b [--profiles DIR] [--dry-run]
"""

import argparse
import glob
import json
import os
import re
import shutil

import yaml

BAD_PASS = "auto_"


def pass_start(name):
    # mult_0.25x.1795791035 -> 1795791035
    return int(name.rsplit(".", 1)[1])


def job_profiles(jobrunner, pipeline):
    """bench -> scaling_profile.yaml written in the job folder of its sizing step"""
    found = {}
    for script in glob.glob(os.path.join(jobrunner, "LynxSizing.lynx_sizing_*", "script.sbatch")):
        text = open(script).read()
        if f"JR_PIPELINE_ID={pipeline}" not in text:
            continue
        bench = re.search(r"^export BENCH=(\S+)$", text, re.M)
        profile = os.path.join(os.path.dirname(script), "scaling_profile.yaml")
        if bench and os.path.isfile(profile):
            found[bench.group(1).strip("'\"")] = profile
    return found


def repair(folder, bench, source, dry_run):
    cache = os.path.join(folder, "multirun.jsonl")
    entries = [json.loads(line) for line in open(cache) if line.strip()]
    passes = sorted((pass_start(e["name"]), e["name"]) for e in entries)

    def pass_of(time):
        before = [name for start, name in passes if start < time]
        return before[-1] if before else None

    data = yaml.safe_load(open(source)) or {}
    section = data.get(bench) or {}
    observations = section.get("observations", [])

    keep = [o for o in observations if not (pass_of(int(o.get("time", 0))) or "").startswith(BAD_PASS)]
    dropped = len(observations) - len(keep)
    redo = [e for e in entries if e["name"].startswith(BAD_PASS)]
    entries = [e for e in entries if not e["name"].startswith(BAD_PASS)]

    line = f"{bench:<28} {len(keep):>3} kept {dropped:>3} dropped, {len(redo)} auto passes to rerun"
    if dry_run:
        return line

    section["observations"] = keep
    data[bench] = section

    profile = os.path.join(folder, "scaling.yaml")
    for path in (profile, cache):
        if os.path.exists(path) and not os.path.exists(path + ".before_repair"):
            shutil.copy(path, path + ".before_repair")

    with open(profile, "w") as fp:
        yaml.safe_dump(data, fp, sort_keys=False, default_flow_style=None, width=400)
    with open(cache, "w") as fp:
        for e in entries:
            fp.write(json.dumps(e) + "\n")
    return line


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pipeline", help="pipeline run id, e.g. LynxSizing_ccf99a2b")
    parser.add_argument("--scratch", default=os.path.expanduser("~/myscratch"))
    parser.add_argument("--profiles", default=None, help="folder of <bench>.yaml profiles of cleaned up job folders")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    root = os.path.join(args.scratch, "milabench", "sizing", args.pipeline)
    in_jobs = job_profiles(os.path.join(args.scratch, "jobrunner"), args.pipeline)

    for bench in sorted(os.listdir(root)):
        folder = os.path.join(root, bench)
        if not os.path.isfile(os.path.join(folder, "multirun.jsonl")):
            print(f"{bench:<28} no multirun.jsonl, nothing ran")
            continue
        if not os.path.isfile(os.path.join(folder, "exit_code")):
            print(f"{bench:<28} still running, skipped")
            continue
        if os.path.exists(os.path.join(folder, "multirun.jsonl.before_repair")):
            print(f"{bench:<28} already repaired")
            continue

        source = in_jobs.get(bench)
        if source is None and args.profiles:
            candidate = os.path.join(args.profiles, f"{bench}.yaml")
            source = candidate if os.path.isfile(candidate) else None
        if source is None:
            print(f"{bench:<28} NO PROFILE FOUND (job folder cleaned up, pass --profiles)")
            continue

        print(repair(folder, bench, source, args.dry_run))


if __name__ == "__main__":
    main()
