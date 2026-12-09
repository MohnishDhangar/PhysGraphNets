"""Run with python -m physgraph.experiments.stage3c --help."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import subprocess
from tempfile import NamedTemporaryFile
from time import perf_counter
import zipfile

from .capability import DeviceMemory, probe
from .intake import A_SHA, B_SHA, CASES, intake
from .replay import mixed, projection
from physgraph.profiling.flow_linear import file_sha256

ROOT = Path(__file__).resolve().parents[4]


def write(path, obj):
    with NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as f:
        json.dump(obj,f,allow_nan=False,indent=2)
    Path(f.name).replace(path)


def identity(hw, records):
    h = hashlib.sha256()
    for p in sorted((ROOT/"src"/"physgraph").rglob("*.py")):
        h.update(p.relative_to(ROOT).as_posix().encode())
        h.update(bytes.fromhex(file_sha256(p)))
    rev = subprocess.run(["git","-C",str(ROOT),"rev-parse","HEAD"],capture_output=True,text=True)
    revision = rev.stdout.strip() if rev.returncode == 0 else os.getenv("STAGE3C_REVISION","archive")
    fixed = {k:v for k,v in hw.items() if k not in ("vram_free","scratch_free","probe_context_and_smoke_s")}
    return dict(source_tree=h.hexdigest(),revision=revision,environment=fixed,inputs=records)


def report(out):
    files = sorted(out.glob("*.json"))
    rows = []
    for p in files:
        d = json.loads(p.read_text())
        if "experiment" in d:
            rows.append(f"| {d['experiment']} | {d['backend']} | {d['status']} | {p.name} |")
    message = "\n".join(["# Stage 3C execution record","",
        "Each receipt identifies its input, implementation, allocation, timings and scientific checks.","",
        "| Experiment | Backend | Outcome | Receipt |","|---|---|---|---|",*rows,"",
        "Timings cover frozen component replay. Whole-timestep and autonomous promotion require separate evidence."])
    (out/"RUN_REPORT.md").write_text(message+"\n")
    dest = out/"PhysGraphNets_Stage3C_Results.zip"
    with NamedTemporaryFile(dir=out,delete=False) as f:
        temp = Path(f.name)
    with zipfile.ZipFile(temp,"w",zipfile.ZIP_DEFLATED) as z:
        for p in [*files,out/"RUN_REPORT.md"]:
            z.write(p,p.name)
    with zipfile.ZipFile(temp) as z:
        if z.testzip() is not None:
            raise IOError("results archive CRC failure")
    temp.replace(dest)
    print(dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["probe","intake","mixed","projection","report"])
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--cache",type=Path,default=Path(".stage3c-cache"))
    parser.add_argument("--stage3a",type=Path)
    parser.add_argument("--stage3b",type=Path)
    parser.add_argument("--backend",choices=["cpu","cuda"],default="cpu")
    parser.add_argument("--fresh",action="store_true",help="make a new timed receipt")
    args = parser.parse_args()
    out = args.out
    out.mkdir(exist_ok=True,parents=True)
    if args.action == "report":
        return report(out)
    if args.action == "intake":
        if not args.stage3a or not args.stage3b:
            parser.error("intake requires --stage3a and --stage3b")
        record = intake(args.stage3a,args.stage3b,args.cache)
        write(out/"intake.json",record)
        print("Verified",record["verified_records"],"analysis files and both mixed fixtures")
        return
    hw = probe()
    write(out/"allocation.json",hw)
    if args.action == "probe":
        print(json.dumps(hw,indent=2))
        return
    record = json.loads((out/"intake.json").read_text())
    if (record["stage3a"],record["stage3b"]) != (A_SHA,B_SHA):
        raise ValueError("intake record mismatch")
    for name,expected in record["files"].items():
        if file_sha256(args.cache/name) != expected:
            raise ValueError(f"cached fixture mismatch: {name}")
    who = identity(hw,record)
    digest = hashlib.sha256(json.dumps(who,sort_keys=True).encode()).hexdigest()
    gpu = args.backend == "cuda"
    tasks = CASES if args.action=="mixed" else ("projection",)
    for task in tasks:
        prefix = f"{task}-{args.backend}-{digest[:16]}-"
        def passed(path):
            d = json.loads(path.read_text())
            return d["status"]=="passed" and d["identity"]==digest
        if not args.fresh and any(passed(p) for p in out.glob(prefix+"*.json")):
            print("Reused",task,args.backend)
            continue
        started = perf_counter()
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        receipt = dict(experiment=task,backend=args.backend,identity=digest,provenance=who,command=sys.argv[1:])
        try:
            if gpu and not hw["gpu_ready"]:
                receipt.update(status="blocked",reason=hw["gpu_reason"])
            elif gpu and not any(passed(p) for p in out.glob(f"{task}-cpu-{digest[:16]}-*.json")):
                receipt.update(status="blocked",reason="run and pass the matching CPU control first")
            else:
                with DeviceMemory(gpu) as memory:
                    result = projection(args.cache,gpu) if task=="projection" else mixed(args.cache,task,gpu)
                receipt["sampled_peak_whole_device_bytes"] = memory.peak
                receipt.update(status="passed" if result["passed"] else "failed",result=result)
        except Exception as exc:
            receipt.update(status="failed",reason=f"{type(exc).__name__}: {exc}")
        receipt.update(elapsed_s=perf_counter()-started,process_high_water_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
        if gpu and hw["gpu_ready"]:
            import cupy
            receipt["device_pool_reserved_at_end_bytes"] = cupy.get_default_memory_pool().total_bytes()
        write(out/(prefix+stamp+".json"),receipt)
        print(task,args.backend,receipt["status"],receipt.get("reason",""),flush=True)
    # Capsules for a failed/unavailable candidate are also valuable outputs.
    report(out)


if __name__ == "__main__":
    main()
