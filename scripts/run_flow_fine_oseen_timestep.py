"""Run the bounded autonomous fine Oseen timestep check."""
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config","archive-root","baseline-dir","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    args = parser.parse_args()
    from physgraph.experiments.flow_fine_oseen_timestep import run_fine_oseen_timestep

    report = run_fine_oseen_timestep(args.config,args.archive_root,args.baseline_dir,args.output)
    print(report["metrics"]["status"])
    return int(report["metrics"]["status"]!="timestep_check_complete")


if __name__ == "__main__":
    raise SystemExit(main())
