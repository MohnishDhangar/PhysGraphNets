"""Run the bounded fixed-budget DFG mesh grading screen."""
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "archive-root", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    from physgraph.experiments.flow_graded_coarse import run_graded_coarse

    report = run_graded_coarse(args.config,args.archive_root,args.output)
    print(report["metrics"]["status"])
    return int(report["metrics"]["status"]!="screen_complete")


if __name__ == "__main__":
    raise SystemExit(main())
