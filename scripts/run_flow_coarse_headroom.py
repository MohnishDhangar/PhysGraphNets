"""Compare native reconstruction latency before committing to closure training."""
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--archive-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    from physgraph.experiments.flow_coarse_headroom import run_coarse_headroom
    result = run_coarse_headroom(args.config, args.archive_root, args.output)
    print(result["metrics"]["gate"])
    return int(any(row["status"] != "completed" for row in result["metrics"]["attempts"]))


if __name__ == "__main__":
    raise SystemExit(main())
