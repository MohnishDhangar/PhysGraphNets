"""Command line for the bounded CPU flow surrogate comparison."""
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--archive-root", type=Path, required=True)
    parser.add_argument("--fixture-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true", required=True)
    args = parser.parse_args()
    from physgraph.experiments.flow_pignn_dev import run_flow_pignn_dev
    result = run_flow_pignn_dev(args.config, args.archive_root, args.fixture_root, args.output)
    print(args.output/"manifest.json")
    return int(any(row["status"] != "completed" for row in result["metrics"]["attempts"]))


if __name__ == "__main__":
    raise SystemExit(main())
