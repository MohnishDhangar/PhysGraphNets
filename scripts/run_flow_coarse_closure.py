"""Fit one bounded coarse closure after the native latency preflight."""
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "preflight", "archive-root", "fixture-root", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    from physgraph.experiments.flow_coarse_closure import run_coarse_closure
    result = run_coarse_closure(args.config, args.preflight, args.archive_root, args.fixture_root, args.output)
    print(result["metrics"]["status"])
    return int(result["metrics"]["status"] not in ("fit_skipped_insufficient_headroom", "bounded_screen_complete"))


if __name__ == "__main__":
    raise SystemExit(main())
