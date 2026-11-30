"""Reproduce phase summaries and figures from a retained memory-probe receipt."""
from argparse import ArgumentParser
from pathlib import Path

from physgraph.experiments.flow_m4_startup_analysis import analyze


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--measurement", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    analyze(args.measurement,args.output)
