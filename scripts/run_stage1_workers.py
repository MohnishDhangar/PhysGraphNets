"""Run a JSON-described group of CPU workers under Linux resource admission."""
import argparse
import json
from pathlib import Path

from physgraph.profiling.stage1_workers import run


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    raise SystemExit(0 if run(json.loads(args.config.read_text()), args.output.resolve()) else 1)
