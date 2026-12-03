"""Run a bounded independent NGSolve DFG request."""
import argparse
import json
from pathlib import Path

from physgraph.experiments.stage1_ngsolve import run


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('spec', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    run(json.loads(args.spec.read_text()), args.output)
