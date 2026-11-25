"""Run a bounded CPU solver-convergence comparison across mesh refinements."""
import argparse
import json
from pathlib import Path

from physgraph.experiments.pignn_solvers import run_solver_scaling


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    result = run_solver_scaling(json.loads(Path(args.config).read_text()), args.output)
    print('Solver scaling status:', result['metrics']['status'])
    print('Cases recorded:', len(result['metrics']['rows']))


if __name__ == '__main__':
    main()
