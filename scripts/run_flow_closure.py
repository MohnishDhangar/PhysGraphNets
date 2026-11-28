"""Fit and evaluate one coarse momentum graph correction on CPU."""
import argparse
import json
from pathlib import Path

from physgraph.experiments.flow_closure import run_momentum_development
from physgraph.profiling.flow_linear import file_sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    report = run_momentum_development(cfg, output=args.output, config_sha256=file_sha256(args.config))
    print(report['metrics']['status'])
    print(report['metrics']['gate'])
    return int(report['metrics']['status'] != 'development_passed')


if __name__ == '__main__':
    raise SystemExit(main())
