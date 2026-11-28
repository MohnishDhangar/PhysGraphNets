"""Replay a checksummed prepared-cylinder case from a frozen protocol."""
import argparse
from pathlib import Path

from physgraph.experiments.cylinder_split import run_prepared_protocol


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--variant', required=True)
    parser.add_argument('--trajectory', type=int, required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    report = run_prepared_protocol(config=args.config, variant=args.variant, trajectory=args.trajectory,
                                   output=args.output, resume=args.resume)
    print(report['metrics']['status'])
    return int(report['metrics']['status'].startswith('failed'))


if __name__ == '__main__':
    raise SystemExit(main())
