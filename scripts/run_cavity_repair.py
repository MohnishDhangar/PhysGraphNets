#!/usr/bin/env python3
"""Compare matched corrections on already trained cavity checkpoints."""
import argparse

from physgraph.experiments.cavity_repair import run_cavity_repair


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--prior', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    report = run_cavity_repair(args.config, args.prior, args.output)
    status = report['metrics']['status']
    print(f'{status}. Evidence at {args.output}/manifest.json')
    return int(status != 'development_pass')


if __name__ == '__main__':
    raise SystemExit(main())
