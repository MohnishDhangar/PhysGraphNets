#!/usr/bin/env python3
"""Generate paired cavity fields and run the pinned graph benchmark."""
import argparse

from physgraph.experiments.cavity_learning import run_cavity_learning


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    report = run_cavity_learning(args.config, args.output)
    status = report['metrics']['status']
    print(f'{status}. Evidence at {args.output}/manifest.json')
    return int(status != 'development_pass')


if __name__ == '__main__':
    raise SystemExit(main())
