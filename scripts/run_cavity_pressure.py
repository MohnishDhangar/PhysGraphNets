#!/usr/bin/env python3
"""Diagnose archived cavity pressure fields or run the frozen development study."""
import argparse

from physgraph.experiments.cavity_pressure import diagnose_cavity_pressure, run_cavity_pressure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('diagnose', 'develop'))
    parser.add_argument('--config', required=True)
    parser.add_argument('--prior', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    if args.mode == 'diagnose':
        report = diagnose_cavity_pressure(args.prior, args.config, args.output)
    else:
        report = run_cavity_pressure(args.config, args.prior, args.output)
    status = report['metrics']['status']
    print(f'{status}. Evidence at {args.output}/manifest.json')
    return int(status == 'development_failed')


if __name__ == '__main__':
    raise SystemExit(main())
