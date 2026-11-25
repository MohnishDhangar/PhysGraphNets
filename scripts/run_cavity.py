#!/usr/bin/env python3
"""Run the checksummed CPU side-heated cavity benchmark."""
import argparse

from physgraph.experiments.cavity import run_cavity_study


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    result = run_cavity_study(args.config, args.output)
    status = result['metrics']['status']
    print(f'Cavity qualification {status}. Manifest at {args.output}/manifest.json')
    return int(status != 'pass')


if __name__ == '__main__':
    raise SystemExit(main())
