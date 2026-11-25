#!/usr/bin/env python3
"""Run the pinned manufactured CPU Boussinesq study."""
import argparse

from physgraph.experiments.boussinesq import run_boussinesq_study


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    manifest = run_boussinesq_study(args.config, args.output)
    status = manifest['metrics']['status']
    print(f'Boussinesq study {status}. Manifest at {args.output}/manifest.json')
    return int(status != 'pass')


if __name__ == '__main__':
    raise SystemExit(main())
