#!/usr/bin/env python3
"""Run the thermal CPU pilot or the predeclared refinement study."""
import argparse

from physgraph.experiments.thermal import run_thermal_study


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--pilot', action='store_true')
    args = parser.parse_args()
    manifest = run_thermal_study(args.config, args.output, pilot=args.pilot)
    status = manifest['metrics']['status']
    print(f'Thermal study {status}. Manifest at {args.output}/manifest.json')
    return int(status == 'failed')


if __name__ == '__main__':
    raise SystemExit(main())
