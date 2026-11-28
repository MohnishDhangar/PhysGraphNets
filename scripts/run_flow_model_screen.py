"""Benchmark local graph adaptations on a common archived DFG test mesh."""
import argparse

from physgraph.experiments.flow_model_screen import run_flow_model_screen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--archive-root', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--numerical-followup', action='store_true')
    args = parser.parse_args()
    report = run_flow_model_screen(protocol=args.config,archive_root=args.archive_root,output=args.output,
                                   numerical_followup=args.numerical_followup)
    for mode, row in report['metrics']['ranking'].items():
        print(mode, row.get('median_seconds'), row['accuracy_passed'])
    print('Fastest accurate:', report['metrics']['fastest_accurate'])
    print('Advanced:', report['metrics']['advanced'])


if __name__ == '__main__':
    main()
