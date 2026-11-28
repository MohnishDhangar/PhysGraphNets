"""Score the pinned spatial, temporal and independent DFG comparisons."""
import argparse

from physgraph.profiling.audit_prepared_flow import score_prepared_study


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--directory', required=True)
    parser.add_argument('--independent-audit')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    report = score_prepared_study(protocol_path=args.config, directory=args.directory,
                                  independent_audit=args.independent_audit, output=args.output)
    print(report['metrics']['checks'])
    return int(report['metrics']['status'] != 'qualified')


if __name__ == '__main__':
    raise SystemExit(main())
