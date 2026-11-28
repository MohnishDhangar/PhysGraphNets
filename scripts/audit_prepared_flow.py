"""Audit committed prepared DFG times, metrics and optional same-mesh FEM fields."""
import argparse

from physgraph.profiling.audit_prepared_flow import audit_prepared_flow


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--reference')
    parser.add_argument('--stride', type=int, default=160)
    args = parser.parse_args()
    report = audit_prepared_flow(directory=args.archive, output=args.output,
                                 reference=args.reference, stride=args.stride)
    print(report['metrics']['status'])


if __name__ == '__main__':
    main()
