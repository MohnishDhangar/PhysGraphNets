"""Benchmark prepared CPU flow solvers from an immutable BDF2 seed fixture."""
import argparse

from physgraph.profiling.prepared_flow import PREPARED_MODES, benchmark_prepared_flow


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--repeats', type=int, default=2)
    parser.add_argument('--modes', nargs='+', choices=PREPARED_MODES, default=('ipcs', 'bdf2-schur'))
    args = parser.parse_args()
    attempts = benchmark_prepared_flow(seed=args.seed, output=args.output, repeats=args.repeats, modes=args.modes)
    for row in attempts:
        print(row['mode'], row['status'], row.get('online_elapsed_s', row.get('reason')))
    return int(any(row['status'] == 'failed' for row in attempts))


if __name__ == '__main__':
    raise SystemExit(main())
