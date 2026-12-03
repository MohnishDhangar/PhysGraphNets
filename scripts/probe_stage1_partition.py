"""Verify mesh, DOF and force ownership before attempting distributed CFD."""
import argparse
import json

from mpi4py import MPI

from physgraph.verification.dfg_partition import probe


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--level', type=int, default=4)
    args = parser.parse_args()
    outcome = probe(args.level)
    if MPI.COMM_WORLD.rank == 0:
        print(json.dumps(outcome, indent=2))
