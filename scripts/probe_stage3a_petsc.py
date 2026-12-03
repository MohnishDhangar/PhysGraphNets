"""Run the mixed DFG PETSc backend capability and true-residual probe."""
import argparse
from pathlib import Path
import sys

from physgraph.experiments.stage3a_petsc import check


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('fixtures',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--backend',choices=('cpu','hip','cuda','kokkos'),required=True)
    parser.add_argument('--repeats',type=int,default=25)
    args, petsc_args = parser.parse_known_args()
    if args.repeats < 1:
        parser.error('repeats must be positive')
    import petsc4py

    petsc4py.init([sys.argv[0], *petsc_args])
    raise SystemExit(0 if check(**vars(args)) else 1)
