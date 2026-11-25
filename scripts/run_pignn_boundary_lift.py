"""Run the scalar PIGNN boundary-shift audit and matched development experiment."""
import argparse

from physgraph.experiments.pignn_boundary_lift import run

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('config','archive','round3','output'):
        parser.add_argument('--'+name,required=True)
    args = parser.parse_args()
    print(run(args.config,args.archive,args.round3,args.output)['elapsed_seconds'])
