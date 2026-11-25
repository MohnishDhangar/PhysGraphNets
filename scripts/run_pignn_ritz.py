"""Run the development-only weak projected operator experiment."""
import argparse

from physgraph.experiments.pignn_ritz import run

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('config','archive','output'):
        parser.add_argument('--'+name,required=True)
    args = parser.parse_args()
    print(run(args.config,args.archive,args.output)['elapsed_seconds'])
