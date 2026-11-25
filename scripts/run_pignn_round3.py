"""Run a bounded development-only scalar ceiling arm."""
import argparse

from physgraph.experiments.pignn_round3_ceiling import run_ceiling

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('config','archive','output','integrity'):
        parser.add_argument('--'+name,required=True)
    parser.add_argument('--arm',choices=('L0','L2'),required=True)
    parser.add_argument('--pool-size',type=int,choices=(10,100),default=10)
    parser.add_argument('--target',type=int)
    args = parser.parse_args()
    print(run_ceiling(args.config,args.archive,args.output,args.integrity,args.arm,
                      pool_size=args.pool_size,target=args.target)['elapsed_seconds'])
