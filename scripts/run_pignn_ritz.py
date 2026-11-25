"""Run the development-only weak projected operator experiment."""
import argparse

from physgraph.experiments.pignn_ritz import run
from physgraph.experiments.pignn_ritz_replay import replay

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('config','archive','output'):
        parser.add_argument('--'+name,required=True)
    parser.add_argument('--checkpoints',nargs='+',help='Replay selected checkpoints from these development manifests')
    args = parser.parse_args()
    if args.checkpoints:
        result = replay(args.config,args.archive,args.output,args.checkpoints)
    else:
        result = run(args.config,args.archive,args.output)
    print(result['elapsed_seconds'])
