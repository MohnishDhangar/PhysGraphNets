"""Save raw Ritz predictions for one manufactured demo case."""
import argparse
import json

from physgraph.experiments.pignn_ritz_public import demo

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('config','checkpoint','sha256','output'):
        parser.add_argument('--'+name,required=True)
    parser.add_argument('--reference',action='store_true')
    args = parser.parse_args()
    print(json.dumps(demo(args.config,args.checkpoint,args.sha256,args.output,args.reference)['metrics'],indent=2))
