"""Run archive parity or the pinned scalar CPU benchmark."""
import argparse
import json

from physgraph.experiments.pignn_ritz_cpu_benchmark import run, worker

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='stage',required=True)
    for name in ('parity','benchmark'):
        stage = commands.add_parser(name)
        for field in ('config','archive','qualification','output'):
            stage.add_argument('--'+field,required=True)
        if name=='benchmark':
            stage.add_argument('--parity-manifest',required=True)
    isolated = commands.add_parser('worker')
    isolated.add_argument('--plan',required=True)
    isolated.add_argument('--output',required=True)
    isolated.add_argument('--method',choices=('fem','ritz'),required=True)
    isolated.add_argument('--scenario',choices=('cold','prepared'),required=True)
    args = parser.parse_args()
    if args.stage=='worker':
        worker(args.plan,args.output,args.method,args.scenario)
    elif args.stage=='parity':
        from physgraph.experiments.pignn_ritz_public import parity
        result = parity(args.config,args.archive,args.qualification,args.output)
        print(result['metrics']['status'],json.dumps(result['metrics']['maximum_differences']))
    else:
        print(run(args.config,args.archive,args.qualification,args.parity_manifest,args.output)['metrics']['status'])
