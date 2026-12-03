"""Run one Stage 3A bounded DFG job or reproducibility check."""
import argparse
import json
import sys
from pathlib import Path

from physgraph.experiments.stage3a import (
    BASE, compare_requests, dfg, launch, physical_cpus, prepare_wake, score, trajectory_group,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    seed = commands.add_parser('seed')
    seed.add_argument('reference', type=Path)
    seed.add_argument('output', type=Path)
    assess = commands.add_parser('score')
    for name in ('request', 'reference', 'output'):
        assess.add_argument(name, type=Path)
    assess.add_argument('--projected', action='store_true')
    compare = commands.add_parser('compare')
    for name in ('candidate','control','output'):
        compare.add_argument(name, type=Path)
    compare.add_argument('--projected', action='store_true')
    compare.add_argument('--coefficient-only', action='store_true')
    job = commands.add_parser('job')
    job.add_argument('output', type=Path)
    job.add_argument('name')
    job.add_argument('spec', type=Path)
    job.add_argument('--cores', type=int, choices=(1,2,4,6), required=True)
    job.add_argument('--cap', type=int, required=True)
    job.add_argument('--seconds', type=int, required=True)
    job.add_argument('--disk', type=int, required=True)
    job.add_argument('--mode', choices=('integrated','integration','setup'), default='integration')
    post = commands.add_parser('post')
    for name in ('output','spec','request'):
        post.add_argument(name,type=Path)
    post.add_argument('name')
    post.add_argument('--cap',type=int,required=True)
    post.add_argument('--seconds',type=int,required=True)
    post.add_argument('--disk',type=int,required=True)
    batch = commands.add_parser('group')
    batch.add_argument('output',type=Path)
    batch.add_argument('name')
    for name in ('workers','threads','cap','seconds','disk','level','last'):
        batch.add_argument('--'+name,type=int,required=True)
    args = parser.parse_args()
    if args.action == 'seed':
        prepare_wake(args.reference.resolve(), args.output.resolve())
    elif args.action == 'score':
        score(args.request.resolve(), args.reference.resolve(), args.output.resolve(), projected=args.projected)
    elif args.action == 'compare':
        compare_requests(args.candidate,args.control,args.output,projected=args.projected,
                         coefficient_only=args.coefficient_only)
    elif args.action == 'group':
        parameters = vars(args).copy()
        parameters.pop('action')
        parameters['output'] = args.output.resolve()
        return trajectory_group(**parameters)
    elif args.action == 'post':
        request = args.request.resolve()
        command = [sys.executable,BASE/'scripts/run_stage1_dfg.py','postprocess',args.spec.resolve(),request]
        return launch(args.output.resolve(),args.name,[(physical_cpus()[:1],1,command)],
                      cap=args.cap,seconds=args.seconds,disk=args.disk,external=(request,))
    else:
        cores = physical_cpus()
        if args.cores > len(cores):
            parser.error('requested cores exceed physical affinity')
        return dfg(args.output.resolve(), args.name, json.loads(args.spec.read_text()),
                   cores[:args.cores], cap=args.cap, seconds=args.seconds, disk=args.disk, mode=args.mode)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
