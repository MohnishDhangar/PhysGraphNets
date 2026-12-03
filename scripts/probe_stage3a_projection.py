"""Run an isolated consistent-mass projection comparison worker."""
import argparse
from pathlib import Path

from physgraph.experiments.stage3a_projection import probe, replay


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--level',type=int)
    source.add_argument('--request',type=Path)
    parser.add_argument('--method',choices=('direct','iterative'),required=True)
    args = parser.parse_args()
    if args.request is None:
        probe(args.level,args.method,args.output)
    else:
        replay(args.request,args.output,args.method)
