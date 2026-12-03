"""Audit saved Stage 2 airfoil fields or advance a bounded restartable request."""
import argparse
from pathlib import Path

from physgraph.experiments.stage3a_airfoil import advance, archived_witness


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='mode', required=True)
    audit = sub.add_parser('audit')
    audit.add_argument('stage2',type=Path)
    audit.add_argument('output',type=Path)
    worker = sub.add_parser('advance')
    worker.add_argument('mesh_directory',type=Path)
    worker.add_argument('output',type=Path)
    worker.add_argument('--angle',type=int,choices=(0,8),required=True)
    worker.add_argument('--last',type=int,required=True)
    worker.add_argument('--arm',choices=('N1','Nstar'),default='Nstar')
    worker.add_argument('--history',type=Path)
    worker.add_argument('--history-sha256')
    args = parser.parse_args()
    if args.mode == 'audit':
        archived_witness(args.stage2,args.output)
    else:
        advance(args.mesh_directory,args.angle,args.output,last=args.last,arm=args.arm,
                history=args.history,history_sha256=args.history_sha256)


if __name__ == '__main__':
    main()
