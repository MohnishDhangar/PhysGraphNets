"""Run from a checkout with python -m physgraph.teacher."""
import argparse
from pathlib import Path
from .case import Channel
from .delivery import UserDelivery
from .mesh import generate
from .trajectory import run


def main():
    parser=argparse.ArgumentParser()
    sub=parser.add_subparsers(dest='action',required=True)
    gen=sub.add_parser('mesh')
    gen.add_argument('layout')
    solve=sub.add_parser('solve')
    solve.add_argument('--delivery',choices=['research','user'],default='research')
    solve.add_argument('--dt',type=float)
    solve.add_argument('--arm',choices=['N1','Nstar'])
    solve.add_argument('--last',type=int)
    solve.add_argument('--parent',type=Path)
    solve.add_argument('--start',type=int,default=0)
    for s in [gen,solve]:
        s.add_argument('case',type=Path)
        if s is solve: s.add_argument('mesh',type=Path)
        s.add_argument('out',type=Path)
    args=parser.parse_args()
    if args.action=='mesh':
        print(generate(Channel(args.case),args.layout,args.out))
    else:
        print(run(Channel(args.case,dt=args.dt,arm=args.arm),args.mesh,args.out,
                  last=args.last,start=args.start,parent=args.parent,
                  delivery=UserDelivery() if args.delivery=='user' else None))


if __name__=='__main__':
    main()
