"""Run conditional geometry and analysis tasks using the same CPU worker."""
from argparse import ArgumentParser
from pathlib import Path
from .selective import prepare
from .records import require


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('task',choices=('prepare',))
    parser.add_argument('arm',choices=['W','B'])
    parser.add_argument('--work',type=Path,default=Path('outputs'))
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    spec = Path('configs/teacher/ellipse-lift.json')
    if args.task=='prepare':
        prepare(args.work,spec,args.out,args.arm)


if __name__=='__main__':
    main()
