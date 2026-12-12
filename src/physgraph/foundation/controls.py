"""Run conditional geometry and analysis tasks using the same CPU worker."""
from argparse import ArgumentParser
from pathlib import Path
from .selective import prepare
from .budget import audit, launch, measured
from .records import publish


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('task',choices=('prepare','preflight','pilot','run','measure-pilot','measure-full','compare'))
    parser.add_argument('arm',choices=['W','B'])
    parser.add_argument('--work',type=Path,default=Path('outputs'))
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--baseline',type=Path,default=Path('docs/numerical-foundation-phase-a-b'))
    parser.add_argument('--job')
    parser.add_argument('--until',type=int,default=6400)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    spec = Path('configs/teacher/ellipse-lift.json')
    if args.task=='prepare':
        prepare(args.work,spec,args.out,args.arm)
    elif args.task=='compare':
        from .control_scores import evaluate
        evaluate(args.work,args.arm,spec,args.baseline,args.out)
    elif args.task=='preflight':
        decision=audit(args.work,args.arm)
        print(decision['status'],decision['guards'],decision['environment']['memory_KiB'])
        publish(args.out/('preflight-'+args.arm+'.json'),decision)
    elif args.task in ('pilot','run'):
        pilot = args.task=='pilot'
        launch(args.work,args.arm,args.job,'pilot' if pilot else 'full',64 if pilot else args.until)
    else:
        measured(args.work,args.arm,args.out,completed=args.task=='measure-full')


if __name__=='__main__':
    main()
