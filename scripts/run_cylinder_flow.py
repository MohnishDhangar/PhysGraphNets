"""Run a DFG 2D-3 cylinder trajectory and preserve all acceptance results."""
import argparse
from physgraph.experiments.cylinder_flow import run_cylinder_flow
from physgraph.experiments.cylinder_stream import run_streamed_cylinder


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True)
    parser.add_argument('--level',type=int,default=4)
    parser.add_argument('--dt',type=float,default=.02)
    parser.add_argument('--final-time',type=float,default=8.)
    parser.add_argument('--fenicsx',action='store_true')
    parser.add_argument('--linear-backend',choices=('scipy','mumps','rocm_gmres','cpu_cached','rocm_cached'),default='scipy')
    parser.add_argument('--scheme', choices=('bdf2', 'ipcs', 'ipcs-cholesky', 'ipcs-oseen', 'ipcs-oseen-cholesky', 'ipcs-oseen-lagged', 'ipcs-oseen-scalar', 'bdf2-schur'), default='bdf2')
    parser.add_argument('--chunk-steps', type=int)
    parser.add_argument('--resume', action='store_true')
    args=parser.parse_args()
    if args.resume and args.chunk_steps is None:
        parser.error('--resume requires --chunk-steps')
    if args.scheme != 'bdf2':
        if args.fenicsx or args.linear_backend != 'scipy':
            parser.error('prepared schemes select PETSc CPU and have separate verification protocols')
        from physgraph.experiments.cylinder_split import run_split_cylinder
        report = run_split_cylinder(output=args.output, level=args.level, dt=args.dt,
                                    final_time=args.final_time, chunk_steps=args.chunk_steps or 32,
                                    resume=args.resume, monolithic=args.scheme == 'bdf2-schur',
                                    direct=args.scheme.endswith(('cholesky', 'lagged', 'scalar')), oseen='oseen' in args.scheme,
                                    lagged_factor=args.scheme.endswith(('lagged', 'scalar')),
                                    scalar_momentum=args.scheme.endswith('scalar'))
        print(report['metrics']['status'])
        return int(report['metrics']['status'].startswith('failed'))
    runner = run_cylinder_flow if args.chunk_steps is None else run_streamed_cylinder
    streaming = {} if args.chunk_steps is None else dict(chunk_steps=args.chunk_steps, resume=args.resume)
    report=runner(output=args.output,level=args.level,dt=args.dt,
        final_time=args.final_time,external=args.fenicsx,linear_backend=args.linear_backend, **streaming)
    metrics=report['metrics']
    print(metrics['status'])
    print({k:v for k,v in metrics['history'].items() if k!='rows'})
    print(metrics['published'])
    return 1 if metrics['status'].startswith('failed') else 0


if __name__=='__main__':
    raise SystemExit(main())
