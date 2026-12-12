"""Local and notebook orchestration over the same immutable evidence."""
import argparse
import os
from pathlib import Path
import sys
from time import monotonic

from .assessment import matrix
from .monitor import monitor
from .records import identity,publish,read,require,resources
from .trajectory import configuration,resolve
from .recovery import chain,execute
from .transport import result


def discover(paths):
    roots = {k:[] for k in ('F32-H1','R32-H1')}
    for p in paths:
        config = read(p/'resolved.json')
        job = config.get('job')
        require(job in roots, f'unexpected input {p.name}: {job}')
        print('Input',p.name,job,identity(config),flush=True)
        roots[job].append(p)
    return roots


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task',choices=['validate','run','compare'])
    parser.add_argument('--job',choices=['F32-H1','R32-H1'],default='F32-H1')
    parser.add_argument('--meshes',type=Path,default=Path('inputs'))
    parser.add_argument('--work',type=Path,required=True)
    parser.add_argument('--prior',type=Path,action='append',default=[])
    parser.add_argument('--archive',type=Path)
    parser.add_argument('--seconds',type=int,default=3600)
    parser.add_argument('--until',type=int,default=6400)
    parser.add_argument('--reserve-gb',type=float,default=25)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--export',type=Path,required=True)
    a = parser.parse_args()
    start = monotonic()
    spec = Path('configs/teacher/ellipse-lift.json')
    roots = discover(a.prior)
    a.work.mkdir(parents=True,exist_ok=True)
    if a.task=='compare':
        require(a.archive and all(roots.values()),'need Full and both child histories')
        output = a.work/'comparison'
        matrix(a.archive,a.work,a.meshes,roots,spec,output)
        result(output,a.export)
        return
    if a.task=='validate':
        from petsc4py import PETSc
        import dolfinx
        require(PETSc.Sys.hasExternalPackage('mumps') and PETSc.COMM_WORLD.size==1,'MUMPS unavailable')
        print(dolfinx.__version__,PETSc.Sys.getVersion(),flush=True)
    job = a.job
    mesh = a.meshes/job/'mesh.msh'
    d = resolve(job,mesh,spec)
    config = configuration(d,job)
    job_id = identity(config)
    prior = roots[job]
    require(len(prior)==len(a.prior),'attached checkpoints for a different job, check JOB')
    paths,tip,_,_ = chain(d,config,prior)
    print(dict(job=job,mesh=config['mesh_sha256'],config=job_id,expected_steps=6400,
               last_verified=len(paths)*32,tip=tip,resources=resources()),flush=True)
    if a.task=='validate':
        output = a.work/'validation'
        output.mkdir()
        publish(output/'validation.json',dict(job=job,config=job_id,tip=tip,environment=resources(),
                                             last_verified=len(paths)*32,
                                             sealed=any((p/'complete.json').exists() for p in prior)))
        result(output,a.export)
        return
    require(bool(paths)==a.resume,'choose RESUME according to verified prefix')
    unsealed = len(paths)*32 == a.until == 6400 and not any((p/'complete.json').exists() for p in prior)
    require(len(paths)*32<a.until or unsealed,'already at requested endpoint')
    root = a.work/job
    root.mkdir()
    if unsealed:
        # This is a metadata-only repair after full validation. No factorization worker.
        print(execute(d,job,root,prior=prior,until=a.until,seconds=a.seconds),flush=True)
        result(root,a.export)
        return
    del d
    os.environ['AB_FLOOR_BYTES']=str(int(a.reserve_gb*1e9))
    budget = int(a.seconds-(monotonic()-start))
    require(budget>180,'insufficient session time')
    cmd = [sys.executable,'-u','-m','physgraph.foundation.run',job,str(mesh),str(root),
           '--seconds',str(budget),'--until',str(a.until),'--reserve-gb',str(a.reserve_gb)]
    for p in prior:
        cmd.extend(['--prior',str(p)])
    try:
        monitor(root/'progress.log',cmd)
    finally:
        if (root/'resolved.json').exists():
            result(root,a.export)


if __name__=='__main__':
    main()
