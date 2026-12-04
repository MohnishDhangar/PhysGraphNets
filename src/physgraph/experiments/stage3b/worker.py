"""Numerical subprocess entry points. The original NGSolve producer is hash pinned."""
from dataclasses import asdict
import hashlib
import importlib.util
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np

from physgraph.experiments.flow_reference import mesh_fingerprint
from physgraph.experiments.stage1_dfg import geometry, integrate, postprocess
from physgraph.experiments.stage3a_airfoil import advance, load_mesh
from physgraph.fem.stokes import taylor_hood_space
from physgraph.io.flow_archive import _load, _save

from .airfoil import AirfoilDiagnostics, sign_control, stationarity
from .geometry import refine, reflect_airfoil, signed_areas
from .scoring import LIMITS, against_archive, clock_ns, outlet, spool_frames
from .seals import digest, publish, read, seal_checkpoint, verify_checkpoint

SOURCE=Path(__file__).resolve().parents[4]
NG_REV='ebb92db825fe3554f1beed4d9545e0ad9b2bfe23'
NG_HASH='8bdbc9760ac5edd90cebe317be70f8afd99900c88d6cf1f11055ab23df7b49ea'


def version(family):
    import scipy
    result=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__)
    if family=='ng':
        import ngsolve as ng
        from ngsolve import config
        available=bool(config.USE_UMFPACK)
        if not available or ng.__version__!='6.2.2608':
            raise ValueError('producer requires the pinned NGSolve UMFPACK build')
        return result|dict(ngsolve=ng.__version__,umfpack=available)
    import dolfinx
    from mpi4py import MPI
    from petsc4py import PETSc
    if (np.dtype(PETSc.ScalarType)!=np.float64 or not PETSc.Sys.hasExternalPackage('mumps')
            or dolfinx.__version__!='0.10.0' or PETSc.Sys.getVersion()!=(3,25,6)
            or 'MPICH Version:      5.0.1' not in MPI.Get_library_version()):
        raise ValueError('requires pinned DOLFINx, FP64 PETSc/MUMPS and MPICH')
    return result|dict(dolfinx=dolfinx.__version__,petsc=list(PETSc.Sys.getVersion()),
                       petsc_index=str(np.dtype(PETSc.IntType)),mpi=MPI.Get_library_version(),mumps=True)


def setup(job):
    family=job['family']
    settings=job['settings']
    dt=settings['dt']
    source=subprocess.check_output(['git','-C',SOURCE,'rev-parse','HEAD'],text=True).strip()
    tree=subprocess.check_output(['git','-C',SOURCE,'rev-parse','HEAD^{tree}'],text=True).strip()
    if subprocess.check_output(['git','-C',SOURCE,'diff','HEAD','--','src'],text=True):
        raise ValueError('campaign requires committed numerical source')
    if family=='airfoil':
        angle=settings['angle']
        mesh=load_mesh(Path(job['meshes']),angle)
        if settings.get('reflected'):
            if angle!=0:
                raise ValueError('reflection control is defined for zero incidence')
            mesh=reflect_airfoil(mesh)
        if not 0 <= settings.get('refinements',0) <= 2:
            raise ValueError('airfoil maximum two nested refinements')
        for _ in range(settings.get('refinements',0)):
            mesh=refine(mesh)
        space=taylor_hood_space(mesh)
        physical=dict(case='naca0012/graded-stage2',angle=angle,density=1.,viscosity=.001,
                      ramp=4.,freestream=1.,chord=1.,incidence='clockwise',quarter_chord='rotated (-.25,0)')
        estimators=['airfoil-symmetric-stress/v1','airfoil-wall-shear-diagnostic/v1']
    else:
        grid=geometry(settings|dict(last=job['last']))
        mesh,space=grid.mesh,grid.space
        physical=asdict(grid.case)|dict(density=1.)
        physical['center']=list(physical['center'])
        estimators=['dfg-boundary-conormal/v1','outlet-kinetic-transport/v1']
    area=signed_areas(mesh)
    dofs=hashlib.sha256(space.points.tobytes()+space.cells.tobytes()+mesh.triangles.tobytes()).hexdigest()
    contract=dict(schema=1,family=family,configuration=settings,physical=physical,
              mesh_sha256=mesh_fingerprint(mesh),dof_map_sha256=dofs, mesh_cells=len(area),
              minimum_cell_area=float(area.min()),velocity_nodes=len(space.points),
              pressure_nodes=len(mesh.nodes),basis='Taylor-Hood affine P2/P1',
              dt_ns=clock_ns(dt),pressure_datum='natural Laplacian conormal',
              pressure_at_rest='unavailable',integrator='BE startup then constant-step BDF2',
              nonlinear_policy='pinned producer and declared arm',precision='little-endian float64',
              initial_state='rest',outlet='natural zero Laplacian traction',
              states='accepted u,p and u at preceding integer time',force_estimators=estimators,
              output='dense solved states',revision=source,source_tree=tree,wrapper_sha256=digest(Path(__file__)),
              ng_producer=NG_REV if family=='ng' else None,
              frozen_reference_sha256=job.get('reference_sha256'))
    return contract,space


def parent(job,contract):
    history=job.get('history')
    if not history:
        if job['start']:
            raise ValueError('positive start requires verified history')
        return None
    path=Path(history)
    note=dict(step=job['start'],checkpoint_sha256=digest(path))
    if job.get('seed'):
        entry=job['seed']
        if any(note[k]!=entry[k] for k in note) or job['family']!=entry['family'] or job['settings']!=entry['settings']:
            raise ValueError('pinned seed is incompatible')
        note.update(pinned_seed=entry['id'])
    else:
        note['seal_sha256']=digest(path.with_suffix('.seal.json'))
        verify_checkpoint(path,job['start'],contract)
    saved=_load(path)
    if job['family']=='ng':
        import json
        ng=json.loads(str(saved['contract']))
        if (ng['source_sha256']!=NG_HASH or ng['backend'] is not None or ng['threads']!=1
                or ng['ngsolve_version']!='6.2.2608' or ng['completed_step']!=job['start']
                or ng['mesh_sha256']!=contract['mesh_sha256'] or clock_ns(ng['dt'])!=contract['dt_ns']
                or ng['arm']!='full_newton'):
            raise ValueError('NGSolve producer history differs')
        arrays={'state':(2*contract['velocity_nodes']+contract['pressure_nodes'],),
                'previous':(2*contract['velocity_nodes'],),'older':(2*contract['velocity_nodes'],)}
        if not np.array_equal(saved['previous'],saved['state'][:2*contract['velocity_nodes']]):
            raise ValueError('NGSolve mixed state and current velocity disagree')
    else:
        if (int(saved['step'])!=job['start'] or clock_ns(float(saved['dt']))!=contract['dt_ns']
                or str(saved['arm'])!=job['settings']['arm'] or str(saved['mesh_sha256'])!=contract['mesh_sha256']):
            raise ValueError('incompatible canonical checkpoint')
        arrays={'velocity':(contract['velocity_nodes'],2),'older':(contract['velocity_nodes'],2),
                'pressure':(contract['pressure_nodes'],)}
    for name,shape in arrays.items():
        if saved[name].dtype!=np.float64 or saved[name].shape!=shape or not np.isfinite(saved[name]).all():
            raise ValueError(f'invalid {name} checkpoint field')
    return note


def solve(job,root):
    begun=time.monotonic()
    contract,space=setup(job)
    environment=version(job['family'])
    ancestry=parent(job,contract)
    publish(root/'run_contract.json',contract)
    publish(root/'parent.json',ancestry)
    publish(root/'solver_environment.json',environment)
    request=root/'request'
    interval=job['checkpoint_every']
    start,last=job['start'],job['last']
    def checkpoint(path,step):
        seal_checkpoint(path,step,contract,ancestry)
        if job.get('interrupt_at')==step:
            os._exit(75)  # Simulate loss of the solver process after a durable accepted state.

    family=job['family']
    spec=job['settings']|dict(start=start,last=last,wall_s=job['wall'])
    if ancestry:
        spec.update(history=job['history'],history_sha256=ancestry['checkpoint_sha256'],history_kind='native')
    if family=='dfg':
        request.mkdir()
        def accepted(solver,row):
            step=solver.step_number
            if step%interval==0 or step==last:
                u,p=solver.fields()
                layout=solver.layout
                path=request/f'checkpoint_{step:06d}.npz'
                _save(path,velocity=u,pressure=p,older=layout.older.x.array.reshape(-1,2)[layout.velocity_to_canonical],
                      mesh_sha256=contract['mesh_sha256'],dt=spec['dt'],arm=spec['arm'],step=step)
                checkpoint(path,step)
            elif job.get('interrupt_at')==step:
                os._exit(75)
        if not integrate(spec,request,deferred=not job.get('integrated',False),step_observer=accepted):
            raise RuntimeError('DFG worker reported incomplete integration')
    elif family=='airfoil':
        advance(Path(job['meshes']),spec['angle'],request,last=last,dt=spec['dt'],
                horizon=job['horizon'], history=job.get('history'),
                history_sha256=ancestry['checkpoint_sha256'] if ancestry else None,
                arm=spec['arm'],checkpoint_every=interval,on_checkpoint=checkpoint,
                diagnostic=AirfoilDiagnostics(spec['angle']),mesh_override=space.mesh)
    else:
        source=Path(job['ng_source'])/'src/physgraph/experiments/stage1_ngsolve.py'
        if digest(source)!=NG_HASH:
            raise ValueError('wrong exact NGSolve producer')
        module_spec=importlib.util.spec_from_file_location('sealed_ngsolve_producer',source)
        module=importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(module)
        def save(path,**payload):
            _save(path,**payload)
            if path.name.startswith('checkpoint_'):
                checkpoint(path,int(path.stem.rsplit('_',1)[1]))
        module._save=save
        module.run(spec|dict(backend=None,threads=1,history_kind='stage1_ngsolve',checkpoint_every=interval),request)
    publish(root/'solve_time.json',dict(wall_s=time.monotonic()-begun))


def finalize(job,root):
    begun=time.monotonic()
    contract=read(root/'run_contract.json')
    ancestry=read(root/'parent.json')
    first,last=job['start']+1,job['last']
    request=root/'request'
    family=job['family']
    native={'velocity':16*contract['velocity_nodes'],'pressure':8*contract['pressure_nodes']}
    kinds=['native','projected'] if family=='dfg' else ['native']
    spools={f'request/{k}/{field}.raw':width for k in kinds for field,width in native.items()}
    for name,width in spools.items():
        if (root/name).stat().st_size != width*(last-first+1):
            raise ValueError(f'torn or incomplete native spool {name}')
    if family=='dfg':
        integration=read(request/'integration.json')
        if integration['summary']['status']!='completed' or integration['summary']['solved_steps']!=last-first+1:
            raise ValueError('partial integration')
        post=integration if job.get('integrated') else read(request/'postprocess.json')
        rows=(post['summary'] if job.get('integrated') else post)['rows']
        if len(rows)!=last-first+1 or any(row['time']!=i*job['settings']['dt']
                                          for i,row in enumerate(rows,first)):
            raise ValueError('projected output time grid mismatch')
        if any(abs(row[k])>bound for row in rows for k,bound in LIMITS.items()):
            raise ValueError('direct output failed a frozen physical gate')
    elif family=='ng':
        rows=read(request/'ngsolve.json')['rows']
    else:
        import json
        rows=[json.loads(line) for line in (request/'steps.jsonl').read_text().splitlines()]
        if read(request/'complete.json')['steps']!=last-first+1:
            raise ValueError('partial airfoil trajectory')
        publish(root/'stationarity.json',stationarity(rows))
    if family!='dfg' and [r['step'] for r in rows]!=list(range(first,last+1)):
        raise ValueError('misaligned solver rows')
    if job.get('reference'):
        grid=geometry(job['settings']|dict(last=last))
        score=against_archive(root,grid,[first,last],Path(job['reference']),job['reference_level'],
                               'projected' if family=='dfg' else 'native')
        publish(root/'score.json',score)
        if not score['historical_ceilings_pass']:
            raise ValueError('same-time reference score failed historical ceilings')
    elif family=='dfg':
        grid=geometry(job['settings']|dict(last=last))
        transport=outlet(grid.space)
        data=[dict(time_ns=t,**transport(u)) for t,u,_ in spool_frames(root,grid,(first,last),'native')]
        publish(root/'outlet.json',data)
    path=request/(f'step_{last:04d}.npz' if family=='airfoil' else f'checkpoint_{last:06d}.npz')
    verify_checkpoint(path,last,contract)
    runtime=read(root/'solve_time.json')['wall_s']
    phases=[read(root/name/'receipt.json')['wall_s'] for name in ('solve','post') if (root/name/'receipt.json').exists()]
    phase_wall=max(runtime,sum(phases))
    calibration=dict(wall_s=phase_wall,score_s=time.monotonic()-begun,
                     seconds_per_step_upper=max(job.get('previous_seconds_per_step',0),
                                                phase_wall/(last-first+1)),
                     solver_environment=read(root/'solver_environment.json'),venue=job['venue'])
    publish(root/"ready.json",dict(first=first,last=last,checkpoint=str(path.relative_to(root)),
                                   spools=spools,calibration=calibration))


def main():
    action=sys.argv[1]
    if action=='versions':
        print(__import__('json').dumps(version(sys.argv[2])))
        return
    job=read(sys.argv[2])
    root=Path(sys.argv[3])
    if action=='solve':
        solve(job,root)
    elif action=='post':
        req=root/'request'
        postprocess(read(req/'integration.json')['spec'],req)
    elif action=='finalize':
        finalize(job,root)
    elif action=='complete-case':
        root.mkdir(parents=True)
        solve(job,root)
        finalize(job,root)
    elif action=='compare':
        from .analysis import compare_worker
        publish(root/'COMPARISON.json',compare_worker(job['comparison'],Path(job['meshes'])))
    elif action=='airfoil-control':
        publish(root/'sign_control.json',sign_control(load_mesh(Path(job['meshes']),0)))
    else:
        raise ValueError('unknown worker action')


if __name__=='__main__':
    main()
