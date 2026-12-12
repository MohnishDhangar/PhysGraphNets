"""Sealed native histories and supplied-mesh solve entry point."""
import hashlib
import json
from pathlib import Path
import resource
from time import perf_counter
import numpy as np
from physgraph.experiments.flow_reference import mesh_fingerprint
from physgraph.experiments.stage3b.seals import digest,publish,read,seal_checkpoint,verify_checkpoint
from physgraph.fem.flow_transfer import field_interpolator
from physgraph.fem.nonlinear_wake import PreparedWakeStep
from physgraph.fem.stokes import taylor_hood_space
from physgraph.io.flow_archive import _load,_save
from .case import identity
from .diagnostics import Diagnostics
from .mesh import read_mesh


class Domain:
    def __init__(self,case,path):
        self.case=case
        self.mesh,quality,poly=read_mesh(case,path)
        self.space=taylor_hood_space(self.mesh)
        self.diag=Diagnostics(self.space,case)
        g=self.mesh.nodes[self.mesh.triangles]
        edges=np.linalg.norm(g-np.roll(g,1,axis=1),axis=2)
        xy=g.mean(axis=1)
        wake=(xy[:,0]>.28)&(xy[:,0]<1)&(abs(xy[:,1]-.2)<.1)
        quality.update(dofs=2*len(self.space.points)+len(self.mesh.nodes),
                       wall_normal_height_m=np.percentile(self.diag.heights,[0,50,100]).tolist(),
                       wake_max_edge_m=np.percentile(edges[wake].max(axis=1),[0,50,100]).tolist(),
                       max_cell_edge_ratio=float((edges.max(axis=1)/edges.min(axis=1)).max()))
        self.quality=quality
        self.keys=dict(case=case.spec['case'],physical=case.physical_id,geometry=case.geometry_id,polygon=poly,
                       mesh=mesh_fingerprint(self.mesh),dof=hashlib.sha256(
                       self.space.points.tobytes()+self.space.cells.tobytes()+self.mesh.triangles.tobytes()).hexdigest())
        self.path=Path(path)
        self.config=dict(dt=case.dt,arm=case.arm,integrator='BE/BDF2',refresh_steps=4,pressure_datum='natural',
                         horizon=case.duration,output_dt=case.cadence,implementation='PreparedWakeStep/v1')
        self.contract=dict(schema=1,**self.keys,solver=identity(self.config),configuration=self.config,
                           kind='evolved',trajectory=identity([self.keys,self.config,'evolved']))

    def store(self,root,contract=None):
        import shutil
        publish(root/'case.json',self.case.spec)
        publish(root/'mesh-quality.json',self.quality)
        shutil.copyfile(self.path,root/'mesh.msh')
        _save(root/'dofs.npz',points=self.space.points,cells=self.space.cells,vertices=self.mesh.nodes,
              triangles=self.mesh.triangles,edges=self.mesh.boundary_edges,tags=self.mesh.boundary_edge_tags)
        publish(root/'contract.json',contract or self.contract)


def frame(root, step, contract):
    path=Path(root)/f'step-{step:05}.npz'
    verify_checkpoint(path,step,contract)
    data=_load(path)
    dt=contract['configuration']['dt']
    if (str(data['kind'])!=contract['kind'] or int(data['step'])!=step or float(data['dt'])!=dt or
            float(data['time'])!=step*dt or float(data['older_time'])!=(step-1)*dt):
        raise ValueError('sealed field carries incompatible chronology or state kind')
    return data


def install(solver,root,step,contract):
    if contract['kind']!='evolved' or read(Path(root)/'contract.json')!=contract:
        raise ValueError('restart requires matching evolved trajectory')
    data=frame(root,step,contract)
    if str(data['kind'])!='evolved' or int(data['step'])!=step:
        raise ValueError('restart requires a native evolved state')
    solver.load_timed_history(float(data['time']),data['velocity'],float(data['older_time']),
                              data['older'],data['pressure'],pressure_datum='natural')


def save_frame(root, contract, ancestry, i, u, p, older):
    dt = contract['configuration']['dt']
    path = root/f'step-{i:05}.npz'
    _save(path,velocity=u,pressure=p,older=older,time=i*dt,older_time=(i-1)*dt,
          dt=dt,step=i,kind='evolved')
    seal_checkpoint(path,i,contract,ancestry)


def wake_probe_map(space):
    points = np.array([[.35, .20], [.50, .20], [.70, .20]])
    mapping = field_interpolator(space, points, 2)

    def monomials(xy):
        x, y = xy.T
        return np.column_stack([np.ones_like(x), x, y, x*x, x*y, y*y])

    defect = float(np.max(np.abs(mapping @ monomials(space.points) - monomials(points))))
    if defect >= 1e-12:
        raise ValueError('P2 wake probe basis check failed')
    return mapping, defect


def run(case,mesh_path,root,*,last=None,parent=None,start=0,domain=None,delivery=None,time_observer=False):
    begun=perf_counter()
    domain=domain or Domain(case,mesh_path)
    setup=perf_counter()-begun
    root=Path(root)
    root.mkdir(parents=True,exist_ok=False)
    if delivery is None:
        domain.store(root)
    else:
        delivery.begin(domain)
    end=round(case.duration/case.dt) if last is None else last
    if not 0<=start<end<=round(case.duration/case.dt) or bool(start)!=bool(parent):
        raise ValueError('invalid segment interval or missing parent')
    solver=PreparedWakeStep(domain.mesh,case,case.dt,case.arm)
    ancestry=None
    if parent:
        install(solver,parent,start,domain.contract)
        ancestry=dict(step=start,seal=digest(Path(parent)/f'step-{start:05}.seal.json'))
    probe_map, basis_error = wake_probe_map(domain.space)
    dense_s = 0.
    observed_steps = 0
    journal_step = start
    ready=perf_counter()
    rows=[]
    step_audit=[]
    late_loads=[]
    cadence=round(case.cadence/case.dt)
    diagnostic_s=write_s=0.
    for i in range(start+1,end+1):
        result=solver.step(refresh_preconditioner=(i-1)%4==0)
        step_audit.append(dict(step=result['step'],time=result['time'],status=result['status'],
                               nonlinear_residual=result['nonlinear_residual'],
                               preconditioner_refresh=any(r['preconditioner_switch'] for r in result['linear']),
                               linear_status=[r['status'] for r in result['linear']]))
        if i*case.dt >= 5.5 or time_observer:
            observe_begin = perf_counter()
            u,p=solver.fields()
            parts=domain.diag.load_components(u,p)
            uy = probe_map @ u[:,1]
            sample = dict(step=i, time=i*case.dt, lift=parts['pressure_lift']+parts['viscous_lift'],
                          pressure_lift=parts['pressure_lift'], viscous_lift=parts['viscous_lift'],
                          uy035=float(uy[0]), uy050=float(uy[1]), uy070=float(uy[2]))
            if i*case.dt >= 5.5:
                late_loads.append(sample)
            dense_s += perf_counter() - observe_begin
            observed_steps += 1
        if i%cadence and i!=end:
            continue
        tick=perf_counter()
        u,p=solver.fields()
        older=solver.layout.older.x.array.reshape(-1,2)[solver.layout.velocity_to_canonical]
        metrics=domain.diag.evaluate(u,p,i*case.dt)
        if (metrics['trace']>1e-12 or abs(metrics['signed_net_flux'])>1e-10
                or metrics['weak_divergence']>1e-9):
            raise ValueError(f'output failed trace, net flux or weak continuity at step {i}')
        diagnostic_s+=perf_counter()-tick
        tick=perf_counter()
        if delivery is None:
            save_frame(root,domain.contract,ancestry,i,u,p,older)
        else:
            delivery.append(i,u,p,metrics)
        rows.append(dict(step=i,diagnostics=metrics,nonlinear_residual=result['nonlinear_residual'],
                         weak_internal=result['weak_divergence']))
        if delivery is None:
            # Commit the measurements associated with each sealed state.
            chunk = dict(step=i, primary=rows[-1], audit=step_audit[-(i-journal_step):],
                         dense=[r for r in late_loads[-(i-journal_step):] if r['step'] > journal_step],
                         seal=digest(root/f'step-{i:05}.seal.json'))
            with (root/'observations.jsonl').open('a') as stream:
                stream.write(json.dumps(chunk, allow_nan=False)+'\n')
            journal_step = i
        write_s+=perf_counter()-tick
    if delivery is None:
        publish(root/'history.json',rows)
    else:
        delivery.finish(root)
    publish(root/'step-audit.json',step_audit)
    publish(root/'dense-lift.json',late_loads)
    receipt=dict(start=start,last=end,returned=len(rows),domain_setup_s=setup,
                 solver_setup_and_static_output_s=ready-begun-setup,diagnostic_s=diagnostic_s,
                 frame_write_s=write_s,dense_observation_s=dense_s,observed_steps=observed_steps,
                 probe_basis_max_abs=basis_error,wall_s=perf_counter()-begun,peak_rss_kib=resource.getrusage(0).ru_maxrss,
                 bytes=sum(p.stat().st_size for p in root.iterdir()),parent=ancestry)
    publish(root/'complete.json',receipt)
    return receipt
