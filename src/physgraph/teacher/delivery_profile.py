"""Serial matched whole requests and replay from verified, resident native frames."""
import argparse
from pathlib import Path
import resource
from time import perf_counter
import numpy as np
from physgraph.experiments.stage3b.seals import publish,read
from physgraph.fem.velocity_projection import PrescribedTraceVelocityProjection
from physgraph.graph.mesh import build_graph
from .case import Channel
from .delivery import UserDelivery,verify_user
from .labels import open_run,history_rows
from .trajectory import Domain,frame,run,save_frame


def profile(source,root,mode):
    root.mkdir(parents=True)
    domain,contract=open_run(source)
    case=lambda: Channel(source/'case.json',dt=domain.case.dt,arm=domain.case.arm)
    expected=[(frame(source,r['step'],contract),r) for r in history_rows(source,contract)]
    count=len(expected)
    if count!=200 or contract['kind']!='evolved':
        raise ValueError('expected complete native ellipse')
    results=[]
    cache=None
    for repetition in range(3):
        for temperature in ('cold','warm'):
            for workload in ('whole','replay'):
                start=perf_counter()
                d=Domain(case(),source/'mesh.msh') if temperature=='cold' else cache
                if d is None:
                    raise ValueError('missing warm cache')
                ingestion=perf_counter()-start
                dst=root/f'{temperature}-{repetition}-{workload}'
                delivery=UserDelivery() if mode=='user' else None
                phases={}
                if workload=='whole':
                    info=run(d.case,d.path,dst,domain=d,delivery=delivery)
                    phases.update(diagnostics_s=info['diagnostic_s'],frame_delivery_s=info['frame_write_s'])
                else:
                    dst.mkdir()
                    if delivery:
                        delivery.begin(d)
                    else:
                        d.store(dst)
                    diag_s=delivery_s=0.
                    for a,row in expected:
                        i=int(a['step'])
                        tick=perf_counter()
                        metrics=d.diag.evaluate(a['velocity'],a['pressure'],float(a['time']))
                        diag_s+=perf_counter()-tick
                        if metrics!=row['diagnostics']:
                            raise ValueError('archived diagnostic replay differs')
                        tick=perf_counter()
                        if delivery:
                            delivery.append(i,a['velocity'],a['pressure'],metrics)
                        else:
                            save_frame(dst,d.contract,None,i,a['velocity'],a['pressure'],a['older'])
                        delivery_s+=perf_counter()-tick
                    if delivery:
                        delivery.finish(dst)
                    else:
                        publish(dst/'history.json',[r for _,r in expected])
                        publish(dst/'complete.json',dict(returned=count,start=0,last=400))
                    phases.update(diagnostics_s=diag_s,frame_delivery_s=delivery_s)
                elapsed=perf_counter()-start
                if temperature=='cold' and workload=='whole':
                    cache=d
                if delivery:
                    phases.update(delivery.cost)
                    verify_user(dst,d,expected)
                else:
                    rows=read(dst/'history.json')
                    for (target,ref),row in zip(expected,rows,strict=True):
                        trial=frame(dst,row['step'],contract)
                        if row['diagnostics']!=ref['diagnostics'] or any(
                            not np.array_equal(trial[k],v) for k,v in target.items()):
                            raise ValueError('research readback differs')
                results.append(dict(mesh=source.name,mesh_id=d.keys['mesh'],trajectory=contract['trajectory'],
                    contract=mode,mode=temperature,workload=workload,repeat=repetition,seconds=elapsed,
                    ingestion_s=ingestion,frames=count,bytes=sum(p.stat().st_size for p in dst.iterdir()),
                    peak_process_kib=resource.getrusage(0).ru_maxrss,**phases))
                publish(root/f'{dst.name}.json',results[-1])
                del delivery
    tick=perf_counter()
    build_graph(domain.mesh)
    graph=perf_counter()-tick
    tick=perf_counter()
    project=PrescribedTraceVelocityProjection(domain.diag.ops,domain.diag.fixed)
    factor=perf_counter()-tick
    trace=projection=0.
    for a,_ in expected:
        keys=[('velocity','time')] if mode=='user' else [('velocity','time'),('older','older_time')]
        for key,clock in keys:
            tick=perf_counter()
            u=a[key].copy()
            for tag,ids in domain.diag.trace.prescribed.items():
                u[ids]=domain.case.boundary_velocity[tag](domain.space.points[ids],float(a[clock]))
            trace+=perf_counter()-tick
            tick=perf_counter()
            corrected=project.project(u)
            projection+=perf_counter()-tick
            if not np.allclose(u,corrected,atol=1e-10,rtol=0):
                raise ValueError('replayed physical projection changed evolved field')
    publish(root/'profile.json',dict(trials=results,graph_s=graph,projection_factor_s=factor,
             boundary_enforcement_s=trace,projection_s=projection,transfer_s=0.,
             features='model-specific features unmeasured',input_reads='verified before replay',
             rss='process high-water including saved reference frames and verification'))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('mode',choices=['research','user'])
    a=p.parse_args()
    profile(a.source,a.output,a.mode)
