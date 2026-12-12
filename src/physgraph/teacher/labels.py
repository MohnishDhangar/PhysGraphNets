"""Represent a sealed reference on a supplied query, without evolving it."""
from pathlib import Path
import resource
from time import perf_counter
import numpy as np
from physgraph.experiments.stage3b.scoring import Overlay
from physgraph.experiments.stage3b.seals import digest,publish,read,seal_checkpoint
from physgraph.fem.flow_transfer import velocity_pressure_interpolators
from physgraph.io.flow_archive import _save,_load
from .case import Channel,identity
from .trajectory import Domain,frame


def open_run(path):
    root=Path(path)
    contract=read(root/'contract.json')
    config=contract['configuration']
    domain=Domain(Channel(root/'case.json',dt=config['dt'],arm=config['arm']),root/'mesh.msh')
    if any(contract[k]!=v for k,v in domain.keys.items()) or contract['configuration']!=domain.config:
        raise ValueError('invalid geometry, mesh, DOF or time identity')
    stored=_load(root/'dofs.npz')
    arrays=dict(points=domain.space.points,cells=domain.space.cells,vertices=domain.mesh.nodes,
                triangles=domain.mesh.triangles,edges=domain.mesh.boundary_edges,tags=domain.mesh.boundary_edge_tags)
    if any(not np.array_equal(stored[k],v) for k,v in arrays.items()):
        raise ValueError('persisted DOF map differs from the admitted mesh')
    if contract['kind']=='evolved' and contract!=domain.contract:
        raise ValueError('evolved solver contract differs')
    return domain,contract


def history_rows(root,contract):
    """Check returned physical clocks against a completed segment receipt."""
    complete=read(root/'complete.json')
    rows=read(root/'history.json')
    dt=contract['configuration']['dt']
    stride=round(contract['configuration']['output_dt']/dt)
    end=complete.get('last',round(contract['configuration']['horizon']/dt))
    start=complete.get('start',0)
    expected=[i for i in range(start+1,end+1) if i%stride==0 or i==end]
    if not expected or expected!=[r['step'] for r in rows]:
        raise ValueError('missing, duplicate or out-of-order returned frames')
    return rows


def exact_fields(space):
    x,y=space.points.T
    return np.column_stack((1+x*x,-2*x*y)), space.mesh.nodes@np.array([1.,-2.])


def common_region(left,right):
    if left.keys['geometry']!=right.keys['geometry']:
        raise ValueError('different physical geometries')
    overlay=Overlay(left.space,right.space)
    from scipy.spatial import cKDTree
    def body(space):
        e=space.mesh.boundary_edges[space.mesh.boundary_edge_tags=='obstacle']
        xy=space.mesh.nodes[e]
        return np.vstack((xy[:,0], xy.mean(axis=1)))
    a,b=body(left.space),body(right.space)
    gap=max(cKDTree(a).query(b)[0].max(),cKDTree(b).query(a)[0].max())
    return overlay,dict(area_m2=overlay.area,excluded_m2=overlay.excluded,
                        body_vertex_midpoint_hausdorff_m=float(gap),
                        identical_tagged_polygon=left.keys['polygon']==right.keys['polygon'])


def export(source,mesh_path,root,*,query_case=None,wall_weight=0.):
    tick=perf_counter()
    source,root=Path(source),Path(root)
    ref,contract=open_run(source)
    if contract['kind']!='evolved':
        raise ValueError('source must be evolved')
    query=Domain(ref.case if query_case is None else Channel(query_case,dt=ref.case.dt,arm=ref.case.arm),mesh_path)
    if query.case.physical_id!=ref.case.physical_id:
        raise ValueError('query and reference physical request differs')
    overlay,region=common_region(query,ref)
    root.mkdir(parents=True,exist_ok=False)
    publish(root/'region.json',region)
    if not region['identical_tagged_polygon'] or not overlay.same_domain:
        raise ValueError('full-query labels require coincident tagged polygons; see region.json')
    pu,pp=velocity_pressure_interpolators(ref.space,query.space)
    setup_tick=perf_counter()
    from .wall_projection import correction_projector
    proj=correction_projector(query.diag,wall_weight)
    projection_setup_s=perf_counter()-setup_tick
    u,p=exact_fields(ref.space)
    expected_u,expected_p=exact_fields(query.space)
    test_u,test_p=pu@u,pp@p
    checks={'P2_max':float(abs(test_u-expected_u).max()),'P1_max':float(abs(test_p-expected_p).max()),
            'fixed_trace_max':float(abs(test_u[query.diag.fixed]-expected_u[query.diag.fixed]).max()),
            'manufactured_net_flux':query.diag.trace.evaluate(test_u,0)['signed_net_flux'],
            'projection_of_solenoidal_max':float(abs(proj.project(test_u)-expected_u).max()),
            'independent_velocity_l2':float(np.sqrt(overlay.energy(0,test_u,u)[0])),
            'independent_pressure_l2':float(np.sqrt(overlay.energy(1,test_p,p)[0]))}
    if max(map(abs,checks.values()))>1e-10:
        raise ValueError('nonmatching manufactured transfer check failed')
    publish(root/'manufactured.json',checks)
    label_contract=dict(query.contract,kind='query_representation',source_trajectory=contract['trajectory'],
                        method='P2/P1 nodal interpolation + prescribed trace consistent-mass projection/v1')
    if wall_weight:
        label_contract.update(method='body-gradient weighted divergence correction/v1',wall_weight_m3=wall_weight)
    label_contract['trajectory']=identity(label_contract)
    query.store(root,contract=label_contract)
    setup=perf_counter()-tick
    correction_s=0.
    history=[]
    for row in history_rows(source,contract):
        i=row['step']
        data=frame(source,i,contract)
        time=float(data['time'])
        native=ref.diag.evaluate(data['velocity'],data['pressure'],time)
        if native!=row['diagnostics']:
            raise ValueError('reloaded native diagnostics differ')
        raw=pu@data['velocity']
        old_raw=pu@data['older']
        pressure=pp@data['pressure']
        t=perf_counter()
        u,old=proj.project(raw),proj.project(old_raw)
        correction_s+=perf_counter()-t
        corrected=query.diag.evaluate(u,pressure,time)
        if (corrected['trace']>1e-12 or abs(corrected['signed_net_flux'])>1e-10
                or corrected['weak_divergence']>1e-9):
            raise ValueError(f'corrected query violates a frozen integrity criterion at step {i}')
        raw_diag=query.diag.evaluate(raw,pressure,time)
        delta=(u-raw).T.ravel()
        size=float(np.sqrt(delta@(query.diag.ops.mass@delta)/overlay.area))
        path=root/f'step-{i:05}.npz'
        _save(path,kind='query_representation',step=i,dt=data['dt'],time=time,
              older_time=data['older_time'],velocity=u,raw_velocity=raw,pressure=pressure,
              older=old,raw_older=old_raw)
        seal_checkpoint(path,i,label_contract,dict(source_frame=digest(source/path.name)))
        loaded=frame(root,i,label_contract)
        if query.diag.evaluate(loaded['velocity'],loaded['pressure'],time)!=corrected:
            raise ValueError('reloaded query diagnostics differ')
        history.append(dict(step=i,diagnostics=corrected,raw=raw_diag,native=native,
                            correction_rms_m_s=size,pressure_change=0.))
    publish(root/'history.json',history)
    publish(root/'complete.json',dict(frames=len(history),start=read(source/'complete.json')['start'],
            last=history[-1]['step'],wall_s=perf_counter()-tick,setup_s=setup,
            projection_setup_s=projection_setup_s,correction_s=correction_s,
            reload_verified=len(history),peak_rss_kib=resource.getrusage(0).ru_maxrss,bytes=sum(p.stat().st_size for p in root.iterdir())))


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    for name in ('reference','mesh','out'):
        parser.add_argument(name,type=Path)
    parser.add_argument('--query-case',type=Path)
    parser.add_argument('--wall-weight',type=float,default=0.)
    args=parser.parse_args()
    export(args.reference,args.mesh,args.out,query_case=args.query_case,wall_weight=args.wall_weight)
