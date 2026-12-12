"""Qualification regression through the serial production step and archive."""
import json
from pathlib import Path

import numpy as np
import pytest

from physgraph.experiments.stage3b.seals import read
from physgraph.fem.flow_transfer import velocity_pressure_interpolators
from physgraph.fem.nonlinear_wake import PreparedWakeStep
from physgraph.teacher.case import Channel
from physgraph.teacher.labels import export,open_run,history_rows
from physgraph.teacher.mesh import generate,read_mesh
from physgraph.teacher.trajectory import Domain,frame,install,run

SPEC=Path(__file__).resolve().parents[1]/'configs/teacher/ellipse.json'


def reorder(path,target):
    lines=path.read_text().splitlines()
    rng=np.random.default_rng(75)
    for section in ('Nodes','Elements'):
        first=lines.index('$'+section)+2
        end=lines.index('$End'+section)
        lines[first:end]=rng.permutation(lines[first:end]).tolist()
    target.write_text('\n'.join(lines)+'\n')


def test_admission(tmp_path):
    case=Channel(SPEC)
    path=tmp_path/'A.msh'
    generate(case,'A',path)
    lines=path.read_text().splitlines()
    idx=lines.index('$Elements')+2
    row=lines[idx].split()
    row[-2:]=row[-2:][::-1]
    lines[idx]=' '.join(row)
    path.write_text('\n'.join(lines))
    with pytest.raises(ValueError,match='oriented'):
        read_mesh(case,path)
    path.write_text(path.read_text().replace('"in"','"unknown"'))
    with pytest.raises(ValueError,match='unmapped'):
        read_mesh(case,path)


def test_pressure_datum_load_and_nonzero_trace(tmp_path):
    pytest.importorskip('dolfinx')
    case=Channel(SPEC,arm='Nstar')
    path=tmp_path/'A.msh'
    generate(case,'A',path)
    def prescribed(x,t):
        y=x[:,1]
        return np.column_stack((t*y*(case.height-y),np.zeros(len(x))))
    def forcing(ufl,domain,t):
        y=ufl.SpatialCoordinate(domain)[1]
        return ufl.as_vector((y*(case.height-y)+1+2*case.viscosity*t,0))
    case.boundary_velocity=dict.fromkeys(case.boundary_velocity,prescribed)
    domain=Domain(case,path)
    step=PreparedWakeStep(domain.mesh,case,case.dt,case.arm,forcing=forcing)
    for i in (1,2):
        step.step()
        t=i*case.dt
        u,p=step.fields()
        assert np.max(abs(u-prescribed(domain.space.points,t)))<1e-11
        assert np.max(abs(p-(domain.mesh.nodes[:,0]-case.length)))<1e-10
        diag=domain.diag.evaluate(u,p,t)
        body_area=-domain.quality['boundary_signed_areas'][0]
        assert diag['drag']==pytest.approx(-body_area*(1+2*case.viscosity*t)/case.force_scale,abs=1e-11)
        assert abs(diag['lift'])<1e-11


def test_permuted_solve_and_nonmatching_export(tmp_path):
    pytest.importorskip('dolfinx')
    case=Channel(SPEC)
    a,b,perm=(tmp_path/(k+'.msh') for k in ('A','B','perm'))
    generate(case,'A',a)
    generate(case,'B',b)
    reorder(a,perm)
    roots=[]
    for name,path in [('original',a),('permuted',perm)]:
        src,labels=tmp_path/name,tmp_path/(name+'-labels')
        run(case,path,src,last=4)
        export(src,b,labels)
        roots.append((src,labels))
    for j in (0,1):
        left,right=[pair[j] for pair in roots]
        ld,lc=open_run(left)
        rd,rc=open_run(right)
        assert lc['polygon']==rc['polygon']
        if j==0: assert lc['dof']!=rc['dof']
        pu,pp=velocity_pressure_interpolators(ld.space,rd.space)
        for i in (2,4):
            l,r=frame(left,i,lc),frame(right,i,rc)
            for k,op in [('velocity',pu),('older',pu),('pressure',pp)]:
                np.testing.assert_allclose(op@l[k],r[k],atol=2e-10,rtol=0)
    src,labels=roots[0]
    domain,contract=open_run(src)
    solver=PreparedWakeStep(domain.mesh,case,case.dt,case.arm)
    install(solver,src,2,contract)
    solver.step()
    solver.step()
    target=frame(src,4,contract)
    for field,expected in zip(solver.fields(),('velocity','pressure')):
        np.testing.assert_allclose(field,target[expected],atol=2e-10,rtol=0)
    q,lc=open_run(labels)
    solver=PreparedWakeStep(q.mesh,case,case.dt,case.arm)
    with pytest.raises(ValueError,match='evolved'):
        install(solver,labels,2,lc)
    assert np.max(abs(frame(labels,4,lc)['raw_velocity']-frame(labels,4,lc)['velocity']))>1e-7
    (labels/'history.json').write_text(json.dumps(read(labels/'history.json')[:-1]))
    with pytest.raises(ValueError,match='returned frames'):
        history_rows(labels,lc)


def test_different_boundary_polygon(tmp_path):
    from physgraph.teacher.labels import common_region
    original=Channel(SPEC)
    spec=original.spec.copy()
    spec['geometry']=dict(spec['geometry'],facets=24)
    second=tmp_path/'other.json'
    second.write_text(json.dumps(spec))
    domains=[]
    for i,case in enumerate((original,Channel(second))):
        mesh=tmp_path/f'{i}.msh'
        generate(case,'B',mesh)
        domains.append(Domain(case,mesh))
    overlay,region=common_region(*domains)
    assert not overlay.same_domain
    assert max(region['excluded_m2'])>1e-6
    assert region['body_vertex_midpoint_hausdorff_m']>0
