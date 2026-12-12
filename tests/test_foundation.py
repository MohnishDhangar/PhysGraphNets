"""Numerical and negative controls for the frozen Phase A/B protocol."""
from dataclasses import replace
from pathlib import Path
import json

import numpy as np
import pytest

from physgraph.teacher.case import Channel
from physgraph.teacher.mesh import generate, read_mesh
from physgraph.teacher.trajectory import Domain
from physgraph.experiments.stage3b.geometry import refine
from physgraph.fem.flow_transfer import field_interpolator
from physgraph.foundation.assessment import changes
from physgraph.foundation.geometry import validate
from physgraph.foundation.meshes import HalfSegments, check_pair, write_mesh
from physgraph.foundation.mixed import topology, pack, unpack
from physgraph.foundation.records import DT, check_dense, check_steps, read
from physgraph.foundation.scoring import events, roots, screen
from physgraph.foundation.trajectory import chain, configuration, execute, resolve, state

SPEC = Path(__file__).resolve().parents[1]/'configs/teacher/ellipse.json'


def small(tmp_path,layout='A'):
    case = Channel(SPEC,dt=DT)
    mesh = tmp_path/(layout+'.msh')
    generate(case,layout,mesh)
    return Domain(case,mesh)


@pytest.mark.parametrize('layout',['A','B'])
def test_red_split_and_physical_polynomials(tmp_path,layout):
    d = small(tmp_path,layout)
    h = refine(d.mesh)
    path = tmp_path/'child.msh'
    write_mesh(h,d.case,path)
    with pytest.raises(ValueError,match='facets'):
        read_mesh(d.case,path)
    child = Domain(HalfSegments(SPEC,dt=DT),path)
    check_pair(d,child)
    for dom in (d,child):
        s = dom.space
        x,y = s.points.T
        pts = dom.mesh.nodes[dom.mesh.triangles].mean(axis=1)
        interp = field_interpolator(s,pts,2)
        a,b = pts.T
        for src,expected in [(1+0*x,1+0*a),(1+x-y,1+a-b),(x*y+x*x,a*b+a*a)]:
            np.testing.assert_allclose(interp@src,expected,rtol=0,atol=1e-13)
        with pytest.raises(ValueError,match='outside'):
            field_interpolator(s,np.array([dom.case.center]),2)
        area = -dom.quality['boundary_signed_areas'][0]
        u = np.column_stack((x*x,y*y))
        p = dom.mesh.nodes@[2.,-3.]
        diag = dom.diag
        np.testing.assert_allclose(diag.wall_gradient(u),2*diag.wall_xy*diag.normals[:,None,:],atol=1e-12)
        constant = diag.evaluate(u*0,p*0+5,0)
        for k in ('drag','lift','moment'):
            assert abs(constant[k])<1e-12
        parts = diag.load_components(u,p)
        for k,slope in [('drag',2),('lift',-3)]:
            assert parts['pressure_'+k]==pytest.approx(-slope*area/dom.case.force_scale,abs=1e-12)
            assert parts['viscous_'+k]==pytest.approx(2*dom.case.viscosity*area/dom.case.force_scale,abs=1e-12)
        assert abs(diag.evaluate(u,p,0)['moment'])<1e-11
        g = topology(dom)
        assert g['vertex_area'].sum()==pytest.approx(dom.quality['area'],abs=1e-13)
        i,j = np.split(g['arc_to_edge'],2)
        np.testing.assert_array_equal(g['normals'][i],g['normals'][j])
        np.testing.assert_array_equal(g['arcs'][:len(i)],g['arcs'][len(i):,::-1])
        flat = pack(g,u,p)
        for v,w in zip(unpack(g,flat),(u,p),strict=True):
            np.testing.assert_array_equal(v,w)
        with pytest.raises(ValueError):
            unpack(g,flat.astype('f4'))
        cells = s.cells.copy()
        cells[:,[3,4]] = cells[:,[4,3]]
        dom.space = replace(s,cells=cells)
        with pytest.raises(ValueError,match='local P2'):
            topology(dom)
        dom.space = s


def test_numbering_and_orientation(tmp_path):
    d = small(tmp_path)
    m = d.mesh
    order = np.random.default_rng(7).permutation(len(m.nodes))
    inv = order.argsort()
    perm = replace(m,nodes=m.nodes[order],triangles=inv[np.roll(m.triangles[::-1],1,axis=1)],
                   boundary=m.boundary[order],boundary_edges=inv[m.boundary_edges])
    path = tmp_path/'renumbered.msh'
    write_mesh(perm,d.case,path)
    alt = Domain(d.case,path)
    a,b = topology(d),topology(alt)
    ua = a['velocity_points']**2
    ub = b['velocity_points']**2
    np.testing.assert_allclose(field_interpolator(alt.space,a['velocity_points'],2)@ub,ua,atol=1e-12)
    for bad in (replace(m,boundary_edges=m.boundary_edges[:,::-1]),
                replace(m,triangles=m.triangles[:,::-1])):
        name = tmp_path/('bad'+str(bad.triangles[0,0])+'.msh')
        write_mesh(bad,d.case,name)
        with pytest.raises(ValueError):
            read_mesh(d.case,name)


def test_wrong_clock_and_job(tmp_path):
    d = small(tmp_path)
    with pytest.raises(ValueError,match='conflict'):
        resolve('F32-H1',d.path,SPEC)
    with pytest.raises(ValueError):
        Channel(SPEC,dt=.003)
    with pytest.raises(ValueError,match='step'):
        check_steps([dict(step=1,time=.02,status='accepted',linear_status=['accepted'],
                          nonlinear_residual=0.)],0,1,DT)
    with pytest.raises(ValueError,match='coverage'):
        check_dense([],4399,4400,DT)


def test_zero_events_and_contraction():
    rows = [dict(time=i*.04,lift=v) for i,v in enumerate([1,0,-1,1,-1,1])]
    hits = roots(rows)
    assert len(hits)==4 and hits[0]['time']==.04
    assert events(rows,rows)['worst_ms']==0
    assert not events(rows[:-1],rows)['matched']
    assert not events(rows,[dict(r,lift=-r['lift']) for r in rows])['matched']
    rows[2]['lift']=0
    assert roots(rows) is None and screen(None,True)=='INCONCLUSIVE'
    assert changes([.024,.02,.01,.001],'lift')['decision']=='FAILED'
    assert changes([0.,.001,.002,.001],'drag')['ratio'] is None
    assert changes([24.,9.,11.,8.],'lift.timing')['decision']=='QUALIFIED_LOOSE'


@pytest.mark.parametrize('poly',[
    [[0.,0.],[.3,.1],[.2,.2]], [[.1,.1],[.2,.1],[.1,.1]],
    [[.1,.1],[.3,.3],[.2,.3],[.3,.1]], [[.1,.1],[.1,.2],[.2,.2]]])
def test_bad_outline(poly):
    with pytest.raises(ValueError):
        validate(poly,[2.2,.41])


def test_restart_and_negative_chains(tmp_path,monkeypatch):
    pytest.importorskip('dolfinx')
    for key in ('OMP','OPENBLAS','MKL','BLIS','NUMEXPR'):
        monkeypatch.setenv(key+'_NUM_THREADS','1')
    d = small(tmp_path)
    config = configuration(d,'fixture')
    a,b,c = [tmp_path/k for k in ('continuous','prefix','suffix')]
    execute(d,'fixture',a,until=64)
    execute(d,'fixture',b,until=32)
    (b/'.pending-interrupted').mkdir()
    execute(d,'fixture',c,until=64,prior=[b])
    l,_,x,_ = chain(d,config,[a])
    r,_,y,_ = chain(d,config,[c,b])
    assert x==y
    for k,v in state(l[-1],64).items():
        np.testing.assert_array_equal(v,state(r[-1],64)[k])
    assert not np.array_equal(state(r[-1],64)['older'],state(r[0],32)['velocity'])
    with pytest.raises(ValueError,match='incomplete'):
        chain(d,config,[b,c],complete=True)
    for roots_ in ([c],[a,b],[b,b]):
        with pytest.raises(ValueError,match='duplicate'):
            chain(d,config,roots_)
    other = small(tmp_path,'B')
    with pytest.raises(ValueError,match='incompatible'):
        chain(other,configuration(other,'fixture'),[b])
    altered = json.loads(json.dumps(config))
    altered['contract']['configuration']['dt']=.02
    with pytest.raises(ValueError,match='incompatible'):
        chain(d,altered,[a])
    path = r[-1]/'segment.json'
    path.write_text(json.dumps(dict(read(path),parent='different branch')))
    with pytest.raises(ValueError,match='identity'):
        chain(d,config,[b,c])
    with (l[0]/'field.npz').open('ab') as stream:
        stream.write(b'corruption')
    with pytest.raises(ValueError,match='digest'):
        chain(d,config,[a])


def test_clipped_integrals_and_nested_witness(tmp_path):
    from physgraph.foundation.nested import bulk
    from physgraph.foundation.overlay import integrate
    from physgraph.foundation.scoring import Series

    a = small(tmp_path)
    b = small(tmp_path,'B')
    child = tmp_path/'refined.msh'
    write_mesh(refine(a.mesh),a.case,child)
    c = Domain(HalfSegments(SPEC,dt=DT),child)

    def series(d,shift):
        x,y = d.space.points.T
        data = dict(velocity=np.column_stack((x*y+3*shift,y**2-4*shift)),
                    pressure=d.mesh.nodes@[2.,-1.]+2*shift)
        return Series(d,[dict(time=.04)],[],{},lambda j:data)
    parent = series(a,0)
    for other in (series(b,1),series(c,1)):
        for size in (None,len(other.domain.space.cells)//2):
            area,excluded,fields = integrate(other,parent,size)
            assert area==pytest.approx(a.quality['area'],abs=1e-12)
            for k,v in fields.items():
                assert v[0]==pytest.approx(5. if k.endswith('velocity') else 2.,abs=1e-12)
    np.testing.assert_allclose(bulk(series(c,1),parent),[[5,2]],atol=1e-12,rtol=0)


def test_contour_polynomials(tmp_path):
    from physgraph.visualization.foundation import raster
    d = small(tmp_path)
    x,y = d.space.points.T
    panel = raster(d.space,np.column_stack((y*y,x*x)),d.mesh.nodes@[1.,1.],(.1,.3,.1,.3),41)
    assert np.isnan(panel[20,20]).all()
    assert np.isfinite(panel[2,2]).all()
    assert panel[2,2,2]==pytest.approx(.22)
    assert panel[2,8,3]==pytest.approx(.06,abs=1e-12)


def test_cartesian_wall_quadrature_and_nonzero_moment(tmp_path):
    from physgraph.foundation.secondary import wall, wall_rms
    from physgraph.foundation.scoring import Series

    a = small(tmp_path)
    child = tmp_path/'child.msh'
    write_mesh(refine(a.mesh),a.case,child)
    b = Domain(HalfSegments(SPEC,dt=DT),child)

    def rotation(d,amplitude):
        x,y = (d.space.points-d.case.center).T
        u = amplitude*np.column_stack((-y,x))
        p = np.full(len(d.mesh.nodes),amplitude)
        sample = d.diag.evaluate(u,p,0)
        area = -d.quality['boundary_signed_areas'][0]
        torque = 2*amplitude*d.case.density*d.case.viscosity*area
        assert sample['moment']==pytest.approx(torque/d.case.force_scale/d.case.scales[1],abs=1e-12)
        series = Series(d,[sample],[],{},lambda j:dict(velocity=u,pressure=p))
        return wall(series)

    first,second = rotation(a,1.),rotation(b,3.)
    # Extend the prescribed time-constant traces through all three windows.
    def repeat(data):
        return (*data[:2],np.repeat(data[2],200,axis=0))
    scores = wall_rms(repeat(first),repeat(second))
    for row in scores.values():
        assert row['normal_derivative_per_s']==pytest.approx(2.,abs=1e-12)
        assert row['pressure_m2_s2']==pytest.approx(2.,abs=1e-12)


def test_region_geometry_and_polynomial_values(tmp_path):
    from physgraph.foundation.regions import rules, maps
    d = small(tmp_path)
    for name,xy,w in rules(d.case,1):
        area = .72*.2 if name=='wake' else np.pi*.11**2+d.quality['boundary_signed_areas'][0]
        assert abs(w.sum()-area)<1e-13
        q,p = maps(d.space,xy)
        x,y = d.space.points.T
        np.testing.assert_allclose(q@(x*y),xy[:,0]*xy[:,1],atol=1e-13,rtol=0)
        np.testing.assert_allclose(p@d.mesh.nodes,xy,atol=1e-13,rtol=0)
