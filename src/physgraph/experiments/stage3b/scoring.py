"""Physical-time native FE comparisons and signed cylinder diagnostics."""
import numpy as np
from scipy.spatial import cKDTree

from physgraph.evaluation.cylinder_flow import published_comparison
from physgraph.evaluation.flow_model_screen import ScreenChecks
from physgraph.evaluation.flow_wake_lift import phase_metrics
from physgraph.experiments.flow_cold_frames import NativeFrameSpool, reference_frames
from physgraph.experiments.stage1_dfg import geometry
from physgraph.fem.flow_transfer import _interpolation_matrix, field_mass
from physgraph.fem.quadrature import interval_rule, triangle_rule
from physgraph.fem.stokes import p2_basis
from physgraph.fem.stokes_boundary import facet_barycentric, stokes_facets

from .geometry import signed_areas
from .seals import digest, verify

REFERENCES={8:'88a3d027a3c23484fccdb70e6e2b165c6a5f3f648e904a6479b666566bd0d071',
            16:'18c5fd9dbf5f34aec17c59b47bb41613d2d8168b4bc7b752863752d1081416a2'}
LIMITS={'boundary_error':1e-12,'net_flux':.00205,'weak_divergence':.02}
BUDGETS={'spatial':.0075,'temporal':.005,'boundary_geometry_domain':.005,
         'algebraic_representation':.0025,'total':.02}


def clock_ns(dt):
    from decimal import Decimal
    n=Decimal(str(dt))*10**9
    if n!=int(n) or n<=0:
        raise ValueError('timestep must have exact positive nanosecond representation')
    return int(n)


def polygon_intersection(subject, clip):
    """Sutherland–Hodgman clipping of CCW affine triangles."""
    poly=list(subject)
    for a,b in zip(clip,np.roll(clip,-1,axis=0),strict=True):
        if not poly:
            break
        edge=b-a
        out=[]
        p=poly[-1]
        d0=edge[0]*(p[1]-a[1])-edge[1]*(p[0]-a[0])
        for q in poly:
            d1=edge[0]*(q[1]-a[1])-edge[1]*(q[0]-a[0])
            if (d0>=0)!=(d1>=0):
                out.append(p+(q-p)*(d0/(d0-d1)))
            if d1>=0:
                out.append(q)
            p,d0=q,d1
        poly=out
    return poly


class Overlay:
    """Integrate P2/P1 differences exactly on triangulated cell intersections."""
    def __init__(self, left, right):
        meshes=(left.mesh,right.mesh)
        area=[signed_areas(m) for m in meshes]
        a,b=(m.nodes[m.triangles] for m in meshes)
        ac,bc=a.mean(axis=1),b.mean(axis=1)
        ar,br=(np.linalg.norm(t-c[:,None],axis=2).max(axis=1) for t,c in ((a,ac),(b,bc)))
        tree=cKDTree(bc)
        ai,bi,tri=[],[],[]
        for i,cell in enumerate(a):
            for j in tree.query_ball_point(ac[i],ar[i]+br.max()):
                if np.any(cell.max(axis=0)<b[j].min(axis=0)) or np.any(b[j].max(axis=0)<cell.min(axis=0)):
                    continue
                poly=polygon_intersection(cell,b[j])
                for k in range(1,len(poly)-1):
                    t=np.array([poly[0],poly[k],poly[k+1]])
                    d,e=t[1:]-t[0]
                    if (d[0]*e[1]-d[1]*e[0])>2e-20:
                        tri.append(t)
                        ai.append(i)
                        bi.append(j)
        if not tri:
            raise ValueError('empty comparison domain')
        tri=np.asarray(tri)
        d,e=(tri[:,1]-tri[:,0]),(tri[:,2]-tri[:,0])
        overlap=(d[:,0]*e[:,1]-d[:,1]*e[:,0])/2
        for ids, cell_areas in zip((ai,bi),area,strict=True):
            summed=np.bincount(ids,weights=overlap,minlength=len(cell_areas))
            if np.any(summed-cell_areas > 1e-12+1e-8*cell_areas):
                raise ValueError('common refinement double-counts a cell')
        self.area=float(overlap.sum())
        self.excluded=[max(0.,float(s.sum()-self.area)) for s in area]
        self.same_domain=max(self.excluded)<1e-10
        q,w=triangle_rule(3)
        self.weights=(overlap[:,None]*w).ravel()
        self.xy=(q@tri).reshape(-1,2)
        self.maps=[]
        for space,source,indices in ((left,a,ai),(right,b,bi)):
            owners=np.repeat(indices,len(w))
            cells=source[owners]
            base=np.transpose(cells[:,1:]-cells[:,:1],(0,2,1))
            tail=np.linalg.solve(base,(self.xy-cells[:,0])[...,None])[...,0]
            bary=np.column_stack((1-tail.sum(axis=1),tail))
            if bary.min() < -1e-7 or not np.isfinite(bary).all():
                raise ValueError('invalid common-refinement basis coordinates')
            self.maps.append([_interpolation_matrix(space,owners,bary,k) for k in (2,1)])

    def energy(self,k,value,expected,region=None):
        left=self.maps[0][k]@value
        right=self.maps[1][k]@expected
        if region is not None:
            left,right=left[region],right[region]
        w=self.weights if region is None else self.weights[region]
        lhs=(left-right).reshape(len(w),-1)
        rhs=right.reshape(len(w),-1)
        return [float(w@np.sum(t*t,axis=1)) for t in (lhs,rhs)]


def outlet(space):
    facets=[f for f in stokes_facets(space.mesh) if f.tag=='right']
    q,w=interval_rule(6)
    cells=np.array([space.cells[f.cell] for f in facets])
    values=np.stack([p2_basis(facet_barycentric(f,q),np.zeros((3,2)))[0] for f in facets])
    normals=np.array([f.normal for f in facets])
    weights=np.array([f.length for f in facets])[:,None]*w
    def evaluate(u):
        vel=np.einsum('eqi,eic->eqc', values,u[cells])
        un=np.einsum('eqc,ec->eq',vel,normals)
        return dict(outlet_reverse_flux=float(-np.sum(weights*np.minimum(un,0))),
                    outlet_energy_flux=float(.5*np.sum(weights*un*np.sum(vel**2,axis=2))))
    return evaluate


def archived(path,level):
    if digest(path)!=REFERENCES[level]:
        raise ValueError('frozen reference archive SHA-256 mismatch')
    grid=geometry(dict(level=level,dt=.005,last=1600))
    with np.load(path,allow_pickle=False) as a:
        if not all(np.array_equal(a[k],v) for k,v in (
            ('nodes',grid.mesh.nodes),('triangles',grid.mesh.triangles),
            ('velocity_nodes',grid.space.points),('velocity_cells',grid.space.cells))):
            raise ValueError('archive mesh or native basis mismatch')
        times=a['times']
        pressure=a['pressure_times']
        expected=np.arange(len(times))*.005
        if not np.allclose(times,expected,rtol=0,atol=1e-12) or not np.allclose(pressure,expected[1:],rtol=0,atol=1e-12):
            raise ValueError('invalid reference time origin or pressure clock')
    return grid,len(times)-1


def aligned(left, right):
    """Merge native fields on integer physical clocks, with no interpolation in time."""
    a,b=next(left,None),next(right,None)
    while a is not None and b is not None:
        if a[0]==b[0]:
            yield a,b
            a,b=next(left,None),next(right,None)
        elif a[0]<b[0]:
            a=next(left,None)
        else:
            b=next(right,None)


def spool_frames(root,grid,span,kind):
    spool=NativeFrameSpool(root/'request'/kind,(len(grid.space.points),2),(len(grid.mesh.nodes),),create=False)
    return ((i*clock_ns(grid.dt),u,p) for i,u,p in spool.frames(range(span[0],span[1]+1)))


def compare(left,right,left_frames,right_frames,*,intent):
    same=np.array_equal(left.mesh.nodes,right.mesh.nodes) and np.array_equal(left.mesh.triangles,right.mesh.triangles)
    if intent=='temporal' and (not same or left.dt==right.dt) or intent=='spatial' and (same or left.dt!=right.dt):
        raise ValueError('cannot mix spatial and temporal refinements')
    overlay=None if same else Overlay(left.space,right.space)
    if overlay and intent in ('spatial','remesh') and not overlay.same_domain:
        raise ValueError('fixed-domain study requires matching polygon area')
    mass=[field_mass(left.space,k) for k in (2,1)] if same else None
    checks=[ScreenChecks(g.space,g.case) for g in (left,right)]
    out=[outlet(g.space) for g in (left,right)]
    ref=published_comparison({},left.case,0.)['reference']
    scale=dict(drag=ref['max_drag'],lift=ref['max_lift'],pressure_difference=abs(ref['final_pressure_difference']))
    energy=np.zeros((2,2))
    rows=[]
    for (stamp,u,p),(_,v,q) in aligned(iter(left_frames),iter(right_frames)):
        t=stamp/10**9
        a,b=[checker.check(vel,pres,t)|transport(vel)
             for checker,transport,vel,pres in zip(checks,out,(u,v),(p,q),strict=True)]
        field=[]
        for k,(x,y) in enumerate(((u,v),(p,q))):
            if overlay:
                sums=overlay.energy(k,x,y)
            else:
                dx=x-y
                sums=[float(np.sum(f*(mass[k]@f))) for f in (dx,y)]
            energy[k]+=sums
            field.append(dict(l2=np.sqrt(sums[0]),reference_l2=np.sqrt(sums[1])))
        rows.append(dict(time_ns=stamp,candidate=a,reference=b,absolute_fe=field))
    if not rows:
        raise ValueError('no shared solved physical times')
    field=dict(zip(('velocity','pressure'),[dict(
        relative_l2=float(np.sqrt(n/d)) if d>0 else None,
        absolute_rms_l2=float(np.sqrt(n/len(rows)))) for n,d in energy],strict=True))
    residuals={k:float(np.sqrt(np.mean([((r['candidate'][k]-r['reference'][k])/s)**2 for r in rows])))
               for k,s in scale.items()}
    maxima={k:max(abs(r['candidate'][k]) for r in rows) for k in LIMITS}
    wake=[r for r in rows if r['time_ns']>=6*10**9]
    phase={}
    if len(wake)>=3:
        for key in scale:
            phase[key]=phase_metrics([r['time_ns']/1e9 for r in wake],
                                     [r['reference'][key] for r in wake],
                                     [r['candidate'][key] for r in wake],scale[key])
    passed=(all(maxima[k]<=v for k,v in LIMITS.items()) and all(v<=.05 for v in residuals.values())
            and all(v['relative_l2'] is not None and v['relative_l2']<=.05 for v in field.values()))
    return dict(intent=intent,force_estimator='dfg-boundary-conormal/v1',
                pressure_datum='natural_laplacian_conormal', field=field, observable_rms=residuals,
                maxima=maxima, historical_ceilings_pass=passed, phase_6_to_8=phase, rows=rows,
                budget_planning_only=BUDGETS, excluded_domain_area=None if same else overlay.excluded,
                common_domain_area=float(signed_areas(left.mesh).sum()) if same else overlay.area,
                integration='consistent FE mass' if same else 'triangle overlay, exact degree four',
                continuum_qualification='open')


def against_archive(root,grid,span,path,level,kind):
    ref,n=archived(path,level)
    low,high=[i*clock_ns(grid.dt) for i in span]
    ids=range(max(1,(low+clock_ns(ref.dt)-1)//clock_ns(ref.dt)),min(n,high//clock_ns(ref.dt))+1)
    right=((i*clock_ns(ref.dt),u,p) for i,u,p in reference_frames(path,ids))
    return compare(grid,ref,spool_frames(root,grid,span,kind),right,intent='discrete_reference')


def compare_sealed(left_root,right_root,intent,kind):
    a,b=(verify(path) for path in (left_root,right_root))
    x,y=(m['contract'] for m in (a,b))
    if x['family']!='dfg' or y['family']!='dfg' or (x['physical']!=y['physical'] and intent!='domain'):
        raise ValueError('comparison requires declared DFG contracts and compatible physical identity')
    left,right=(geometry(c['configuration']|dict(last=m['accepted'][1]))
                for c,m in ((x,a),(y,b)))
    return compare(left,right,spool_frames(left_root,left,a['accepted'],kind),
                   spool_frames(right_root,right,b['accepted'],kind),intent=intent)
