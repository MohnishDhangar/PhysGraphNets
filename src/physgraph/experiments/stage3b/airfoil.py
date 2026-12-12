"""Airfoil sign controls, wall shear and bounded wake diagnostics."""
from functools import cached_property

import numpy as np

from physgraph.evaluation.airfoil_flow import airfoil_loads
from physgraph.fem.flow_transfer import field_interpolator
from physgraph.fem.geometry import element_geometry
from physgraph.fem.stokes import p2_basis,taylor_hood_space
from physgraph.fem.stokes_boundary import facet_barycentric,stokes_facets

from .geometry import reflect_airfoil


class AirfoilDiagnostics:
    def __init__(self,angle):
        self.axis=np.array([np.cos(np.deg2rad(angle)),-np.sin(np.deg2rad(angle))])
        self.space=None

    def __call__(self,space,u,p):
        if self.space is None:
            self.space=space
        facets,cells,basis,normals,x,spacing=self.wall
        gradient=np.einsum('eic,eid->ecd',u[cells],basis)
        symmetric=gradient+gradient.transpose(0,2,1)
        shear=-.001*np.einsum('ecd,ed,c->e',symmetric,normals,self.axis)
        surface={}
        for tag in ('airfoil_upper','airfoil_lower'):
            ids=np.flatnonzero(facets==tag)
            ordered=ids[np.argsort(x[ids])]
            vals=shear[ordered]
            crossings=np.flatnonzero((vals[:-1]<0)!=(vals[1:]<0))
            surface[tag]=dict(chord_position=x[ordered].tolist(), tangential_traction=vals.tolist(),
                shear_zero_brackets=[x[ordered[i:i+2]].tolist() for i in crossings],
                minimum_first_cell_normal_height=float(spacing[ordered].min()))
        matrix,points=self.wake
        velocity=matrix@u
        return dict(wall_shear=surface,wake_probe=dict(xy=points.tolist(),velocity=velocity.tolist(),
                   minimum_streamwise=float(velocity[:,0].min())))

    @cached_property
    def wall(self):
        rows=[]
        for face in stokes_facets(self.space.mesh):
            if not face.tag.startswith('airfoil_'):
                continue
            tri=self.space.mesh.nodes[self.space.mesh.triangles[face.cell]]
            area,g=element_geometry(tri)
            b=facet_barycentric(face,np.array([.5]))
            rows.append((face.tag,self.space.cells[face.cell],p2_basis(b,g)[1][0],
                         face.normal,float((b@tri@self.axis)[0]+.5),2*area/face.length))
        return tuple(np.asarray(x) for x in zip(*rows,strict=True))

    @cached_property
    def wake(self):
        points=np.array([(x,y) for x in (.75,1.,1.5,2.) for y in np.linspace(-.5,.5,21)])
        return field_interpolator(self.space,points,2),points


def sign_control(mesh):
    """Reflect a manufactured pressure ramp and verify the analytic traction sign."""
    left,right=(taylor_hood_space(m) for m in (mesh,reflect_airfoil(mesh)))
    loads=[airfoil_loads(s,np.zeros((len(s.points),2)),s.mesh.nodes[:,1],
                         chord=1.,density=1.,viscosity=.001,freestream=1.,
                         quarter_chord=(-.25,0.)) for s in (left,right)]
    a,b=loads
    # p=y and zero velocity give -2*body_area in normalized lift on a reflected polygon.
    mask=np.char.startswith(mesh.boundary_edge_tags.astype(str),'airfoil_')
    x,y=mesh.nodes[mesh.boundary_edges[mask]].transpose(1,0,2)
    area=abs(.5*np.sum(x[:,0]*y[:,1]-x[:,1]*y[:,0]))
    for result in (a,b):
        if not np.allclose([result['drag'],result['lift']],[0.,-2*area],rtol=1e-11,atol=1e-12):
            raise ValueError('manufactured airfoil pressure load sign failed')
    return dict(manufactured_pressure='p=y', expected_lift=-2*area,
                original={k:a[k] for k in ('drag','lift','moment')},
                reflected={k:b[k] for k in ('drag','lift','moment')})


def stationarity(rows,*, window_s=2., tolerance=.001):
    """Predeclared screening of successive post-ramp windows and observed cycles."""
    if not rows:
        return dict(status='insufficient post-ramp data')
    last=rows[-1]['diagnostics']['time_s']
    if last-2*window_s<4:
        return dict(status='insufficient post-ramp data')
    windows=[[r for r in rows if last-(2-i)*window_s<r['diagnostics']['time_s']<=last-(1-i)*window_s]
             for i in (0,1)]
    dt=rows[-1]['diagnostics']['time_s']-rows[-2]['diagnostics']['time_s'] if len(rows)>1 else float('inf')
    if any(len(w)<max(5,round(window_s/dt)-1) for w in windows):
        return dict(status='insufficient contiguous windows')
    stats={}
    stable=True
    for key in ('drag','lift','moment'):
        values=[np.array([r['load'][key] for r in w]) for w in windows]
        means=[float(v.mean()) for v in values]
        amplitudes=[float(np.ptp(v)) for v in values]
        stats[key]=dict(mean=means,peak_to_peak=amplitudes)
        stable &= abs(means[1]-means[0])<=tolerance and max(amplitudes)<=tolerance
    lift=np.array([r['load']['lift'] for r in rows if r['diagnostics']['time_s']>=4])
    times=np.array([r['diagnostics']['time_s'] for r in rows if r['diagnostics']['time_s']>=4])
    centered=lift-lift[-max(5,round(window_s/dt)):].mean()
    hits=np.flatnonzero((centered[:-1]<=0)&(centered[1:]>0))
    crossing=times[hits]-centered[hits]*(times[hits+1]-times[hits])/(centered[hits+1]-centered[hits])
    cycles=np.diff(crossing)[-5:]
    amplitude=np.array([np.ptp(lift[i:j+1]) for i,j in zip(hits[:-1],hits[1:])][-5:])
    means=np.array([lift[i:j+1].mean() for i,j in zip(hits[:-1],hits[1:])][-5:])
    settled=(len(cycles)==5 and float(amplitude.mean())>tolerance and
             np.ptp(cycles)<=.05*cycles.mean() and np.ptp(amplitude)<=.05*amplitude.mean()
             and np.ptp(means)<=tolerance)
    status='steady screen passed' if stable else 'settled lift cycles screened' if settled else 'unresolved'
    return dict(status=status, absolute_coefficient_tolerance=tolerance, window_s=window_s,
                last_time=last, statistics=stats, periods=cycles.tolist(),
                lift_cycle_amplitudes=amplitude.tolist(),lift_cycle_means=means.tolist())
