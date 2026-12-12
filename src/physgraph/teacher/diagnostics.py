"""Signed native-boundary loads and mixed finite-element checks."""
import numpy as np
from physgraph.experiments.stage3a_airfoil import TraceFlux
from physgraph.experiments.stage3b.scoring import outlet
from physgraph.fem.flow_operators import FlowOperators
from physgraph.fem.geometry import element_geometry
from physgraph.fem.quadrature import interval_rule
from physgraph.fem.stokes import p2_basis
from physgraph.fem.stokes_boundary import facet_barycentric,stokes_facets


class Diagnostics:
    def __init__(self, space, case):
        self.case, self.space = case,space
        self.trace = TraceFlux(space,case)
        self.outlet = outlet(space)
        self.ops = FlowOperators(space,case.viscosity,4,'laplacian')
        self.fixed = np.unique(np.concatenate(list(self.trace.prescribed.values())))
        facets = [f for f in stokes_facets(space.mesh) if f.tag=='obstacle']
        self.cells = np.asarray([space.cells[f.cell] for f in facets])
        self.tri = np.asarray([space.mesh.triangles[f.cell] for f in facets])
        self.normals = np.asarray([f.normal for f in facets])
        q,w = interval_rule(3)
        self.w = np.asarray([f.length*w for f in facets])
        self.bary = np.stack([facet_barycentric(f,q) for f in facets])
        xy = space.mesh.nodes[self.tri]
        self.wall_xy = self.bary@xy
        self.arm = self.wall_xy-case.spec['loads']['origin']
        self.grad_n = np.stack([p2_basis(b,element_geometry(t)[1])[1]@f.normal
                                for b,t,f in zip(self.bary,xy,facets,strict=True)])
        self.heights = np.array([2*element_geometry(t)[0]/f.length for t,f in zip(xy,facets,strict=True)])
        self.axes = np.asarray([case.spec['loads'][k] for k in ('drag','lift')])

    def wall_gradient(self,u):
        return self.grad_n@u[self.cells]

    def load_components(self,u,p):
        ph=np.einsum('eqi,ei->eq',self.bary,p[self.tri])
        factor=self.case.density/self.case.force_scale
        parts={'pressure':ph[:,:,None]*self.normals[:,None],
               'viscous':-self.case.viscosity*self.wall_gradient(u)}
        result={}
        for label,traction in parts.items():
            force=factor*np.einsum('eq,eqi->i',self.w,traction)
            result[f'{label}_drag'],result[f'{label}_lift']=map(float,self.axes@force)
        return result

    def evaluate(self,u,p,time):
        du = self.grad_n@u[self.cells]
        ph = np.einsum('eqi,ei->eq',self.bary,p[self.tri])
        traction = (ph[:,:,None]*self.normals[:,None]-self.case.viscosity*du)*self.case.density
        coeff = traction*self.w[:,:,None]/self.case.force_scale
        drag,lift = self.axes@coeff.sum(axis=(0,1))
        moment = (self.arm[:,:,0]*coeff[:,:,1]-self.arm[:,:,1]*coeff[:,:,0]).sum()/self.case.scales[1]
        div = self.ops.divergence@u.T.ravel()
        return dict(drag=float(drag),lift=float(lift),moment=float(moment),
                    weak_divergence=float(np.linalg.norm(div/np.sqrt(self.ops.pressure_integrals))),
                    **self.trace.evaluate(u,time),**self.outlet(u))
