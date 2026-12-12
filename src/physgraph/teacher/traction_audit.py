"""Independent Cartesian polynomial reconstruction of the body conormal."""
import numpy as np


def polynomials(xy):
    x,y=xy.T
    return np.column_stack((1+0*x,x,y,x*x,x*y,y*y))


class TractionAudit:
    def __init__(self,space,case):
        mesh=space.mesh
        edges=mesh.boundary_edges[mesh.boundary_edge_tags=='obstacle']
        vertices=mesh.nodes[edges]
        mid=vertices.mean(axis=1)
        angle=np.arctan2(*(mid-case.center).T[::-1])
        self.order=np.argsort(angle)
        self.angle=angle[self.order]
        self.edges=edges[self.order]
        self.vertices=vertices[self.order]
        tangent=self.vertices[:,1]-self.vertices[:,0]
        self.length=np.linalg.norm(tangent,axis=1)
        normal=tangent[:,[1,0]]*[1,-1]/self.length[:,None]
        cross=np.linalg.det(self.vertices-case.center)
        self.area=-cross.sum()/2
        if self.area<=0:
            raise ValueError('obstacle must have clockwise fluid-left orientation')
        self.dofs=[]
        self.derivatives=[]
        q,w=np.polynomial.legendre.leggauss(4)
        self.q=(q+1)/2
        self.w=self.length[:,None]*w/2
        self.normal=normal
        self.points=self.vertices[:,0,None]+self.q[None,:,None]*tangent[:,None]
        self.owner=[]
        for edge,center,n,xy in zip(self.edges,mid[self.order],normal,self.points,strict=True):
            owned=np.where(np.isin(mesh.triangles,edge).sum(axis=1)==2)[0]
            if len(owned)!=1:
                raise ValueError('expected one fluid-side owner cell')
            cell=int(owned[0])
            if np.dot(mesh.nodes[mesh.triangles[cell]].mean(axis=0)-center,n)>=0:
                raise ValueError('normal points into fluid')
            self.owner.append(cell)
            dofs=space.cells[cell]
            self.dofs.append(dofs)
            scale=np.linalg.norm(space.points[dofs]-center,axis=1).max()
            matrix=polynomials((space.points[dofs]-center)/scale)
            x,y=((xy-center)/scale).T
            nx,ny=n
            derivative=np.column_stack((0*x,nx+0*x,ny+0*x,2*x*nx,x*ny+y*nx,2*y*ny))/scale
            self.derivatives.append(np.linalg.solve(matrix.T,derivative.T).T)
        self.dofs=np.asarray(self.dofs)
        self.derivatives=np.asarray(self.derivatives)
        self.case=case
        self.axes=np.asarray([case.spec['loads'][k] for k in ('drag','lift')])

    def evaluate(self,u,p):
        pressure=(1-self.q)*p[self.edges[:,0],None]+self.q*p[self.edges[:,1],None]
        gradient=self.derivatives@u[self.dofs]
        alpha=self.case.density/self.case.force_scale
        fp=alpha*self.w[...,None]*pressure[...,None]*self.normal[:,None]
        fv=-alpha*self.case.viscosity*self.w[...,None]*gradient
        arm=self.points-np.asarray(self.case.spec['loads']['origin'])
        force=fp+fv
        moment=np.sum(arm[...,0]*force[...,1]-arm[...,1]*force[...,0])/self.case.scales[1]
        return dict(pressure=pressure,gradient=gradient,pressure_force=fp.sum(axis=1)@self.axes.T,
                    viscous_force=fv.sum(axis=1)@self.axes.T,moment=float(moment))

    def body_dofs(self,space):
        trace_points=np.vstack((self.vertices.reshape(-1,2),self.vertices.mean(axis=1)))
        from scipy.spatial import cKDTree
        distances,ids=cKDTree(space.points).query(trace_points)
        if distances.max()>1e-12:
            raise ValueError('body trace DOFs do not match the facets')
        return np.unique(ids)


def body_reaction(domain,audit,u,p,previous,older,dt):
    """Weak discrete fluid reaction for zero forcing and natural outlet."""
    ops=domain.diag.ops
    packed=u.T.ravel()
    derivative=((1.5*u-2*previous+.5*older)/dt).T.ravel()
    residual=ops.mass@derivative+ops.convection(packed)+ops.viscous@packed+ops.divergence.T@p
    body=audit.body_dofs(domain.space)
    force=-residual.reshape(2,-1)[:,body].sum(axis=1)*domain.case.density/domain.case.force_scale
    return audit.axes@force
