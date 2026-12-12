"""Mask sensitivity witness using physical-region quadrature, secondary only."""
import numpy as np
from scipy.sparse import csr_matrix
from physgraph.fem.quadrature import interval_rule
from physgraph.teacher.case import Channel
from .records import require


def uniform(n):
    q,w = interval_rule(2)
    return ((np.arange(n)[:,None]+q)/n).ravel(),np.tile(w,n)/n


def rules(case,level):
    """Gauss panels on the rectangle and radial rays from the polygon to a circle."""
    x,wx = uniform(90*level)
    y,wy = uniform(25*level)
    xy = np.array(np.meshgrid(.28+.72*x,.1+.2*y)).reshape(2,-1).T
    yield 'wake',xy,(.72*.2*wy[:,None]*wx).ravel()
    v = Channel.polygon(case)-case.center
    det = np.linalg.det(np.stack((v,np.roll(v,-1,axis=0)),axis=1))
    require(len(v)==32 and min(det)>0,'requires the frozen star-shaped ellipse')
    s,ws = interval_rule(8*level)
    z,wz = uniform(24*level)
    b = v[:,None]*(1-s[:,None])+np.roll(v,-1,axis=0)[:,None]*s[:,None]
    width = .11/np.linalg.norm(b,axis=2)-1
    require(width.min()>0,'polygon outside mask')
    radius = 1+width[:,:,None]*z
    points = case.center+radius[...,None]*b[:,:,None]
    weights = (det[:,None,None]*ws[None,:,None]*wz*radius*width[:,:,None])
    require(abs(weights.sum()-(np.pi*.11**2-det.sum()/2))<1e-13,'disk area')
    yield 'near_body',points.reshape(-1,2),weights.ravel()


def maps(space,xy):
    """Locate the actual triangles by trapezoid map. Reject solid or exterior points."""
    from matplotlib.tri import Triangulation
    m = space.mesh
    ids = Triangulation(*m.nodes.T,triangles=m.triangles).get_trifinder()(*xy.T)
    require(min(ids)>=0,'outside fluid in physical-region rule')
    triangles = m.triangles[ids]
    a,b,c = np.moveaxis(m.nodes[triangles],1,0)
    tail = np.linalg.solve(np.stack((b-a,c-a),axis=2),(xy-a)[...,None])[...,0]
    L = np.column_stack((1-tail.sum(axis=1),tail))
    require(L.min()>=-1e-10,'wrong quadrature owner')
    N = np.hstack((L*(2*L-1),4*L*np.roll(L,-1,axis=1)))

    def sparse(phi,ids,n):
        size = phi.shape[1]
        return csr_matrix((phi.ravel(),ids.ravel(),np.arange(len(xy)+1)*size),shape=(len(xy),n))
    return sparse(N,space.cells[ids],len(space.points)),sparse(L,triangles,len(m.nodes))


def sensitivity(a,b):
    result = {}
    for level in (1,2):
        regions = list(rules(a.domain.case,level))
        points = np.vstack([xy for _,xy,_ in regions])
        lhs,rhs = (maps(s.domain.space,points) for s in (a,b))
        weights = np.zeros((len(regions),len(points)))
        start = 0
        for i,(_,xy,w) in enumerate(regions):
            weights[i,start:start+len(w)] = w/w.sum()
            start += len(w)
        data = []
        for j in range(200):
            u,v = a.state(j),b.state(j)
            delta = lhs[0]@u['velocity']-rhs[0]@v['velocity']
            pressure = lhs[1]@u['pressure']-rhs[1]@v['pressure']
            data.append(weights@np.column_stack((np.sum(delta**2,axis=1),pressure**2)))
        data = np.array(data)
        summary = {}
        for k,sl in [('full',slice(None)),('startup',slice(25)),('late',slice(149,None))]:
            rms = np.sqrt(data[sl].mean(axis=0))
            summary[k] = {name+'.'+q:rms[i,j] for i,(name,_,_) in enumerate(regions)
                          for j,q in enumerate(('velocity','pressure'))}
        result[str(level)] = dict(sites={name:len(w) for name,_,w in regions},rms=summary)
    return result
