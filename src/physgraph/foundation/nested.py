"""Independent same-domain check for parent–child bulk errors on actual states."""
import numpy as np
from physgraph.experiments.stage3b.geometry import signed_areas
from physgraph.fem.flow_transfer import field_interpolator
from physgraph.fem.quadrature import triangle_rule
from physgraph.fem.stokes import p2_basis
from .records import require


def bulk(child,parent,*,owner=None):
    p,h = parent.domain.space,child.domain.space
    if owner is None:
        require(np.array_equal(h.mesh.nodes,p.points),'incompatible refinement')
    else:
        require(len(owner)==len(h.cells) and np.min(owner)>=0 and np.max(owner)<len(p.cells),
                'incompatible cell ownership')
        allowed = p.points[p.cells[owner]]
        sites = h.mesh.nodes[h.mesh.triangles]
        require(all((allowed == xy[:,None,:]).all(axis=2).any(axis=1).all()
                    for xy in sites.transpose(1,0,2)),'vertex outside nesting')
        total = np.bincount(owner,weights=signed_areas(h.mesh),minlength=len(p.cells))
        require(np.max(abs(total-signed_areas(p.mesh)))<1e-15,'incomplete child area')
    area = signed_areas(h.mesh)
    q,w = triangle_rule(4)
    phi = p2_basis(q,np.zeros((3,2)))[0]
    # An independent local mass matrix on each child integrates a degree-four difference.
    mass = phi.T@(w[:,None]*phi)
    pressure_mass = (np.eye(3)+1)/12
    interp = field_interpolator(p,h.points,2)
    pressure = field_interpolator(p,h.mesh.nodes,1)
    rows = []
    for j,(s,r) in enumerate(zip(child.samples,parent.samples,strict=True)):
        require(s['time']==r['time'],'mismatched sample')
        a,b = child.state(j),parent.state(j)
        u = (a['velocity']-interp@b['velocity'])[h.cells]
        v = (a['pressure']-pressure@b['pressure'])[h.mesh.triangles]
        e = np.sum((mass@u)*u,axis=(1,2))
        f = np.sum((v@pressure_mass)*v,axis=1)
        rows.append([np.sqrt(area@e/area.sum()),np.sqrt(area@f/area.sum())])
    return np.array(rows)
