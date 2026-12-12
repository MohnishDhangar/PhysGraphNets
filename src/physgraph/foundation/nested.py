"""Independent same-domain check for parent–child bulk errors on actual states."""
import numpy as np
from physgraph.experiments.stage3b.geometry import signed_areas
from physgraph.fem.flow_transfer import field_interpolator
from physgraph.fem.quadrature import triangle_rule
from physgraph.fem.stokes import p2_basis
from .records import require


def bulk(child,parent):
    p,h = parent.domain.space,child.domain.space
    require(np.array_equal(h.mesh.nodes,p.points),'incompatible refinement')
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
