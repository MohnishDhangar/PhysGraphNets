"""P2/P1 surface loads for the proposed airfoil Navier–Stokes case."""
import numpy as np

from physgraph.fem.geometry import element_geometry
from physgraph.fem.quadrature import interval_rule
from physgraph.fem.stokes import p2_basis
from physgraph.fem.stokes_boundary import facet_barycentric, stokes_facets


def airfoil_loads(space, velocity, pressure, *, chord, density, viscosity, freestream, quarter_chord):
    """Physical symmetric stress on the body using the outward fluid-domain normal."""
    if velocity.shape != (len(space.points),2) or pressure.shape != (len(space.mesh.nodes),):
        raise ValueError('expected native P2 velocity and P1 pressure')
    if (not np.isfinite(velocity).all() or not np.isfinite(pressure).all()
            or min(chord,density,viscosity,freestream) <= 0):
        raise ValueError('invalid physical field or force scale')
    mesh = space.mesh
    points, weights = interval_rule(3)
    force = np.zeros(2)
    moment = 0.
    pressure_rows = []
    pressure_scale = .5*freestream**2
    scale = density*pressure_scale
    for facet in stokes_facets(mesh):
        if not facet.tag.startswith('airfoil_'):
            continue
        tri = mesh.triangles[facet.cell]
        x = mesh.nodes[tri]
        bary = facet_barycentric(facet, points)
        _, gradient = element_geometry(x)
        _, basis_gradient = p2_basis(bary, gradient)
        grad_u = np.einsum('ic,qij->qcj', velocity[space.cells[facet.cell]], basis_gradient)
        p = bary@pressure[tri]
        stress = density*viscosity*(grad_u+grad_u.transpose(0,2,1))
        traction_body = density*p[:,None]*facet.normal-stress@facet.normal
        positions = bary@x
        offset = positions-np.asarray(quarter_chord, dtype=float)
        force += facet.length*(weights@traction_body)
        moment += facet.length*(weights@(offset[:,0]*traction_body[:,1]-offset[:,1]*traction_body[:,0]))
        pressure_rows.extend(dict(tag=facet.tag, xy=xy.tolist(), cp=float(value/pressure_scale))
                             for xy, value in zip(positions,p,strict=True))
    if not pressure_rows:
        raise ValueError('airfoil surface tags are missing')
    return dict(drag=float(force[0]/(scale*chord)), lift=float(force[1]/(scale*chord)),
                moment=float(moment/(scale*chord**2)), pressure=pressure_rows)
