"""Published centerline and heat-transfer observables for the square cavity."""
import numpy as np

from physgraph.fem.geometry import element_geometry
from physgraph.fem.quadrature import interval_rule, triangle_rule
from physgraph.fem.stokes import p2_basis
from physgraph.fem.thermal_transfer import TriangleSampler


def quadratic_centerline_peak(points, field, fixed_axis):
    """Exact maximum of a P2 trace along the structured mesh centerline."""
    selected = np.flatnonzero(np.isclose(points[:, fixed_axis], .5, rtol=0., atol=1e-13))
    coordinate = points[selected, 1-fixed_axis]
    order = np.argsort(coordinate)
    coordinate, values = coordinate[order], field[selected[order]]
    if (len(coordinate) < 3 or len(coordinate) % 2 != 1
            or not np.allclose(coordinate[[0, -1]], [0, 1], rtol=0., atol=1e-13)
            or np.any(np.diff(coordinate) <= 0.)
            or not np.allclose(coordinate[1::2], .5*(coordinate[:-1:2]+coordinate[2::2]), rtol=0., atol=1e-13)):
        raise ValueError('centerline must contain ordered P2 edge endpoints and midpoints')
    a = 2*(values[:-1:2]+values[2::2]-2*values[1::2])
    b = values[2::2]-values[:-1:2]-a
    interior = np.divide(-b, 2*a, out=np.zeros_like(a), where=a < 0)
    interior = np.clip(interior, 0., 1.)
    extrema = a*interior**2+b*interior+values[:-1:2]
    locations = coordinate[:-1:2]+interior*(coordinate[2::2]-coordinate[:-1:2])
    index = int(np.argmax(np.r_[values[::2], extrema]))
    return (float(np.r_[values[::2], extrema][index]),
            float(np.r_[coordinate[::2], locations][index]))


def _midplane_nusselt(space, velocity, temperature):
    mesh = space.mesh
    bounds = np.unique(mesh.nodes[np.isclose(mesh.nodes[:, 0], .5), 1])
    if len(bounds) < 2 or not np.allclose(bounds[[0, -1]], [0., 1.]):
        raise ValueError('cavity midplane must follow mesh edges')
    t, w = interval_rule(4)
    width = np.diff(bounds)
    y = (bounds[:-1, None]+width[:, None]*t).ravel()
    points = np.column_stack((np.full_like(y, .5), y))
    sampler = TriangleSampler(mesh.nodes, mesh.triangles)
    gradients = []
    for direction in (-1., 1.):
        owners, _ = sampler.locate(points+[direction*min(width)*1e-7, 0.])
        gradients.append(np.einsum('qi,qi->q', temperature[mesh.triangles[owners]], sampler.gradients[owners, :, 0]))
    owner, bary = sampler.locate(points)
    phi = p2_basis(bary, np.zeros((3, 2)))[0]
    heat = np.einsum('qi,qi->q', bary, temperature[mesh.triangles[owner]])
    speed = np.einsum('qi,qi->q', phi, velocity[space.cells[owner], 0])
    return float((width[:, None]*w).ravel() @ (speed*heat-.5*(gradients[0]+gradients[1])))


def cavity_observables(trajectory):
    flow, thermal = trajectory.flow, trajectory.thermal
    space, velocity = flow.space, flow.velocity[-1]
    temperature = thermal.temperature[-1]
    mesh = space.mesh
    u_peak, y_peak = quadratic_centerline_peak(space.points, velocity[:, 0], 0)
    v_peak, x_peak = quadratic_centerline_peak(space.points, velocity[:, 1], 1)
    bary, weights = triangle_rule(4)
    phi = p2_basis(bary, np.zeros((3, 2)))[0]
    areas = np.array([element_geometry(mesh.nodes[tri])[0] for tri in mesh.triangles])
    advective = (velocity[space.cells, 0] @ phi.T)*(temperature[mesh.triangles] @ bary.T)
    domain_nu = 1+areas @ (advective @ weights)
    heat = thermal.diagnostics[-1]
    reactions = heat['outward_dirichlet_reaction']
    wall_gradient = heat['outward_conductive_gradient']
    return dict(u_max=u_peak, u_y=y_peak, v_max=v_peak, v_x=x_peak, nu_domain=float(domain_nu),
                nu_midplane=_midplane_nusselt(space, velocity, temperature),
                nu_hot_gradient=-wall_gradient['left'], nu_cold_gradient=wall_gradient['right'],
                nu_hot_reaction=-reactions['left'], nu_cold_reaction=reactions['right'])


def field_rate(trajectory):
    """Maximum coefficient rate at the final step for the steady-state gate."""
    dt = trajectory.thermal.times[-1]-trajectory.thermal.times[-2]
    return {field: float(np.max(np.abs(values[-1]-values[-2]))/dt)
            for field, values in (('velocity', trajectory.flow.velocity),
                                  ('temperature', trajectory.thermal.temperature))}
