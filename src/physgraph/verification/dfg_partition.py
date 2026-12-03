"""Verify distributed DFG layout and a manufactured boundary-force integral."""
import numpy as np
from scipy.spatial import cKDTree

from physgraph.fem.stokes import taylor_hood_space
from physgraph.mesh.cylinder_flow import cylinder_flow_mesh
from physgraph.mesh.quality import mesh_quality
from physgraph.physics.cylinder_flow import CylinderFlowCase


def _ordering(space, coordinates, comm):
    local = space.dofmap.index_map.size_local
    coordinates = coordinates[:, :2]
    if len(np.unique(coordinates, axis=0)) != len(coordinates):
        raise ValueError('canonical coordinate identity is ambiguous')
    distances, owned = cKDTree(coordinates).query(space.tabulate_dof_coordinates()[:local,:2], k=2)
    if np.any(distances[:,0] > 1e-13) or np.any(distances[:,1] <= 1e-13):
        raise ValueError('missing or ambiguous distributed DOF coordinate')
    owned = owned[:,0]
    partitions = comm.allgather(owned)
    if not np.array_equal(np.sort(np.concatenate(partitions)), np.arange(len(coordinates))):
        raise ValueError('owned distributed DOFs do not reconstruct canonical native order')
    return [len(partition) for partition in partitions]


def probe(level):
    import basix.ufl
    from physgraph.fem.split_flow import _JIT
    from dolfinx import fem, mesh as dxmesh
    from mpi4py import MPI
    import ufl

    comm = MPI.COMM_WORLD
    native = cylinder_flow_mesh(CylinderFlowCase(), level)
    canonical = taylor_hood_space(native)
    element = ufl.Mesh(basix.ufl.element('Lagrange','triangle',1,shape=(2,)))
    cells = native.triangles if comm.rank == 0 else np.empty((0,3), dtype=np.int64)
    points = native.nodes if comm.rank == 0 else np.empty((0,2), dtype=np.float64)
    domain = dxmesh.create_mesh(comm, cells, element, points)
    index = domain.topology.index_map(2)
    owned_cells = domain.topology.original_cell_index[:index.size_local]
    partitions = comm.allgather(owned_cells)
    if not np.array_equal(np.sort(np.concatenate(partitions)), np.arange(len(native.triangles))):
        raise ValueError('distributed cell ownership differs from supplied mesh')
    velocity = fem.functionspace(domain, ('Lagrange',2,(2,)))
    pressure = fem.functionspace(domain, ('Lagrange',1))
    pv = _ordering(velocity, canonical.points, comm)
    pp = _ordering(pressure, native.nodes, comm)
    domain.topology.create_connectivity(1,2)
    all_facets = dxmesh.exterior_facet_indices(domain.topology)
    locations = dxmesh.entities_to_geometry(domain, 1, all_facets, False)
    ids = domain.geometry.input_global_indices[locations]
    lookup = {tuple(sorted(edge)): tag for edge, tag in zip(native.boundary_edges, native.boundary_edge_tags, strict=True)}
    tags = [lookup[tuple(sorted(edge))] for edge in ids]
    if comm.allreduce(len(tags)) != len(native.boundary_edges):
        raise ValueError('distributed exterior facet coverage differs')
    cylinder = all_facets[np.asarray(tags) == 'cylinder']
    markers = dxmesh.meshtags(domain, 1, cylinder, np.ones(len(cylinder), dtype=np.int32))
    ds = ufl.Measure('ds', domain=domain, subdomain_data=markers)
    point = ufl.SpatialCoordinate(domain)
    normal = ufl.FacetNormal(domain)
    forces = [comm.allreduce(fem.assemble_scalar(fem.form(point[0]*normal[axis]*ds(1), jit_options=_JIT))) for axis in (0,1)]
    area = -min(mesh_quality(native)['boundary_signed_areas'])
    np.testing.assert_allclose(forces, [-area,0.], rtol=0., atol=1e-12)
    return dict(level=level, ranks=comm.size, cell_counts=[len(part) for part in partitions],
                p2_node_counts=pv, p1_node_counts=pp, cylinder_force=forces, expected_force=[-area,0.])
