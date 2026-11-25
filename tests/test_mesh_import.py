import json
import numpy as np
import pytest
from physgraph.io.mesh_import import load_mesh, save_mesh, validate_payload
from physgraph.mesh.structured import tagged_unit_square_mesh


def payload():
    mesh = tagged_unit_square_mesh(3)
    return dict(schema_version=1, artifact='triangular_mesh', nodes=mesh.nodes.tolist(),
                triangles=mesh.triangles.tolist(), boundary_edges=mesh.boundary_edges.tolist(),
                boundary_tags=mesh.boundary_edge_tags.tolist())


def test_roundtrip_orientation_materials_and_reference_patch(tmp_path):
    p = payload(); p['material_regions'] = [2]*len(p['triangles'])
    p['triangles'][0].reverse()
    with pytest.raises(ValueError, match='positive'):
        validate_payload(p)
    imported = validate_payload(p, orient=True)
    save_mesh(tmp_path/'mesh.json', imported)
    other = load_mesh(tmp_path/'mesh.json')
    assert len(other.source_sha256) == 64
    np.testing.assert_array_equal(other.material_regions, 2)
    from physgraph.physics.diffusion import get_elliptic_case
    from physgraph.fem.elliptic import solve
    case = get_elliptic_case('affine_diffusion')
    fem = solve(other.mesh, case.problem)
    np.testing.assert_allclose(fem.values, case.reference.exact(other.mesh.nodes), atol=1e-13)
    with pytest.raises(FileExistsError):
        save_mesh(tmp_path/'mesh.json', imported)


def test_gmsh_noncontiguous_ids_and_tags(tmp_path):
    text = '''$MeshFormat
2.2 0 8
$EndMeshFormat
$PhysicalNames
1
1 7 "wall"
$EndPhysicalNames
$Nodes
4
10 0 0 0
20 1 0 0
30 1 1 0
40 0 1 0
$EndNodes
$Elements
6
1 1 2 7 1 10 20
2 1 2 7 1 20 30
3 1 2 7 1 30 40
4 1 2 7 1 40 10
5 2 2 9 1 10 20 30
6 2 2 9 1 10 30 40
$EndElements
'''
    path = tmp_path/'mesh.msh'; path.write_text(text)
    result = load_mesh(path)
    assert set(result.mesh.boundary_edge_tags) == {'wall'}
    np.testing.assert_array_equal(result.material_regions, [9, 9])
    assert result.quality['area'] == 1
    path.write_text(text.replace('2.2 0 8', '4.1 0 8'))
    with pytest.raises(ValueError, match='ASCII Gmsh'):
        load_mesh(path)


@pytest.mark.parametrize('change', ['float_indices', 'missing_edge', 'region_shape', 'unknown_schema'])
def test_reject_invalid_mesh_payload(change):
    p = payload()
    if change == 'float_indices':
        p['triangles'][0][0] = .5
    elif change == 'missing_edge':
        p['boundary_edges'].pop(); p['boundary_tags'].pop()
    elif change == 'region_shape':
        p['material_regions'] = [1]
    else:
        p['schema_version'] = 2
    with pytest.raises(ValueError):
        validate_payload(p)
