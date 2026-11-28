import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from physgraph.fem.stokes import taylor_hood_space
from physgraph.fem.thermal_transfer import TriangleSampler
from physgraph.io.thermal_archive import write_thermal_archive
from physgraph.io.viewer_fixture import build_channel_viewer_fixture, read_viewer_fixture
from physgraph.mesh.structured import tagged_unit_square_mesh


def _study(output):
    runs = []
    checksums = {}
    def record(path):
        checksums[path.relative_to(output)] = hashlib.sha256(path.read_bytes()).hexdigest()

    for n in (2, 4):
        run = dict(id=f'numerical_space_{n}', n=n, case='channel', velocity='numerical')
        runs.append(run)
        mesh = tagged_unit_square_mesh(n)
        space = taylor_hood_space(mesh)
        times = np.array([0., .05, .10])
        x, y = mesh.nodes.T
        px, py = space.points.T
        temperature = np.array([300.+x-y+t for t in times])
        pressure = np.array([(1.+t)*x for t in times[1:]])
        velocity = np.array([np.column_stack((px**2+py+t, px-py**2)) for t in times])
        counters = {key: dict.fromkeys(mesh.boundary_edge_tags, 0.) for key in (
            'outward_conductive_gradient', 'outward_dirichlet_reaction', 'outward_advective',
            'outward_conductive_prescribed')}
        heat = SimpleNamespace(times=times, temperature=temperature, diagnostics=[counters]*2)
        flow = SimpleNamespace(times=times, space=space, pressure=pressure, velocity=velocity)
        dest = output/run['id']/'trajectory'
        write_thermal_archive(dest, mesh, heat, flow, dict(run=run, source_sha256='source', config_sha256='conf'))
        record(dest/'manifest.json')
    names = [run['id'] for run in runs]
    manifest = output/'manifest.json'
    manifest.write_text(json.dumps(dict(code_revision='revision', source_sha256='source',
        config=dict(config_sha256='conf', comparisons=dict(channel_space=names)),
        metrics=dict(status='pass', runs=runs, checks={name: {'independent_field': True} for name in names}))))
    record(manifest)
    (output/'SHA256SUMS').write_text(''.join(f'{sha}  {path}\n' for path, sha in checksums.items()))


def test_viewer_preserves_native_polynomials_times_and_masks(tmp_path):
    study, path = tmp_path/'study', tmp_path/'fixture'
    _study(study)
    build_channel_viewer_fixture(study, path)
    meta, arrays = read_viewer_fixture(path)
    valid = arrays['valid'].astype(bool)
    assert valid[:-1].all() and not valid[-1]
    np.testing.assert_array_equal(arrays['pressure_time'], [.05, .10])
    assert arrays['velocity_time'][0] == arrays['temperature_time'][0] == 0.
    x, y = arrays['query_points'][valid].T
    np.testing.assert_allclose(arrays['velocity_coarse'][1, valid, 0], x*x+y+.05, atol=1e-14)
    for field in meta['fields'].values():
        np.testing.assert_allclose(arrays[field['error']], 0., rtol=0., atol=1e-12)
    assert meta['validation']['native_probe_max_abs_error']['fine']['velocity'] <= 1e-14
    assert meta['runs']['coarse']['manifest'] == 'coarse/manifest.json'
    with pytest.raises(FileExistsError):
        build_channel_viewer_fixture(study, path)


@pytest.mark.parametrize('relative', ['pressure_error.bin', 'fine/temperature.bin', 'coarse/manifest.json'])
def test_viewer_rejects_corrupt_bundle(tmp_path, relative):
    study, path = tmp_path/'study', tmp_path/'fixture'
    _study(study)
    build_channel_viewer_fixture(study, path)
    file = path/relative
    raw = file.read_bytes()
    file.write_bytes(bytes([raw[0] ^ 1])+raw[1:])
    with pytest.raises(ValueError, match='checksum'):
        read_viewer_fixture(path)


def test_mask_distinguishes_solid_hole_and_known_cell():
    mesh = tagged_unit_square_mesh(4)
    cells = mesh.triangles
    middle = mesh.nodes[cells].mean(axis=1)
    keep = ~np.all((middle > .25) & (middle < .75), axis=1)
    sampler = TriangleSampler(mesh.nodes, cells[keep])
    points = np.array([[.5, .5], [-.1, .5], [.1, .1]])
    owners, bary = sampler.locate_masked(points)
    np.testing.assert_array_equal(owners < 0, [True, True, False])
    np.testing.assert_array_equal(bary[:2], np.zeros((2, 3)))
