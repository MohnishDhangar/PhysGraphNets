"""Verified coarse/fine viewer bundle backed by native thermal trajectories."""
import hashlib
import json
from pathlib import Path
import resource
from shutil import copyfile
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from physgraph.fem.thermal_transfer import TriangleSampler, sample_owned_field
from physgraph.io.manifest import environment_manifest
from physgraph.io.thermal_archive import read_thermal_archive, read_typed_arrays, write_typed_arrays


_FIELDS = ('temperature', 'velocity', 'pressure')
_TOLERANCE = 1e-12


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _at_queries(meta, arrays, name, frame_ids, owners, bary, valid):
    spec = meta['fields'][name]
    values = np.moveaxis(arrays[name][frame_ids], 0, 1)
    sampled = np.zeros((len(owners), len(frame_ids), *values.shape[2:]))
    sampled[valid] = sample_owned_field(arrays[spec['connectivity']], values, owners[valid], bary[valid], spec['degree'])
    return np.moveaxis(sampled, 1, 0)


def _probe_errors(meta, arrays):
    # Direct tabulated shape values at one vertex, one edge midpoint and one interior point.
    coordinates = np.array([[1., 0., 0.], [.5, .5, 0.], [.2, .3, .5]])
    quadratic = np.array([[1., 0., 0., 0., 0., 0.], [0., 0., 0., 1., 0., 0.],
                          [-.12, -.12, 0., .24, .60, .40]])
    nodes, triangles = arrays['points'], arrays['triangles']
    cells = np.unique(np.linspace(0, len(triangles)-1, num=3, dtype=int))
    query = (coordinates @ nodes[triangles[cells]]).reshape(-1, 2)
    owners, bary = TriangleSampler(nodes, triangles).locate(query)
    result = {}
    for name in _FIELDS:
        spec = meta['fields'][name]
        values = arrays[name]
        weights = coordinates if spec['degree'] == 1 else quadratic
        coefficients = values[:, arrays[spec['connectivity']][cells]]
        exact = np.einsum('pi,tci...->tcp...', weights, coefficients)
        expected = exact.reshape((len(values), len(query), *values.shape[2:]))
        actual = _at_queries(meta, arrays, name, np.arange(len(values)), owners, bary, owners >= 0)
        result[name] = float(np.max(np.abs(actual-expected)))
    return result


def _comparison(coarse, fine):
    mc, ac = coarse
    mf, af = fine
    if any(mc[key] != mf[key] for key in ('coordinate_units', 'time_units')):
        raise ValueError('viewer comparison needs common coordinate and time units')
    geometry = af['points']
    vertices = geometry[af['triangles'][:5]]
    outside = geometry.min(axis=0)-(geometry.max(axis=0)-geometry.min(axis=0))
    points = np.vstack((geometry, vertices[:, :2].mean(axis=1), vertices.mean(axis=1), outside))
    coarse_owners, coarse_bary = TriangleSampler(ac['points'], ac['triangles']).locate_masked(points)
    fine_owners, fine_bary = TriangleSampler(geometry, af['triangles']).locate_masked(points)
    valid = (coarse_owners >= 0) & (fine_owners >= 0)
    if not valid[:-1].all() or valid[-1]:
        raise ValueError('heated-channel query geometry or exterior mask mismatch')
    payload = {'query_points': points, 'valid': valid.astype(np.int32)}
    fields, maxima = {}, {}
    for name in _FIELDS:
        sc, sf = mc['fields'][name], mf['fields'][name]
        if any(sc.get(key) != sf.get(key) for key in ('units', 'degree', 'quantity', 'datum')):
            raise ValueError(f'incompatible comparison metadata for {name}')
        times, ic, jf = np.intersect1d(ac[sc['time']], af[sf['time']], assume_unique=True, return_indices=True)
        if not len(times):
            raise ValueError(f'no shared timestamps for {name}')
        if name == 'pressure' and times[0] <= 0.:
            raise ValueError('pressure must start at the first solved time')
        cv = _at_queries(mc, ac, name, ic, coarse_owners, coarse_bary, valid)
        fv = _at_queries(mf, af, name, jf, fine_owners, fine_bary, valid)
        time, ck, fk, error = (name+suffix for suffix in ('_time', '_coarse', '_fine', '_error'))
        payload.update({time: times, ck: cv, fk: fv, error: cv-fv})
        fields[name] = dict(time=time, coarse=ck, fine=fk, error=error, units=sf['units'])
        maxima[name] = float(np.max(np.abs((cv-fv)[:, valid])))
    return payload, fields, maxima


def _source_study(study):
    index = {name: checksum for checksum, name in (line.split(maxsplit=1)
             for line in (study/'SHA256SUMS').read_text().splitlines())}
    if _sha(study/'manifest.json') != index['manifest.json']:
        raise ValueError('thermal study manifest checksum mismatch')
    report = json.loads((study/'manifest.json').read_text())
    if report['metrics']['status'] != 'pass':
        raise ValueError('viewer fixture requires a passing thermal study')
    runs = {row['id']: row for row in report['metrics']['runs']}
    selected = report['config']['comparisons']['channel_space'][-2:]
    for name in selected:
        run = runs[name]
        path = study/name/'trajectory'/'manifest.json'
        checks = report['metrics']['checks'][name]
        if (run['case'] != 'channel' or run['velocity'] != 'numerical' or not checks or not all(checks.values())
                or _sha(path) != index[f'{name}/trajectory/manifest.json']):
            raise ValueError(f'unverified thermal trajectory {name}')
    return report, selected, index


def build_channel_viewer_fixture(study, output):
    study, output = Path(study), Path(output)
    start = perf_counter()
    report, selected, index = _source_study(study)
    coarse, fine = sources = [read_thermal_archive(study/name/'trajectory') for name in selected]
    for (meta, _), run in zip(sources, selected):
        provenance = meta['provenance']
        if (provenance['run']['id'] != run or provenance['source_sha256'] != report['source_sha256']
                or provenance['config_sha256'] != report['config']['config_sha256']):
            raise ValueError(f'thermal provenance mismatch for {run}')
    values, fields, maxima = _comparison(coarse, fine)
    parity = {label: _probe_errors(*source) for label, source in zip(('coarse', 'fine'), sources)}
    if max(error for result in parity.values() for error in result.values()) > _TOLERANCE:
        raise ValueError('native thermal probe parity exceeds tolerance')
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as folder:
        dest = Path(folder)/'bundle'
        dest.mkdir()
        runs = {}
        for label, name, source in zip(('coarse', 'fine'), selected, sources):
            child = dest/label
            child.mkdir()
            original = study/name/'trajectory'
            for filename in ['manifest.json', *(v['path'] for v in source[0]['arrays'].values())]:
                copyfile(original/filename, child/filename)
            runs[label] = dict(manifest=f'{label}/manifest.json', run=name,
                               sha256=index[f'{name}/trajectory/manifest.json'])
        environment = environment_manifest()
        producer = {key: environment[key] for key in ('code_revision', 'source_sha256', 'git_dirty', 'python')}
        manifest = dict(schema=1, artifact='physgraph_viewer_comparison', runs=runs, producer=producer,
            coordinate_units=fine[0]['coordinate_units'], time_units=fine[0]['time_units'],
            source=dict(study_sha256=index['manifest.json'], revision=report['code_revision'],
                        source_sha256=report['source_sha256'], config_sha256=report['config']['config_sha256']),
            query_mesh='fine', comparison='coarse minus fine on common physical query points',
            time_policy='exact intersection of stored physical times for each field',
            invalid_policy='ignore masked samples; their binary payload is zero',
            fields=fields, arrays=write_typed_arrays(dest, values),
            validation=dict(native_probe_max_abs_error=parity, tolerance=_TOLERANCE,
                            max_abs_coarse_minus_fine=maxima, common_points=int(values['valid'].sum()),
                            masked_points=int((values['valid'] == 0).sum())),
            generation_seconds=perf_counter()-start, peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        (dest/'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False)+'\n')
        read_viewer_fixture(dest)
        dest.rename(output)
    return manifest


def read_viewer_fixture(path):
    path = Path(path)
    meta = json.loads((path/'manifest.json').read_text())
    if meta['schema'] != 1 or meta['artifact'] != 'physgraph_viewer_comparison':
        raise ValueError('unsupported viewer comparison schema')
    native = {}
    for label in ('coarse', 'fine'):
        child = meta['runs'][label]
        if child['manifest'] != f'{label}/manifest.json' or _sha(path/child['manifest']) != child['sha256']:
            raise ValueError(f'{label} trajectory manifest checksum mismatch')
        native[label] = read_thermal_archive(path/label)
    arrays = read_typed_arrays(path, meta['arrays'])
    valid = arrays['valid']
    if valid.shape != (len(arrays['query_points']),) or not np.isin(valid, [0, 1]).all():
        raise ValueError('invalid viewer comparison mask')
    for name in _FIELDS:
        field = meta['fields'][name]
        times = arrays[field['time']]
        availability = [values[header['fields'][name]['time']] for header, values in native.values()]
        if not np.array_equal(times, np.intersect1d(*availability, assume_unique=True)):
            raise ValueError(f'invalid shared times for {name}')
        operands = [arrays[field[key]] for key in ('coarse', 'fine', 'error')]
        components = (2,) if name == 'velocity' else ()
        if any(a.shape != (len(times), len(valid), *components) or not np.isfinite(a).all()
               or np.any(a[:, valid == 0]) for a in operands):
            raise ValueError(f'invalid viewer comparison samples for {name}')
        if not np.array_equal(operands[0]-operands[1], operands[2]):
            raise ValueError(f'invalid viewer comparison error for {name}')
    return meta, arrays
