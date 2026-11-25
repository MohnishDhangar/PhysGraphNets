"""Physical-instance split and paired native FEM fields for the cavity."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix

from physgraph.fem.boussinesq import solve_boussinesq
from physgraph.fem.stokes import p2_basis, taylor_hood_space
from physgraph.fem.thermal_transfer import TriangleSampler
from physgraph.mesh.structured import tagged_unit_square_mesh
from physgraph.physics.cavity import SideHeatedCavity


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def physical_identity(rayleigh, prandtl):
    case = SideHeatedCavity(rayleigh, prandtl)
    values = ('unit-square-side-heated', float(case.rayleigh).hex(), float(case.prandtl).hex())
    return hashlib.sha256(json.dumps(values).encode()).hexdigest()


def validate_split(rows):
    identities = set()
    for row in rows:
        identity = physical_identity(row['rayleigh'], row['prandtl'])
        if identity in identities:
            raise ValueError('repeated physical identity, including across mesh variants')
        identities.add(identity)
        if row['split'] not in ('train', 'development'):
            raise ValueError('unsupported cavity development split')
        coarse, fine = row['coarse'], row['fine']
        if (type(coarse) is not int or type(fine) is not int or coarse < 2
                or fine <= coarse or fine % coarse):
            raise ValueError('require successively nested integer mesh levels')
    if {row['split'] for row in rows} != {'train', 'development'}:
        raise ValueError('both training and development physical cases are required')


@dataclass(frozen=True)
class DiscreteCavity:
    space: object
    times: np.ndarray
    velocity: np.ndarray
    pressure: np.ndarray
    temperature: np.ndarray

    def p2_fields(self, index):
        """Return all channels on P2 points, with P1 fields lifted by edge averages."""
        u = self.velocity[index+1]
        p1 = np.column_stack((self.pressure[index], self.temperature[index+1]))
        space = self.space
        mids = np.zeros((len(space.points)-len(p1), 2))
        for local, (i, j) in enumerate(((0, 1), (1, 2), (2, 0))):
            a, b = space.mesh.triangles[:, i], space.mesh.triangles[:, j]
            mids[space.cells[:, 3+local]-len(p1)] = .5*(p1[a]+p1[b])
        return np.column_stack((u, np.vstack((p1, mids))))


def prolongation(coarse, query_points):
    """Sparse P2 interpolation from native source coefficients."""
    sampler = TriangleSampler(coarse.mesh.nodes, coarse.mesh.triangles)
    owners, bary = sampler.locate(query_points)
    weights, _ = p2_basis(bary, np.zeros((3, 2)))
    rows = np.repeat(np.arange(len(query_points)), 6)
    return coo_matrix((weights.ravel(), (rows, coarse.cells[owners].ravel())),
                      shape=(len(query_points), len(coarse.points))).tocsr()


def write_pairs(rows, *, dt, steps, output):
    validate_split(rows)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    entries = []
    for row in rows:
        identity = physical_identity(row['rayleigh'], row['prandtl'])
        case = SideHeatedCavity(row['rayleigh'], row['prandtl'])
        data = {}
        balances = {}
        for level in ('coarse', 'fine'):
            trajectory = solve_boussinesq(tagged_unit_square_mesh(row[level]), case.problem(),
                                          dt=dt, steps=steps, quadrature_order=4)
            flow, heat = trajectory.flow, trajectory.thermal
            data.update({level+'_times': flow.times, level+'_velocity': flow.velocity,
                         level+'_pressure': flow.pressure, level+'_temperature': heat.temperature})
            balances[level] = dict(weak_divergence=max(d['weak_divergence_residual'] for d in flow.diagnostics),
                heat=max(abs(d['heat_balance_defect']) for d in heat.diagnostics),
                boundary=max(max(d['max_boundary_error'] for d in flow.diagnostics),
                             max(d['prescribed_error'] for d in heat.diagnostics)))
            if max(balances[level].values()) > 1e-8:
                raise RuntimeError('paired numerical trajectory failed discrete verification')
        file = output/(identity+'.npz')
        np.savez_compressed(file, **data)
        entries.append(dict(row, identity=identity, artifact=file.name, sha256=digest(file),
                            discrete_checks=balances))
    manifest = dict(schema=1, dt=dt, steps=steps, cases=entries, precision='float64',
                    time_policy='velocity and temperature include t=0; pressure starts at the first solved time',
                    velocity_basis='P2', scalar_basis='P1', pressure_gauge='mean_zero')
    (output/'dataset.json').write_text(json.dumps(manifest, indent=2, allow_nan=False)+'\n')
    return manifest


def load_pairs(directory):
    directory = Path(directory)
    manifest = json.loads((directory/'dataset.json').read_text())
    if manifest['schema'] != 1:
        raise ValueError('unsupported cavity dataset')
    validate_split(manifest['cases'])
    times = manifest['dt']*np.arange(manifest['steps']+1)
    for row in manifest['cases']:
        identity = physical_identity(row['rayleigh'], row['prandtl'])
        if row['identity'] != identity or row['artifact'] != identity+'.npz':
            raise ValueError('invalid cavity dataset identity')
        path = directory/row['artifact']
        if digest(path) != row['sha256']:
            raise ValueError('cavity dataset checksum mismatch')
        with np.load(path, allow_pickle=False) as data:
            levels = []
            for name in ('coarse', 'fine'):
                space = taylor_hood_space(tagged_unit_square_mesh(row[name]))
                nt, nv, m = len(space.mesh.nodes), len(space.points), len(times)
                arrays = {key: data[name+'_'+key] for key in ('times', 'velocity', 'pressure', 'temperature')}
                shapes = dict(times=(m,), velocity=(m, nv, 2), pressure=(m-1, nt), temperature=(m, nt))
                if any(a.dtype != np.float64 or a.shape != shapes[key] or not np.isfinite(a).all()
                       for key, a in arrays.items()) or not np.array_equal(arrays['times'], times):
                    raise ValueError('invalid cavity trajectory array or timestamp')
                levels.append(DiscreteCavity(space, **arrays))
        yield row, *levels
