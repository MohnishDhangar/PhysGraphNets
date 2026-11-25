"""Deterministic development pools for the existing scalar mesh contract."""
import hashlib
import json

import numpy as np

from physgraph.datasets.pignn import build_instance


FAMILIES = ('square', 'graded_square', 'annulus', 'cylinder', 'airfoil')
MODES = {
    'square': ('dirichlet', 'right_neumann'),
    'annulus': ('dirichlet', 'inner_neumann', 'outer_neumann'),
    'cylinder': ('dirichlet', 'cylinder_neumann', 'outer_neumann'),
    'airfoil': ('dirichlet', 'airfoil_neumann', 'farfield_neumann'),
}


def specifications(seed, count):
    """Return interleaved families, with independently stratified BC categories."""
    rng = np.random.default_rng(seed)

    def draw(low, high):
        return round(float(rng.uniform(low, high)), 8)

    for index in range(count):
        for category in FAMILIES:
            family = 'square' if category == 'graded_square' else category
            mode = MODES[family][index % len(MODES[family])]
            if family == 'square':
                geometry = {'grading': draw(1.15, 1.7)} if category == 'graded_square' else {}
                physics = dict(offset=draw(.75, 1.5), slope_x=draw(.15, .7), slope_y=draw(-.5, -.05),
                               amplitude_1=draw(.3, .9), amplitude_2=draw(-.25, .25),
                               diffusion_base=draw(.65, 1.55), diffusion_x=draw(.05, .7),
                               diffusion_y=draw(.05, .7), reaction=draw(.1, .8), boundary_mode=mode)
            else:
                key, limits = {'annulus': ('inner_radius', (.32, .6)),
                               'cylinder': ('radius', (.22, .36)),
                               'airfoil': ('thickness', (.095, .145))}[family]
                geometry = {key: draw(*limits)}
                physics = dict(boundary_mode=mode, heterogeneous_p1=dict(
                    offset=draw(.85, 1.6), slopes=[draw(.2, .7), draw(-.45, -.15)],
                    quadratic=[draw(.04, .22), draw(.04, .22)], wave=draw(.12, .36),
                    frequency=[draw(.7, 1.5), draw(.65, 1.45)],
                    diffusion=[draw(.7, 1.5), draw(.04, .28), draw(.04, .28)],
                    reaction=draw(.15, .8)))
            yield category, {'family': family, 'geometry': geometry, 'physics': physics}


def create_pool(config, excluded):
    """Check identity once before expanding each case onto the resolution grid."""
    known = set(excluded)
    pools = {}
    for split, settings in config.items():
        rows = []
        for family, spec in specifications(settings['seed'], settings['per_family']):
            identity, _, _ = build_instance(spec, 3)
            if identity in known:
                raise ValueError(f'duplicate or excluded physical identity in {split}: {identity}')
            known.add(identity)
            rows.append(dict(identity=identity, family=family, category=spec['physics']['boundary_mode'],
                             specification=spec))
        pools[split] = rows
    encoded = json.dumps(pools, sort_keys=True, allow_nan=False).encode()
    return pools, hashlib.sha256(encoded).hexdigest()
