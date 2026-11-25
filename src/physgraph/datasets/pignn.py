"""Physical-instance construction for existing verified scalar mesh families."""
import hashlib
import inspect
import json

from physgraph.mesh.nonuniform import graded_square_mesh
from physgraph.mesh.annulus import annulus_mesh
from physgraph.mesh.cylinder import cylinder_mesh
from physgraph.mesh.airfoil import airfoil_mesh
from physgraph.physics.parametric_square import square_case
from physgraph.physics.annulus import radial_log_case
from physgraph.physics.cylinder import cylinder_case
from physgraph.physics.airfoil import airfoil_case
from physgraph.physics.randomized_elliptic import heterogeneous_case


def build_instance(specification, resolution):
    """Resolution and grading never enter physical identity.

    Flat specifications retain the initial square smoke interface. Structured
    specifications have family, geometry and physics mappings. Multiple mesh
    refinements of an identical physical problem always share one identity.
    """
    if 'family' not in specification:
        specification = {'family': 'square', 'physics': specification}
    if set(specification)-{'family', 'geometry', 'physics'}:
        raise ValueError('unknown instance specification key')
    family = specification['family']
    geometry = dict(specification.get('geometry', {}))
    physics = dict(specification.get('physics', {}))
    manufactured = physics.pop('heterogeneous_p1', None)
    if manufactured is not None and set(physics)-{'boundary_mode'}:
        raise ValueError('heterogeneous cases take coefficient and forcing parameters only from heterogeneous_p1')
    if type(resolution) is not int or resolution < 2:
        raise ValueError('resolution must be an integer >= 2')
    if family == 'square':
        if set(geometry)-{'grading'}:
            raise ValueError('square supports only grading as a mesh parameter')
        mesh = graded_square_mesh(resolution, grading=geometry.get('grading', 1.))
        case_fn = square_case
        geometry_identity = {}
    else:
        families = {'annulus': (annulus_mesh, radial_log_case),
                    'cylinder': (cylinder_mesh, cylinder_case),
                    'airfoil': (airfoil_mesh, airfoil_case)}
        if family not in families:
            raise ValueError('unknown scalar geometry family')
        mesh_fn, case_fn = families[family]
        resolution_key = 'nside' if family == 'cylinder' else 'ntheta'
        if set(geometry) & {'nr', 'ntheta', 'nside'}:
            raise ValueError('mesh resolution must use the resolution argument')
        bound = inspect.signature(mesh_fn).bind(resolution, **{resolution_key: 8*resolution}, **geometry)
        bound.apply_defaults()
        geometry_identity = {k: v for k, v in bound.arguments.items()
                             if k not in ('nr', 'ntheta', 'nside', 'grading', 'angular_bias')}
        mesh = mesh_fn(*bound.args, **bound.kwargs)
        if family == 'annulus':
            for key in ('inner_radius', 'outer_radius', 'center'):
                if key in physics and json.dumps(physics[key]) != json.dumps(bound.arguments[key]):
                    raise ValueError('annulus physical and geometric radii/center must agree')
                physics[key] = bound.arguments[key]
    bound = inspect.signature(case_fn).bind(**physics)
    bound.apply_defaults()
    case = case_fn(*bound.args, **bound.kwargs)
    physical = {'family': family, 'geometry': geometry_identity, 'physics': dict(bound.arguments)}
    if manufactured is not None:
        case = heterogeneous_case(case, **manufactured)
        physical['physics']['heterogeneous_p1'] = manufactured
    identity = hashlib.sha256(json.dumps(physical, sort_keys=True, allow_nan=False).encode()).hexdigest()
    return identity, mesh, case
